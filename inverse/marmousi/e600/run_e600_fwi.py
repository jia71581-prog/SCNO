"""Run differentiable acoustic Marmousi FWI with the frozen native E600 weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

WEIGHT_SHA = "e74a1db4c93c7471841223357206d7722223f2669571fca6056aad382cf49141"
OBS_SHA = "42442948866fc1bce0e115404e9cf8cb94b1e30aa9e67fcdf9c78bc53cadd9e9"
SCALE_PA = 1.8021435012869247e-09
N_FRAMES = 401
DT = 0.005
DX = 10
sys.dont_write_bytecode = True
MODEL_SOURCE = Path(__file__).resolve().parents[3] / "forward/mleno/marmousi"
REVOLVE_OVERLAY = Path(__file__).resolve().with_name("overlay")


def save_receipt(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(path)


class Problem:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        sys.path.insert(0, str(MODEL_SOURCE))
        sys.path.insert(0, str(args.code.resolve()))
        from multiband_w96_model import MultiBandMacroStepSCNOW96
        from tianhe_observations import B5Readout

        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == WEIGHT_SHA
        self.net = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
            args.checkpoint, spatial_modes=32, band_width=32, band_modes=32, device=self.device
        ).eval().requires_grad_(False)
        self.net.set_horizon_steps(8)
        self.net.set_truncated_dft(not args.fft)
        self.net.set_bf16_carry(False)
        if getattr(args, "revolve_spectral", "native") != "native":
            from e600_spectral import use_spectral

            use_spectral(self.net, args.revolve_spectral)

        shared = args.dataset / "shared"
        if not shared.is_dir():
            shared = args.dataset
        contract = json.loads((args.dataset / "acquisition_contract.json").read_text())
        readout = B5Readout(
            contract,
            np.load(shared / "receiver_support_indices.npy", allow_pickle=False),
            np.load(shared / "receiver_support_weights.npy", allow_pickle=False),
        )
        self.matrix = readout.matrix.to(self.device, dtype=torch.float32)
        self.sources = self.tensor(np.load(shared / "source_parameters.npy", allow_pickle=False))
        assert self.sources.shape == (38, 5) and self.matrix.shape == (804, 201)
        assert torch.all(self.sources[:, 1] == 40) and torch.all(self.sources[:, 2] == 8)
        ref = args.dataset / "models/test_E_exact_marmousi/receivers.npy"
        if not ref.is_file():
            ref = args.dataset / "receivers.npy"
        assert hashlib.sha256(ref.read_bytes()).hexdigest() == OBS_SHA
        self.observed = self.tensor(np.load(ref, mmap_mode="r", allow_pickle=False)[:, :N_FRAMES].copy())
        self.observed /= SCALE_PA
        assert self.observed.shape == (38, N_FRAMES, 201)

        self.initial = self.tensor(np.load(args.initial, allow_pickle=False)) / 1000.0
        self.truth = self.tensor(np.load(args.truth, allow_pickle=False)) / 1000.0
        assert self.initial.shape == self.truth.shape == (201, 201)
        self.depth = torch.linspace(1.0, 2.0, 201, device=self.device)[:, None]
        row = self.tensor([1, 4, 6, 4, 1]) / 16
        self.smooth_kernel = (row[:, None] * row[None, :])[None, None]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def indices(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.long)

    def prediction(self, velocity, ids):
        if getattr(self.args, "revolve_slots", None) is not None:
            from e600_revolve import predict_b5

            return predict_b5(
                self.net, 1000 * velocity, self.sources[ids], self.matrix, self.args.revolve_slots,
                bf16=self.args.revolve_bf16, remat=self.args.revolve_remat,
            )
        states = self.net.encode(
            (1000 * velocity).expand(len(ids), -1, -1),
            self.sources[ids],
            activation_checkpointing=self.args.recompute and torch.is_grad_enabled(),
        )
        return self.net.observe_b5_full_801(states, self.matrix)[2]

    def tv(self, velocity):
        horizontal = velocity[:, 1:] - velocity[:, :-1]
        vertical = velocity[1:, :] - velocity[:-1, :]
        epsilon = 0.003
        return (horizontal.square() + epsilon**2).sqrt().mean() + (
            vertical.square() + epsilon**2
        ).sqrt().mean()

    def objective(self, velocity, ids, *, grad=False):
        reference = self.observed[ids]
        energy = reference.square().sum()
        loss = torch.zeros((), device=self.device)
        grad_total = torch.zeros_like(velocity) if grad else None
        with torch.set_grad_enabled(grad):
            velocity = velocity.detach().requires_grad_(grad)
            for i in range(0, len(ids), self.args.batch):
                sl = slice(i, i + self.args.batch)
                predicted = self.prediction(velocity, ids[sl])
                term = 0.5 * (predicted - reference[sl]).square().sum() / energy
                loss += term.detach()
                if grad:
                    grad_total += torch.autograd.grad(term, velocity)[0].detach()

            penalty = self.args.tv * self.tv(velocity)
            if grad:
                grad_total += torch.autograd.grad(penalty, velocity)[0].detach()
        return float(loss), float(penalty.detach()), grad_total

    @torch.inference_mode()
    def collect(self, velocity, ids):
        return torch.cat([
            self.prediction(velocity, group).cpu() for group in ids.split(self.args.batch)
        ])

    def precondition(self, v):
        v = F.pad(v[None, None] * self.depth, (2, 2, 2, 2), mode="replicate")
        v = F.conv2d(v, self.smooth_kernel)
        return v[0, 0]

    def velocity_scores(self, velocity):
        error = (velocity - self.truth) * 1000
        return {
            "rmse_mps": float(error.square().mean().sqrt()),
            "relative_l2_pct": float(100 * error.norm() / (1000 * self.truth.norm())),
            "deep_rmse_mps": float(error[100:].square().mean().sqrt()),
            "high_speed_rmse_mps": float(error[self.truth >= 3.8].square().mean().sqrt()),
        }


def waveform_error(prediction, reference):
    return float(100 * (prediction - reference).norm() / reference.norm())


def direction(problem, gradient, history):
    vector = gradient.clone()
    factors = []
    for displacement, delta_grad, inverse in reversed(history):
        factor = inverse * (displacement * vector).sum()
        factors.append(factor)
        vector -= factor * delta_grad
    if history:
        displacement, delta_grad, _ = history[-1]
        vector *= (displacement * delta_grad).sum() / delta_grad.square().sum()
    vector = problem.precondition(vector)
    for (displacement, delta_grad, inverse), factor in zip(history, reversed(factors)):
        correction = inverse * (delta_grad * vector).sum()
        vector += displacement * (factor - correction)
    vector = -vector
    if float((gradient * vector).sum()) >= 0:
        vector = -gradient
    return vector / vector.abs().max().clamp_min(1e-20)


def check_gradient(problem):
    ids = problem.indices([18])
    timed_cuda = problem.device.type == "cuda"
    if timed_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    data, tv, gradient = problem.objective(problem.initial, ids, grad=True)
    assert torch.isfinite(gradient).all()
    if timed_cuda:
        torch.cuda.synchronize()
    gradient_time = perf_counter() - start
    peak = {}
    if timed_cuda:
        peak["gradient_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        peak["gradient_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    update = direction(problem, gradient, [])
    step = 0.002  # 2 m/s peak velocity perturbation
    plus = sum(problem.objective(problem.initial + step * update, ids)[:2])
    minus = sum(problem.objective(problem.initial - step * update, ids)[:2])
    finite_difference = (plus - minus) / (2 * step)
    projected_ad = float((gradient * update).sum())
    return {
        "shot": 19,
        "ad_directional_derivative": projected_ad,
        "centered_difference": finite_difference,
        "relative_difference": abs(finite_difference - projected_ad) / max(abs(projected_ad), 1e-12),
        "seconds": perf_counter() - start,
        "gradient_seconds": gradient_time,
        "gradient_l2": float(gradient.norm()),
        **peak,
        "data_potential": data,
        "tv_penalty": tv,
    }, gradient


def objective_scores(problem, velocity, gathers, training, heldout):
    observations = problem.observed.cpu()
    scores = problem.velocity_scores(velocity)
    scores["full_waveform_l2_pct"] = waveform_error(gathers, observations)
    scores["training_waveform_l2_pct"] = waveform_error(gathers[training], observations[training])
    if heldout:
        scores["heldout_waveform_l2_pct"] = waveform_error(gathers[heldout], observations[heldout])
    return scores


def run(problem):
    args = problem.args
    start = perf_counter()
    training = [round(i * 37 / (args.shots - 1)) for i in range(args.shots)]
    heldout = [i for i in range(38) if i not in training]
    all_ids = problem.indices(list(range(38)))
    train_ids = problem.indices(training)
    truth_shot = problem.collect(problem.truth, problem.indices([18]))
    reference_shot = problem.observed[18:19].cpu()
    truth_error = waveform_error(truth_shot, reference_shot)
    print("NATIVE_SHOT_19_TRUTH_WAVEFORM_PCT", truth_error, flush=True)
    gradient, gradient_array = check_gradient(problem)
    print("GRADIENT_CHECK", json.dumps(gradient), flush=True)
    assert gradient["ad_directional_derivative"] < 0, "Expected a nonzero descent derivative"
    assert gradient["centered_difference"] < 0, "The finite difference must agree on the sign"
    backend = {"batch": args.batch, "revolve_slots": args.revolve_slots,
               "bf16": args.revolve_bf16, "remat": args.revolve_remat, "spectral": args.revolve_spectral}
    if args.probe:
        np.save(args.output / "gradient.npy", gradient_array.cpu().numpy())
        save_receipt(args.output / "probe_receipt.json", {
            **gradient,
            "truth_shot_waveform_l2_pct": truth_error,
            "checkpoint_sha256": WEIGHT_SHA,
            "reference_sha256": OBS_SHA,
            "operator_grid": [201, 201],
            "execution": backend,
        })
        return

    start_scoring = perf_counter()
    initial_gathers = problem.collect(problem.initial, all_ids)
    initial_scores = objective_scores(problem, problem.initial, initial_gathers, training, heldout)
    print("INITIAL", json.dumps(initial_scores), flush=True)
    result = {
        "checkpoint_sha256": WEIGHT_SHA,
        "reference_sha256": OBS_SHA,
        "method": "frozen E600 with exact native B5 readout and projected L-BFGS",
        "shape_zx": [201, 201],
        "spacing_m": DX,
        "dt_s": DT,
        "time_samples": N_FRAMES,
        "source_f0_hz": 8,
        "source_depth_m": 40,
        "tv_weight": args.tv,
        "execution": backend,
        "optimizer": {
            "max_updates": args.steps,
            "initial_step_mps": args.initial_step_mps,
            "max_step_mps": args.max_step_mps,
            "line_search_trials": args.line_search_trials,
        },
        "initial": initial_scores,
        "gradient_check": gradient,
        "training_one_based_shots": [i + 1 for i in training],
        "heldout_one_based_shots": [i + 1 for i in heldout],
        "validation_steps": args.validation_steps,
        "initial_scoring_seconds": perf_counter() - start_scoring,
        "history": [],
        "state": "running",
    }
    save_receipt(args.output / "summary.json", result)
    velocity = problem.initial.clone()
    history = []
    prev_v = prev_g = None
    step_size = args.initial_step_mps / 1000.0
    max_step = args.max_step_mps / 1000.0
    for step in range(1, args.steps + 1):
        wall = perf_counter()
        data, tv, gradient = problem.objective(velocity, train_ids, grad=True)
        assert torch.isfinite(gradient).all(), "Found a non-finite velocity gradient"
        if prev_v is not None:
            dx = velocity - prev_v
            dg = gradient - prev_g
            curvature = (dx * dg).sum()
            if float(curvature) > 1e-12:
                history = (history + [(dx, dg, 1 / curvature)])[-5:]
        search = direction(problem, gradient, history)
        trial = step_size
        for trial_number in range(1, args.line_search_trials + 1):
            candidate = (velocity + trial * search).clamp(1.35, 4.895)
            derivative = float((gradient * (candidate - velocity)).sum())
            new_data, new_tv, _ = problem.objective(candidate, train_ids)
            if derivative < 0 and new_data + new_tv <= data + tv + 1e-4 * derivative:
                break
            trial *= 0.5
        else:
            result["stop_reason"] = f"line search ended at update {step}"
            break
        prev_v, prev_g = velocity, gradient
        velocity = candidate
        step_size = min(max_step, trial * 1.35)
        row = {
            "step": step,
            "loss_before": data + tv,
            "loss_after": new_data + new_tv,
            "training_waveform_l2_pct": 100 * (2 * new_data)**0.5,
            "rmse_mps": problem.velocity_scores(velocity)["rmse_mps"],
            "accepted_step_mps": 1000.0 * trial,
            "peak_update_mps": float(1000 * (velocity - prev_v).abs().max()),
            "line_search_trials": trial_number,
            "seconds": perf_counter() - wall,
        }
        if heldout and step in args.validation_steps:
            validation_start = perf_counter()
            heldout_ids = problem.indices(heldout)
            row["heldout_waveform_l2_pct"] = waveform_error(
                problem.collect(velocity, heldout_ids), problem.observed[heldout_ids].cpu()
            )
            row["validation_seconds"] = perf_counter() - validation_start
        result["history"].append(row)
        print("STEP", json.dumps(row), flush=True)
        pending_velocity = args.output / "latest_velocity.npy.tmp"
        with pending_velocity.open("wb") as handle:
            np.save(handle, velocity.detach().cpu().numpy() * 1000)
        pending_velocity.replace(args.output / "latest_velocity.npy")
        save_receipt(args.output / "summary.json", result)

    final_gathers = problem.collect(velocity, all_ids)
    result["final"] = objective_scores(problem, velocity, final_gathers, training, heldout)
    result["state"] = "complete"
    result["accepted_steps"] = len(result["history"])
    result["elapsed_seconds"] = perf_counter() - start
    if problem.device.type == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    targets = [i for i in (0, 18, 37) if i in heldout]
    if not targets:
        targets = [18]
    np.savez_compressed(
        args.output / "result.npz",
        truth_mps=1000 * problem.truth.cpu().numpy(),
        initial_mps=1000 * problem.initial.cpu().numpy(),
        inverted_mps=1000 * velocity.cpu().numpy(),
        example_shots=np.array(targets) + 1,
        traces_initial=initial_gathers[targets].numpy(),
        traces_inverted=final_gathers[targets].numpy(),
        traces_observed=problem.observed[targets].cpu().numpy(),
        pressure_scale_pa=SCALE_PA,
        dt_s=DT,
    )
    save_receipt(args.output / "summary.json", result)
    print("FINAL", json.dumps(result["final"]), flush=True)


def add_input_arguments(parser):
    parser.add_argument("--code", type=Path, default=REVOLVE_OVERLAY,
                        help="Optional model source override")
    for path in ("checkpoint", "dataset", "truth", "initial"):
        parser.add_argument(f"--{path}", required=True, type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cuda-fraction", type=float, default=0.22)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--shots", type=int, choices=range(2, 39), default=12)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--initial-step-mps", type=float, default=50.0)
    parser.add_argument("--max-step-mps", type=float, default=100.0)
    parser.add_argument("--line-search-trials", type=int, default=5)
    parser.add_argument("--validation-steps", type=int, nargs="*", default=[])
    parser.add_argument("--tv", type=float, default=0.10)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--revolve-slots", type=int, choices=range(1, 9),
                        help="GPU-only PyRevolve checkpoint slots for the eight macro-steps")
    parser.add_argument("--revolve-bf16", action="store_true", help="Run the Revolve rollout in BF16")
    parser.add_argument("--revolve-remat", choices=("none", "pointwise", "operator"), default="none",
                        help="Extra within-step rematerialization for the Revolve backend")
    parser.add_argument("--revolve-spectral", choices=("native", "rfft", "tensorcore"), default="native",
                        help="Use the original spectral operators, group-wise rFFT, or the BF16 Tensor Core DFT")
    parser.add_argument("--fft", action="store_true", help="Use native torch rFFT instead of the truncated DFT path")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if not (0 < args.initial_step_mps <= args.max_step_mps and math.isfinite(args.max_step_mps)):
        parser.error("step sizes must be finite with 0 < initial step <= maximum step")
    if args.steps < 1 or args.line_search_trials < 1:
        parser.error("steps and line-search trials must be positive")
    if any(not 1 <= step <= args.steps for step in args.validation_steps):
        parser.error("validation steps must fall within the update budget")
    if args.revolve_slots is not None and (args.device != "cuda" or args.recompute):
        parser.error("--revolve-slots requires CUDA and replaces --recompute")
    if args.revolve_slots is None and (args.revolve_bf16 or args.revolve_remat != "none"
                                      or args.revolve_spectral != "native"):
        parser.error("Revolve precision, rematerialization and spectral options require --revolve-slots")
    if args.revolve_spectral == "tensorcore" and not args.revolve_bf16:
        parser.error("The Tensor Core DFT requires --revolve-bf16")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.cuda_fraction)
    args.output.mkdir(parents=True, exist_ok=True)
    run(Problem(args))


if __name__ == "__main__":
    main()
