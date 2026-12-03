"""Fine-tune the original E600 receiver readout, then invert all 38 shots."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import run_e600_fwi as e600_fwi


READOUT_PREFIXES = (
    "macro_readout_delta", "film_readout.", "band_expert.read_film.",
    "band_expert.read_conv.", "band_expert.step_gain", "band_expert.proj.",
)
EARLY_FRAMES = 100


def energy(tensor):
    return tensor.square().sum().clamp_min(1e-12)


def loss_terms(predicted, reference, paired):
    residual = predicted - reference
    full = energy(residual) / energy(reference)
    late = energy(residual[:, EARLY_FRAMES:]) / energy(reference[:, EARLY_FRAMES:])
    total = 0.8 * full + 0.2 * late
    if paired:
        total += 0.1 * energy(residual[0] - residual[1]) / energy(reference[0] - reference[1])
    return total


def assess(problem, models, reference, pairs):
    rows = sorted({name for pair in pairs for name in pair})
    ids = problem.indices(range(38))
    simulated = {name: problem.collect(models[name], ids) for name in rows}
    residual = {name: simulated[name] - reference[name] for name in rows}
    full = sum(energy(residual[name]) for name in rows) / sum(energy(reference[name]) for name in rows)
    late = sum(energy(residual[name][:, EARLY_FRAMES:]) for name in rows) / sum(
        energy(reference[name][:, EARLY_FRAMES:]) for name in rows)
    sensitivity = sum(energy(residual[a] - residual[b]) for a, b in pairs) / sum(
        energy(reference[a] - reference[b]) for a, b in pairs)
    return {
        "full_pct": 100 * float(full.sqrt()),
        "late_pct": 100 * float(late.sqrt()),
        "paired_waveform_difference_pct": 100 * float(sensitivity.sqrt()),
        "selection_score": float(0.8 * full + 0.2 * late + 0.1 * sensitivity),
    }


def atomic_checkpoint(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_problem(settings, out, fwi_steps):
    args = SimpleNamespace(
        code=settings.code, checkpoint=settings.checkpoint, dataset=settings.dataset,
        truth=settings.truth, initial=settings.initial,
        device="cuda", batch=1, fft=True, recompute=True, tv=0.10,
        output=out / "fwi_full38", shots=38, steps=fwi_steps, probe=False,
        initial_step_mps=200.0, max_step_mps=400.0, line_search_trials=10, validation_steps=[],
    )
    return e600_fwi, e600_fwi.Problem(args)


def calibrate(native, problem, output, epochs):
    started = perf_counter()
    labels = output / "labels"
    manifest = json.loads((labels / "manifest.json").read_text())
    assert manifest["state"] == "complete" and manifest["shots"] == 38
    with np.load(labels / "models.npz", allow_pickle=False) as archive:
        models = {name: problem.tensor(archive[name]) / 1000 for name in archive.files}
    reference = {name: torch.from_numpy(np.load(labels / f"{name}.npy", allow_pickle=False)) / native.SCALE_PA
                 for name in models}

    trainable = {name: p for name, p in problem.net.named_parameters() if name.startswith(READOUT_PREFIXES)}
    if not trainable or not any(name.startswith("band_expert.proj.") for name in trainable):
        raise ValueError("Expected the native trunk and spectral pressure readout parameters.")
    for parameter in trainable.values():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(trainable.values(), lr=7.5e-5, weight_decay=0.0)
    pairs = manifest["scoring_split"]
    reference_before = assess(problem, models, reference, pairs)
    result = {"state": "running", "base_checkpoint_sha256": native.WEIGHT_SHA,
              "reference_sha256": native.OBS_SHA, "before": reference_before,
              "parameters": list(trainable), "parameter_count": sum(p.numel() for p in trainable.values()),
              "validation": [], "training_used_target_truth": False}
    receipt = output / "calibration.json"
    native.save_receipt(receipt, result)
    print("BEFORE", json.dumps(reference_before), "trainable", result["parameter_count"], flush=True)

    groups = [(name,) for name in manifest["training_centers"]] + [tuple(pair) for pair in manifest["training_pairs"]]
    sample_order = [(group, shot) for group in groups for shot in range(38)]
    rng = np.random.default_rng(31203)
    best = reference_before
    best_step = 0
    update = 0
    for _ in range(epochs):
        for index in rng.permutation(len(sample_order)):
            group, shot = sample_order[index]
            field = torch.stack([models[name] * 1000 for name in group])
            target = torch.stack([reference[name][shot] for name in group]).to(problem.device)
            source = problem.sources[problem.indices([shot] * len(group))]
            optimizer.zero_grad(set_to_none=True)
            state = problem.net.encode(field, source, activation_checkpointing=True)
            prediction = problem.net.observe_b5_full_801(state, problem.matrix)[2]
            if prediction.shape != target.shape:
                raise ValueError("E600 and the calibration labels have different B5 layouts.")
            loss = loss_terms(prediction, target, paired=len(group) == 2)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            update += 1
            if update == 1 or update % 24 == 0:
                print("TRAIN", update, "loss", float(loss.detach()), "gradient_norm", float(norm),
                      "elapsed", round(perf_counter() - started, 2), flush=True)
            if update % 76 != 0:
                continue
            scores = {"step": update, **assess(problem, models, reference, pairs)}
            result["validation"].append(scores)
            if (scores["full_pct"] < reference_before["full_pct"]
                    and scores["selection_score"] < best["selection_score"]):
                best_step, best = update, scores
                atomic_checkpoint(output / "best_readout.pt", {name: p.detach().cpu().clone()
                                                               for name, p in trainable.items()})
            result["best_validation"] = best
            result["best_step"] = best_step
            native.save_receipt(receipt, result)
            print("VALIDATION", json.dumps(scores), "best", best_step, flush=True)

    if best_step == 0:
        result["state"] = "no_validation_improvement"
        native.save_receipt(receipt, result)
        raise RuntimeError("The readout calibration did not improve waveform validation.")

    best_heads = torch.load(output / "best_readout.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(best_heads[name])
    problem.net.eval().requires_grad_(False)
    checkpoint = output / "E600_B5_calibrated.pt"
    atomic_checkpoint(checkpoint, {name: value.detach().cpu() for name, value in problem.net.state_dict().items()})
    ids = problem.indices(range(38))
    truth_predicted = problem.collect(problem.truth, ids)
    result.update({
        "state": "complete", "best_step": best_step, "best_validation": best,
        "calibrated_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "target_truth_waveform_pct_diagnostic_only": native.waveform_error(truth_predicted, problem.observed.cpu()),
        "elapsed_seconds": perf_counter() - started,
    })
    native.save_receipt(receipt, result)
    print("CALIBRATION_COMPLETE", json.dumps({k: result[k] for k in
          ("best_step", "best_validation", "target_truth_waveform_pct_diagnostic_only", "elapsed_seconds")}), flush=True)


def invert(native, problem, output):
    calibration = json.loads((output / "calibration.json").read_text())
    assert calibration["state"] == "complete" and calibration["base_checkpoint_sha256"] == native.WEIGHT_SHA
    checkpoint = output / "E600_B5_calibrated.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha == calibration["calibrated_checkpoint_sha256"]
    problem.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    problem.net.eval().requires_grad_(False)
    problem.args.output.mkdir(parents=True, exist_ok=False)

    base_sha = native.WEIGHT_SHA
    native.WEIGHT_SHA = sha
    write_receipt = native.save_receipt

    def record_calibrated_method(path, data):
        if path.name == "summary.json":
            data.update({"method": "E600 fine-tuned B5 pressure readout, all 38 shots, projected L-BFGS",
                         "base_checkpoint_sha256": base_sha, "calibration_checkpoint_sha256": sha})
        write_receipt(path, data)

    native.save_receipt = record_calibrated_method
    print("FWI_ALL38", problem.args.steps, sha, flush=True)
    native.run(problem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    e600_fwi.add_input_arguments(parser)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("calibrate", "fwi"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--fwi-steps", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.65 if args.phase == "calibrate" else 0.32)
    native, problem = load_problem(args, args.root, args.fwi_steps)
    if args.phase == "calibrate":
        calibrate(native, problem, args.root, args.epochs)
    else:
        invert(native, problem, args.root)


if __name__ == "__main__":
    main()
