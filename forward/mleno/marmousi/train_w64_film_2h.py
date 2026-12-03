"""Train the width-64 spatially conditioned MacroStep SCNO for a two-hour slot.

The trainer keeps the registered 3,992-shot TRAIN roster, adaptively samples 64
native pressure frames per shot, and switches from a readout-only Stage A to a
full Stage B.  Checkpoints are written through the Lustre-safe byte-buffer path
provided by :mod:`spatial_film_readout`; this file never calls ``torch.save`` on
a filesystem path.
"""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
import gc
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
from statistics import median
from time import perf_counter, time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


SIDE = 201
SAMPLES = 3992
FRAMES = 801
FRAME_BUDGET = 64
DECODE_BLOCK = 64
RECIPE_WEIGHTS = {"D": 1.8, "E": 1.8, "C": 1.0, "F": 1.0, "A": 0.7, "B": 0.7}

STAGE_A_PEAK_LR = 8e-4
STAGE_A_WARMUP_LR = 1e-4
STAGE_A_WARMUP_UPDATES = 5
STAGE_B_PEAK_LR = 5e-4
STAGE_B_FINAL_LR = 2e-5
STAGE_B_WARMUP_LR = 1e-4
STAGE_B_WARMUP_UPDATES = 10
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0
EMA_DECAY = 0.99
SPATIAL_PROJECTION_WEIGHT = 0.10
PROBE_MAX_RESERVED_GIB = 74.0
PROBE_LOSS_DRIFT = 0.005
PROBE_GRAD_COSINE = 0.999
FINAL_RESERVE_SECONDS = 240.0
EVAL_EPOCHS = (5, 10, 15, 20, 25, 30)
E0_EXPECTED = {"train_A_exact_initial": 31.26, "test_E_exact_marmousi": 38.70}
E0_TOLERANCE_PP = 0.75


def atomic_json(path: Path, value) -> None:
    """Replace a JSON receipt atomically on Lustre."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return deepcopy(value)


@contextmanager
def gpu_math(device, *, tf32: bool):
    """Scope CUDA TF32 exactly as requested, and restore the previous switches."""
    if torch.device(device).type != "cuda":
        yield
        return
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = bool(tf32)
        cudnn.allow_tf32 = bool(tf32)
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous


@contextmanager
def _alarm(seconds: float):
    if seconds <= 0:
        raise TimeoutError("probe budget exhausted")
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expired(_signum, _frame):
        raise TimeoutError("probe operation exceeded its remaining budget")

    previous_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(0.05, float(seconds)))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _make_adamw(param_groups, *, device):
    fused = torch.device(device).type == "cuda"
    try:
        return torch.optim.AdamW(param_groups, fused=fused)
    except TypeError:
        if not fused:
            raise
        return torch.optim.AdamW(param_groups)


def _set_lr(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def training_order(groups, seed: int, epoch: int, *, part=None):
    """Return the registered roster in 1/4 Sobol full-model coverage quarters."""
    if part is not None:
        from fast_io_and_sobol import sobol_quarter_epoch_order
        return sobol_quarter_epoch_order(part, groups, seed, epoch)
    if any(len(group) != 4 for group in groups) or len(groups) * 4 != SAMPLES:
        raise ValueError("The registered training roster must contain 998 groups of four cases")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    rows = [[tuple(group[index]) for index in rng.permutation(len(group))] for group in groups]
    order = [rows[index][slot] for slot in range(4) for index in rng.permutation(len(rows))]
    if len(order) != SAMPLES or len(set(order)) != SAMPLES:
        raise ValueError("Every registered sample must appear exactly once per training epoch")
    return order


def case_inputs(part, key):
    medium, shot = key
    velocity = np.load(part.root / part.models[medium]["velocity_path"], allow_pickle=False)
    if velocity.shape != (SIDE, SIDE):
        raise ValueError(f"Expected native velocity for {key}")
    return (torch.as_tensor(velocity, dtype=torch.float32),
            torch.as_tensor(part.source_table[shot], dtype=torch.float32))


@torch.inference_mode()
def forecast(engine, model, case, block: int):
    velocity, source = case_inputs(engine.part, case)
    engine.sync()
    started = perf_counter()
    with gpu_math(engine.device, tf32=False), torch.autocast(torch.device(engine.device).type, enabled=False):
        state = model.encode(velocity.to(engine.device)[None], source.to(engine.device)[None],
                             activation_checkpointing=False)
        frames = torch.arange(FRAMES, device=engine.device)
        pressure = torch.cat([model.pressure(state, part)[0].float() for part in frames.split(block)])
        trace = engine.observe(pressure)
    pressure, trace = pressure.cpu(), trace.cpu()
    engine.sync()
    elapsed = perf_counter() - started
    if (pressure.shape != (FRAMES, SIDE, SIDE) or trace.shape != (FRAMES, SIDE)
            or not pressure.isfinite().all() or not trace.isfinite().all()
            or torch.count_nonzero(pressure[0]) or torch.count_nonzero(pressure[:, 0])
            or not torch.equal(4.0 * pressure[1], pressure[2])):
        raise RuntimeError("Expected all 801 finite native frames with stationary initial data and free surface")
    return pressure, trace, elapsed


def score_case(directory: Path, pressure, receivers):
    from native_panel_scoring import score_shot, squared

    metrics = score_shot(directory, pressure, receivers)
    reference = np.load(directory / "pressure.npy", mmap_mode="r", allow_pickle=False)
    for key, low, high in (("first075", 0, 150), ("pre_multipath", 60, 150),
                           ("post_multipath", 250, 400)):
        metrics[key] = [squared(pressure[low:high] - reference[low:high]),
                        squared(reference[low:high])]
    return metrics


def pooled(rows):
    result = {}
    for key in rows[0]:
        error, energy = np.sum([row[key] for row in rows], axis=0, dtype=np.float64)
        if not np.isfinite([error, energy]).all() or energy <= 0:
            raise ValueError(f"Invalid pooled reference energy for {key}")
        result[key] = float(100.0 * math.sqrt(error / energy))
    result["at_4_absolute_rms_pa"] = float(math.sqrt(
        sum(row["at_4"][0] for row in rows) / (len(rows) * SIDE * SIDE)))
    result["last_half_sse_pct_full_reference"] = float(
        100.0 * sum(row["last_half"][0] for row in rows) / sum(row["full"][1] for row in rows))
    return result


def strict_fixed_eval(engine, model, *, epoch: int, variant: str, block: int = DECODE_BLOCK):
    """Run the original 76 shots in strict IEEE FP32 and pool both panels."""
    from native_panel_scoring import PANELS

    model.eval()
    model_forwards = 0
    rows = {}
    seconds = []
    with gpu_math(engine.device, tf32=False), torch.autocast(torch.device(engine.device).type, enabled=False):
        first = PANELS[0], sorted(engine.part.validation[PANELS[0]])[0]
        forecast(engine, model, first, block)
        model_forwards += 1
        for medium in PANELS:
            medium_rows, medium_seconds = [], []
            for shot in sorted(engine.part.validation[medium]):
                key = medium, shot
                pressure, trace, elapsed = forecast(engine, model, key, block)
                model_forwards += 1
                fields = [(value * engine.scale).float().contiguous().numpy()
                          for value in (pressure, trace)]
                medium_rows.append(score_case(Path(engine.part.directory(key)), *fields))
                medium_seconds.append(elapsed)
            if len(medium_rows) != 38:
                raise ValueError("The original fixed Marmousi panels must contain exactly 38 shots each")
            rows[medium] = pooled(medium_rows)
            seconds.extend(medium_seconds)
    elapsed = median(seconds)
    if torch.device(engine.device).type == "cuda" and elapsed > 0.5:
        raise RuntimeError(f"Strict single-shot median {elapsed:.4f}s exceeds 0.5s")
    return {"epoch": int(epoch), "variant": variant, "scores_pct": rows, "shots": 76,
            "median_seconds": float(elapsed), "model_forwards": model_forwards,
            "inference_compute": "strict_fp32", "inference_tf32": False,
            "grid": [SIDE, SIDE], "frames": FRAMES, "timestep_s": 0.005,
            "grid_spacing_m": 10.0, "inputs": ["velocity", "known_source", "weights"]}


def _encode(model, velocity, source, recompute):
    parameters = inspect.signature(model.encode).parameters
    kwargs = {"activation_checkpointing": recompute}
    if "detach_interval" in parameters:
        kwargs["detach_interval"] = 16
    if "recompute" in parameters:
        kwargs["recompute"] = recompute
    return model.encode(velocity, source, **kwargs)


@contextmanager
def _capture_coefficients(model):
    hidden = []
    previous = getattr(model, "_capture_hidden_list", None)
    object.__setattr__(model, "_capture_hidden_list", hidden)
    try:
        yield hidden
    finally:
        object.__setattr__(model, "_capture_hidden_list", previous)


def _pressure(model, state, slots, compiled_operator=None):
    return model.pressure(state, slots)


def _complete_profile(profile):
    result = dict(profile)
    if "training_compute" not in result:
        result["training_compute"] = ("bf16_amp_tf32" if result.get("bf16") else
                                      "fp32_tf32" if result.get("tf32") else "fp32")
    return result


def _apply_channels_last(model, enabled: bool, device, optimizer=None) -> None:
    use_cl = bool(enabled and torch.device(device).type == "cuda")
    object.__setattr__(model, "_use_channels_last", use_cl)
    if torch.device(device).type == "cuda":
        fmt = torch.channels_last if use_cl else torch.contiguous_format
        model.to(memory_format=fmt)
        if optimizer is not None:
            for state in optimizer.state.values():
                for k, v in list(state.items()):
                    if torch.is_tensor(v) and v.ndim == 4:
                        state[k] = v.to(memory_format=fmt)


def train_step(engine, model, sampler, cases, optimizer, *, epoch, weights, spatial_weight,
               profile, prepared, compiled_operator=None, capture_gradient=False):
    from spatial_film_readout import w64_film_loss

    device = torch.device(engine.device)
    if prepared is None:
        raise ValueError("Training requires the prefetched native-pressure batch")
    total_n = len(cases)
    micro = max(1, min(total_n, int(profile.get("micro_batch", total_n))))
    slots_host = torch.as_tensor(prepared.frames, dtype=torch.long)
    slots = slots_host.to(device)
    sample_weights = torch.as_tensor(prepared.weights, dtype=torch.float32, device=device)
    use_tf32 = bool(profile.get("tf32", True) and device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)

    prev_compiled = getattr(model, "_compiled_training_operator", None)
    prev_batch = getattr(model, "_compiled_training_batch", None)
    weighted_loss = 0.0
    weighted_terms: dict[str, float] = {}
    rms_parts = []
    try:
        for start in range(0, total_n, micro):
            end = min(total_n, start + micro)
            sub_n = end - start
            sub_cases = cases[start:end]
            frac = float(sub_n) / float(total_n)
            velocity = prepared.velocity[start:end].to(device, non_blocking=True)
            source = prepared.source[start:end].to(device, non_blocking=True)
            measured = prepared.receivers[start:end].to(device, non_blocking=True)
            use_comp = compiled_operator if (compiled_operator is not None and sub_n == micro) else None
            object.__setattr__(model, "_compiled_training_operator", use_comp)
            object.__setattr__(model, "_compiled_training_batch", sub_n if use_comp is not None else None)
            with gpu_math(device, tf32=use_tf32), torch.autocast(device.type, enabled=False), \
                    _capture_coefficients(model) as hidden:
                state = _encode(model, velocity, source, profile["activation_checkpointing"])
                chunks = [model.pressure(state, slot_part) for slot_part in slots.split(DECODE_BLOCK)]
            prediction = torch.cat(chunks, dim=1)
            target = torch.cat([part[start:end].to(device, non_blocking=True) for part in prepared.pressure], dim=1).detach()
            if prediction.shape != target.shape:
                raise ValueError("The W64 model did not predict the selected native frames")
            recipe_weights = [RECIPE_WEIGHTS.get(engine.part.models[medium]["recipe"], 1.0)
                              for medium, _ in sub_cases]
            with gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
                loss, terms = w64_film_loss(
                    prediction, target, slots, sample_weights, engine.matrix, measured,
                    epoch=epoch, recipe_weights=recipe_weights, source_supervision=source,
                    hidden=hidden if hidden else None,
                    spatial_projection_weight=float(spatial_weight))
            if not torch.isfinite(loss):
                raise FloatingPointError("The W64 FILM loss is nonfinite")
            with gpu_math(device, tf32=use_tf32):
                (loss * frac).backward()
            weighted_loss += float(loss.detach()) * frac
            for name, value in terms.items():
                scalar = float(value.detach().float().mean()) if torch.is_tensor(value) else float(value)
                weighted_terms[str(name)] = weighted_terms.get(str(name), 0.0) + scalar * frac
            with torch.no_grad():
                rms_parts.append((prediction.float() - target).square().mean((-1, -2)).sqrt().cpu().numpy())
            del state, chunks, prediction, target, loss, terms, hidden
    finally:
        object.__setattr__(model, "_compiled_training_operator", prev_compiled)
        object.__setattr__(model, "_compiled_training_batch", prev_batch)

    gradient = None
    if capture_gradient:
        gradient = torch.cat([
            parameter.grad.detach().float().flatten().cpu()
            if parameter.grad is not None else torch.zeros(parameter.numel(), dtype=torch.float32)
            for parameter in model.parameters()
        ])
    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradient_norm = clip_grad_norm_(trainable_params, GRADIENT_CLIP, error_if_nonfinite=True)
    if not any(parameter.grad is not None for parameter in trainable_params):
        raise RuntimeError("The W64 model did not receive supervision gradients")
    optimizer.step()
    sampler.observe(cases, prepared.frames, np.concatenate(rms_parts, axis=0))
    return {"loss": float(weighted_loss), "gradient_norm_before_clip": float(gradient_norm),
            "gradient_tensors": sum(parameter.grad is not None for parameter in trainable_params),
            "samples": total_n, "micro_batch": micro, "frames_per_sample": int(len(prepared.frames)),
            "frame_ids": [int(value) for value in prepared.frames],
            "loss_components": weighted_terms}, gradient

def _snapshot(model, sampler, data_io):
    if data_io is not None:
        data_io.discard(wait=True)
    cuda = torch.device("cuda")
    return {
        "model": cpu_copy(model.state_dict()),
        "sampler": sampler.state_dict(),
        "cpu_rng": torch.get_rng_state().clone(),
        "cuda_rng": torch.cuda.get_rng_state(cuda).clone() if torch.cuda.is_available() else None,
    }


def _restore(model, sampler, snapshot, device, data_io=None):
    if data_io is not None:
        data_io.discard(wait=True)
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    model.zero_grad(set_to_none=True)
    model.load_state_dict(snapshot["model"], strict=True)
    sampler.load_state_dict(snapshot["sampler"])
    torch.set_rng_state(snapshot["cpu_rng"])
    if snapshot["cuda_rng"] is not None and torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(snapshot["cuda_rng"], torch.device(device))


def _gradient_agreement(baseline_losses, baseline_gradients, candidate_losses, candidate_gradients):
    notes = []
    if len(candidate_losses) != len(baseline_losses) or len(candidate_gradients) != len(baseline_gradients):
        return {"passed": False, "steps": notes, "reason": "trial did not complete two updates"}
    for old_loss, new_loss, old_gradient, new_gradient in zip(
            baseline_losses, candidate_losses, baseline_gradients, candidate_gradients, strict=True):
        old_norm = old_gradient.norm().clamp_min(1e-20)
        new_norm = new_gradient.norm().clamp_min(1e-20)
        cosine = float((1.0 - 0.5 * (old_gradient / old_norm - new_gradient / new_norm).square().sum()).clamp(-1.0, 1.0))
        drift = abs(new_loss - old_loss) / max(abs(old_loss), 1e-12)
        notes.append({"loss_relative_drift": float(drift), "gradient_cosine": cosine,
                      "gradient_relative_l2": float((new_gradient - old_gradient).norm() / old_norm)})
    return {"steps": notes,
            "passed": len(notes) == 2 and max(note["loss_relative_drift"] for note in notes) <= PROBE_LOSS_DRIFT
            and min(note["gradient_cosine"] for note in notes) >= PROBE_GRAD_COSINE}


def _probe_trial(engine, model, sampler, data_io, order, *, batch, epoch, profile, compiled_operator,
                 repeats=2, timeout_seconds=None, measure=True):
    device = torch.device(engine.device)
    optimizer = _make_adamw(model.make_param_groups("stage_b", STAGE_B_PEAK_LR, weight_decay=WEIGHT_DECAY),
                            device=device)
    torch.cuda.reset_peak_memory_stats(device)
    losses, gradients, times = [], [], []
    if repeats:
        data_io.prefetch(sampler, order[:batch], block=DECODE_BLOCK)
    with _alarm(timeout_seconds if timeout_seconds is not None else 3600.0):
        for repeat in range(repeats):
            keys = order[repeat * batch:(repeat + 1) * batch]
            torch.cuda.synchronize(device)
            started = perf_counter()
            prepared = data_io.consume(sampler, keys)
            after = (repeat + 1) * batch
            if repeat + 1 < repeats:
                data_io.prefetch(sampler, order[after:after + batch], block=DECODE_BLOCK)
            metrics, gradient = train_step(
                engine, model, sampler, keys, optimizer, epoch=epoch, weights=None,
                spatial_weight=SPATIAL_PROJECTION_WEIGHT, profile=profile, prepared=prepared,
                compiled_operator=compiled_operator, capture_gradient=True)
            torch.cuda.synchronize(device)
            if measure:
                times.append(perf_counter() - started)
            losses.append(metrics["loss"])
            gradients.append(gradient)
    peak = torch.cuda.max_memory_reserved(device) / 2**30
    return {"ok": True, "batch": batch, "losses": losses, "gradients": gradients,
            "samples_per_second": (repeats * batch / sum(times)) if times and sum(times) > 0 else 0.0,
            "seconds": times, "peak_reserved_gib": float(peak),
            "training_compute": ("bf16_amp_tf32" if profile["bf16"] else
                                 "fp32_tf32" if profile["tf32"] else "fp32"),
            "compiled": compiled_operator is not None,
            "activation_checkpointing": profile["activation_checkpointing"]}


def _clean_trial_receipt(receipt):
    return {key: value for key, value in receipt.items() if key not in {"gradients"}}


def speed_probe(engine, model, sampler, data_io, order, args):
    """Pure FP32/TF32 speed probe for doubled batch=80 (NO FP16/BF16)."""
    device = torch.device(engine.device)
    started = perf_counter()
    deadline = started + float(args.probe_seconds)
    base_profile = {"name": "eager_fp32_tf32_b80_m40_all", "bf16": False, "tf32": True,
                    "compiled": False, "channels_last": False, "activation_checkpointing": True,
                    "batch": 80, "micro_batch": 40}
    if device.type != "cuda":
        return {"device": str(device), "probe_seconds": 0.0,
                "selected": _complete_profile({**base_profile, "tf32": False, "batch": 40, "micro_batch": 40}),
                "selection_reason": "CPU strict FP32 path"}, None

    snapshot = _snapshot(model, sampler, data_io)
    receipts = {"device": torch.cuda.get_device_name(device), "probe_seconds": float(args.probe_seconds),
                "precision_policy": "strict_pure_fp32_tf32_no_fp16_no_bf16",
                "baseline_eager": None, "candidates": {}, "state_restored_after_each_trial": True}
    previous_compiled = getattr(model, "_compiled_training_operator", None)
    try:
        _apply_channels_last(model, False, device)
        _probe_trial(engine, model, sampler, data_io, order, batch=80, epoch=3,
                     profile=base_profile, compiled_operator=None, repeats=1,
                     timeout_seconds=max(15.0, deadline - perf_counter()), measure=False)
        _restore(model, sampler, snapshot, device, data_io)
        baseline = _probe_trial(engine, model, sampler, data_io, order, batch=80, epoch=3,
                                profile=base_profile, compiled_operator=None, repeats=2,
                                timeout_seconds=max(15.0, deadline - perf_counter()))
        _restore(model, sampler, snapshot, device, data_io)
        receipts["baseline_eager"] = _clean_trial_receipt(baseline)

        candidate_groups = [
            ("m20_cl", 20, True, ("even",)),
            ("m40_cl", 40, True, (True,)),
        ]
        best_profile = None
        best_compiled = None
        best_sps = float(baseline["samples_per_second"])

        for grp_name, micro, use_cl, recomp_order in candidate_groups:
            if deadline - perf_counter() <= 15.0:
                receipts["candidates"][grp_name] = {"ok": False, "skipped": "probe budget exhausted"}
                break
            _apply_channels_last(model, use_cl, device)
            compiled = None
            try:
                with _alarm(max(5.0, deadline - perf_counter())):
                    compiled = torch.compile(model.operator, mode="default")
            except Exception as err:
                receipts["candidates"][grp_name] = {"ok": False, "error": f"compile failed: {err}"[:400]}
                continue
            for recomp in recomp_order:
                if deadline - perf_counter() <= 12.0:
                    break
                r_tag = "noRecomp" if recomp is False else (str(recomp) if isinstance(recomp, str) else "all")
                cname = f"fp32_tf32_compiled_b80_{grp_name}_{r_tag}"
                cur_profile = {"name": cname, "bf16": False, "tf32": True, "compiled": True,
                               "channels_last": bool(use_cl), "activation_checkpointing": recomp,
                               "batch": 80, "micro_batch": int(micro)}
                try:
                    _restore(model, sampler, snapshot, device, data_io)
                    _apply_channels_last(model, use_cl, device)
                    torch.cuda.empty_cache()
                    warmup = _probe_trial(engine, model, sampler, data_io, order, batch=80, epoch=3,
                                          profile=cur_profile, compiled_operator=compiled, repeats=1,
                                          timeout_seconds=max(5.0, deadline - perf_counter()), measure=False)
                    _restore(model, sampler, snapshot, device, data_io)
                    _apply_channels_last(model, use_cl, device)
                    trial = _probe_trial(engine, model, sampler, data_io, order, batch=80, epoch=3,
                                         profile=cur_profile, compiled_operator=compiled, repeats=2,
                                         timeout_seconds=max(5.0, deadline - perf_counter()))
                    cleaned = _clean_trial_receipt(trial)
                    cleaned["warmup"] = _clean_trial_receipt(warmup)
                    if trial["peak_reserved_gib"] > PROBE_MAX_RESERVED_GIB:
                        cleaned["ok"] = False
                        cleaned["error"] = f"peak_reserved_gib {trial['peak_reserved_gib']:.1f} > {PROBE_MAX_RESERVED_GIB}"
                        receipts["candidates"][cname] = cleaned
                        continue
                    if micro == 40:
                        ref_trial = baseline
                    else:
                        _restore(model, sampler, snapshot, device, data_io)
                        _apply_channels_last(model, False, device)
                        ref_prof = {**base_profile, "micro_batch": int(micro), "name": f"eager_ref_m{micro}"}
                        ref_trial = _probe_trial(engine, model, sampler, data_io, order, batch=80, epoch=3,
                                                 profile=ref_prof, compiled_operator=None, repeats=2,
                                                 timeout_seconds=max(5.0, deadline - perf_counter()))
                    check = _gradient_agreement(ref_trial["losses"], ref_trial["gradients"],
                                                trial["losses"], trial["gradients"])
                    cleaned["agreement"] = check
                    receipts["candidates"][cname] = cleaned
                    if check["passed"] and trial["samples_per_second"] > best_sps:
                        best_sps = float(trial["samples_per_second"])
                        best_profile = cur_profile
                        best_compiled = compiled
                    break
                except torch.cuda.OutOfMemoryError as oom:
                    torch.cuda.empty_cache()
                    receipts["candidates"][cname] = {"ok": False, "error": f"OOM(recompute={recomp}): {oom}"[:300]}
                except Exception as err:
                    receipts["candidates"][cname] = {"ok": False, "error": f"{type(err).__name__}: {err}"[:400]}
                finally:
                    _restore(model, sampler, snapshot, device, data_io)

        if best_profile is not None:
            _apply_channels_last(model, bool(best_profile.get("channels_last")), device)
            receipts["selected"] = _complete_profile(best_profile)
            receipts["selection_reason"] = (
                f"Pure FP32/TF32 winner {best_profile['name']} passed grad_cos>={PROBE_GRAD_COSINE} "
                f"at {best_sps:.2f} samples/s vs eager {baseline['samples_per_second']:.2f} samples/s"
            )
            receipts["probe_seconds_used"] = perf_counter() - started
            return receipts, best_compiled

        _apply_channels_last(model, False, device)
        receipts["selected"] = _complete_profile(base_profile)
        receipts["selection_reason"] = "Safe eager pure FP32/TF32 batch=80 fallback"
        receipts["probe_seconds_used"] = perf_counter() - started
        return receipts, None
    finally:
        object.__setattr__(model, "_compiled_training_operator", previous_compiled)
        _apply_channels_last(model, False, device)
        _restore(model, sampler, snapshot, device, data_io)

def _stage_a_lr(update_ordinal: int) -> float:
    if update_ordinal < STAGE_A_WARMUP_UPDATES:
        return STAGE_A_WARMUP_LR + (STAGE_A_PEAK_LR - STAGE_A_WARMUP_LR) * update_ordinal / (
            STAGE_A_WARMUP_UPDATES - 1)
    return STAGE_A_PEAK_LR


def _stage_b_lr(update_ordinal: int, samples_after_update: int, total_samples: int,
                warmup_end_samples: int) -> float:
    if update_ordinal < STAGE_B_WARMUP_UPDATES:
        return STAGE_B_WARMUP_LR + (STAGE_B_PEAK_LR - STAGE_B_WARMUP_LR) * update_ordinal / (
            STAGE_B_WARMUP_UPDATES - 1)
    width = max(1, total_samples - warmup_end_samples)
    progress = min(1.0, max(0.0, (samples_after_update - warmup_end_samples) / width))
    return STAGE_B_FINAL_LR + 0.5 * (STAGE_B_PEAK_LR - STAGE_B_FINAL_LR) * (1.0 + math.cos(math.pi * progress))


def _estimate_target_epochs(*, now, train_deadline, current_epoch, epoch_seconds, eval_seconds,
                            min_epochs, max_epochs, eval_epochs):
    if not epoch_seconds or epoch_seconds <= 0:
        return int(max_epochs)
    future_evals = sum(1 for epoch in eval_epochs if current_epoch < epoch <= max_epochs)
    remaining = max(0.0, train_deadline - now - future_evals * max(1.0, eval_seconds))
    additional = int(remaining // epoch_seconds)
    return int(min(max_epochs, max(min_epochs, current_epoch + additional)))


def _training_payload(*, model, optimizer, ema_model, sampler, profile, stage, epoch, resume_epoch,
                      offset, updates, stage_a_updates, target_epochs, epoch_seconds,
                      eval_history, best, reason=None):
    payload = {
        "format": "w64_film_2h_training_v1",
        "architecture": "macro_step_scno_w64_film",
        "epoch": int(epoch), "resume_epoch": int(resume_epoch), "offset": int(offset),
        "updates": int(updates), "stage": str(stage), "stage_a_updates": int(stage_a_updates),
        "target_epochs": int(target_epochs), "epoch_seconds": list(epoch_seconds),
        "training_profile": dict(profile), "eval_history": list(eval_history), "best": dict(best),
        "model": cpu_copy(model.state_dict()),
        "optimizer": cpu_copy(optimizer.state_dict()),
        "sampler": sampler.state_dict(),
        "ema": cpu_copy(ema_model.state_dict()) if ema_model is not None else None,
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": (torch.cuda.get_rng_state(torch.device("cuda")).clone()
                     if torch.cuda.is_available() else None),
    }
    if reason is not None:
        payload["stop_reason"] = str(reason)
    return payload


def _load_pt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_inference(path: Path, model, row, save_pt_lustre_safe):
    save_pt_lustre_safe({"state_dict": cpu_copy(model.state_dict()),
                         "epoch": int(row["epoch"]), "variant": row["variant"],
                         "scores_pct": row["scores_pct"],
                         "median_seconds": row["median_seconds"]}, path)


def _score_mean(row):
    return float(np.mean([row["scores_pct"][medium]["full"] for medium in row["scores_pct"]]))


def _update_markdown(path: Path, history):
    lines = ["# Fixed 76-shot IEEE FP32 evaluation", "",
             "The panel is the original 38 train_A plus 38 test_E shots. Lower full-waveform error is better.", "",
             "| Epoch | Variant | train_A full (%) | test_E full (%) | Mean (%) | Median s |",
             "|---:|---|---:|---:|---:|---:|"]
    for row in sorted(history, key=lambda item: (item["epoch"], item["variant"])):
        scores = row["scores_pct"]
        ta = scores.get("train_A_exact_initial", scores.get("train_A", {}))
        te = scores.get("test_E_exact_marmousi", scores.get("test_E", {}))
        lines.append(f"| {row['epoch']} | {row['variant']} | {ta['full']:.4f} | "
                     f"{te['full']:.4f} | {_score_mean(row):.4f} | "
                     f"{row['median_seconds']:.4f} |")
    atomic_text(path, "\n".join(lines) + "\n")


def _record_eval(args, engine, model, *, epoch, variant, history, best, save_pt_lustre_safe):
    try:
        row = strict_fixed_eval(engine, model, epoch=epoch, variant=variant)
    finally:
        if variant == "raw":
            model.train()
        else:
            model.eval()
    history.append(row)
    atomic_json(args.out / "EVALUATIONS" / f"EPOCH_{epoch:04d}_{variant.upper()}.json", row)
    mean_score = _score_mean(row)
    current = best.get(variant)
    if current is None or mean_score < current["mean_full"]:
        destination = args.out / ("BEST_EMA.pt" if variant == "ema" else "BEST_RAW.pt")
        _save_inference(destination, model, row, save_pt_lustre_safe)
        best[variant] = {"mean_full": mean_score, "epoch": int(epoch),
                         "scores_pct": row["scores_pct"], "median_seconds": row["median_seconds"],
                         "checkpoint": str(destination.resolve())}
    atomic_json(args.out / "BEST_FIXED_SCORE.json", best)
    _update_markdown(args.out / "FIXED_76_EPOCHS.md", history)
    atomic_json(args.out / "FIXED_76_EPOCHS.json", history)
    print(json.dumps({"evaluation": {"epoch": epoch, "variant": variant,
                                     "full_pct": {name: row["scores_pct"][name]["full"]
                                                  for name in row["scores_pct"]},
                                     "mean_full_pct": mean_score,
                                     "median_seconds": row["median_seconds"]}}), flush=True)
    return row


def _update_ema(ema_model, model):
    if ema_model is None:
        return
    with torch.no_grad():
        torch._foreach_lerp_(tuple(ema_model.parameters()), tuple(model.parameters()), 1.0 - EMA_DECAY)


def run(args):
    from macro_step_data import MacroStepData
    from macro_step_sampling import MacroFrameSampler
    from fast_io_and_sobol import FastMacroStepTrainIO as MacroStepTrainIO
    from native_panel_scoring import PANELS
    from spatial_film_readout import (E38_DEFAULT_DIR, MacroStepSCNOW64FiLM,
                                      save_pt_lustre_safe)
    try:
        from train_full_epoch_joint import official_training_groups
    except ImportError as error:
        raise ImportError("official_training_groups must be importable from the registered pipeline") from error

    try:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time()
    hard_finish = started + float(args.max_wall_minutes) * 60.0
    if args.stop_at_unix is not None:
        hard_finish = min(hard_finish, float(args.stop_at_unix))
    train_deadline = hard_finish - FINAL_RESERVE_SECONDS
    args.out.mkdir(parents=True, exist_ok=True)

    engine = MacroStepData(args.device)
    device = torch.device(engine.device)
    groups, registered = official_training_groups(engine.part)
    if len(registered) != SAMPLES or any(len(engine.part.validation[name]) != 38 for name in PANELS):
        raise ValueError("The registered TRAIN or original fixed 76-shot roster changed")

    checkpoint_path = Path(args.e38_checkpoint)
    model = MacroStepSCNOW64FiLM.from_e38_checkpoint(checkpoint_dir=checkpoint_path, device="cpu")
    model = model.to(device=device, memory_format=torch.channels_last)
    sampler = MacroFrameSampler(registered, args.seed)
    data_io = MacroStepTrainIO(engine, registered, workers=args.io_workers,
                               pin_memory=(device.type == "cuda"))

    stage = "stage_a"
    optimizer = None
    ema_model = None
    profile = None
    epoch_seconds = []
    eval_history = []
    best = {"raw": None, "ema": None}
    updates = 0
    stage_a_updates = 0
    start_epoch = 1
    offset = 0
    target_epochs = int(args.max_epochs)
    last_eval_seconds = 60.0
    stop_reason = None
    stop_signal = {"name": None}

    def signal_stop(signum, _frame):
        stop_signal["name"] = signal.Signals(signum).name

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, signal_stop)
    signal.signal(signal.SIGTERM, signal_stop)

    def stopped():
        nonlocal stop_reason
        if stop_reason is None and stop_signal["name"] is not None:
            stop_reason = stop_signal["name"]
        if stop_reason is None and time() >= train_deadline:
            stop_reason = "training_deadline"
        return stop_reason is not None

    def switch_stage(next_stage: str):
        nonlocal stage, optimizer
        stage = next_stage
        model.set_stage(stage)
        if ema_model is not None:
            ema_model.set_stage(stage)
        base_lr = STAGE_A_PEAK_LR if stage == "stage_a" else STAGE_B_PEAK_LR
        optimizer = _make_adamw(model.make_param_groups(stage, base_lr, weight_decay=WEIGHT_DECAY),
                                device=device)

    with data_io, (args.out / "UPDATES.jsonl").open("a", encoding="utf-8") as log:
        atomic_json(args.out / "TRAINING_DATA_CACHE.json", data_io.receipt)
        if args.resume is not None:
            checkpoint = _load_pt(Path(args.resume))
            if checkpoint.get("format") != "w64_film_2h_training_v1":
                raise ValueError("Resume requires a w64_film_2h_training_v1 checkpoint")
            stage = checkpoint["stage"]
            model.set_stage(stage)
            base_lr = STAGE_A_PEAK_LR if stage == "stage_a" else STAGE_B_PEAK_LR
            optimizer = _make_adamw(model.make_param_groups(stage, base_lr, weight_decay=WEIGHT_DECAY),
                                    device=device)
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            sampler.load_state_dict(checkpoint["sampler"])
            if checkpoint.get("ema") is not None:
                ema_model = deepcopy(model).eval().requires_grad_(False)
                ema_model.set_stage(stage)
                ema_model.load_state_dict(checkpoint["ema"], strict=True)
            profile = _complete_profile(checkpoint["training_profile"])
            start_epoch = int(checkpoint["resume_epoch"])
            offset = int(checkpoint["offset"])
            updates = int(checkpoint["updates"])
            stage_a_updates = int(checkpoint["stage_a_updates"])
            target_epochs = int(checkpoint["target_epochs"])
            epoch_seconds = list(checkpoint.get("epoch_seconds", []))
            eval_history = list(checkpoint.get("eval_history", []))
            best = checkpoint.get("best", best)
            torch.set_rng_state(checkpoint["torch_rng"])
            if checkpoint.get("cuda_rng") is not None and device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            if args.profile_json is not None and device.type == "cuda":
                loaded_probe = json.loads(Path(args.profile_json).read_text(encoding="utf-8"))
                profile = _complete_profile(loaded_probe["selected"])
                _apply_channels_last(model, bool(profile.get("channels_last")), device, optimizer=optimizer)
                loaded_probe["resumed"] = True
                loaded_probe["reused_verified_probe"] = str(Path(args.profile_json).resolve())
                atomic_json(args.out / "SPEED_PROBE.json", loaded_probe)
                probe_receipt = loaded_probe
            elif args.reprobe_speed and device.type == "cuda":
                probe_order = training_order(groups, args.seed, start_epoch, part=engine.part)
                probe_receipt, probed_compiled = speed_probe(engine, model, sampler, data_io, probe_order, args)
                probe_receipt["resumed"] = True
                probe_receipt["source"] = str(Path(args.resume).resolve())
                atomic_json(args.out / "SPEED_PROBE.json", probe_receipt)
                model.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats(device)
                profile = _complete_profile(probe_receipt["selected"])
                _apply_channels_last(model, bool(profile.get("channels_last")), device, optimizer=optimizer)
            else:
                _apply_channels_last(model, bool(profile.get("channels_last")), device, optimizer=optimizer)
                probe_receipt = {"resumed": True, "profile": profile,
                                 "source": str(Path(args.resume).resolve())}
                atomic_json(args.out / "SPEED_PROBE.json", probe_receipt)
        else:
            model.set_stage("stage_b")
            probe_order = training_order(groups, args.seed, 1, part=engine.part)
            probe_receipt, probed_compiled = speed_probe(engine, model, sampler, data_io, probe_order, args)
            atomic_json(args.out / "SPEED_PROBE.json", probe_receipt)
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            profile = _complete_profile(probe_receipt["selected"])
            _apply_channels_last(model, bool(profile.get("channels_last")), device, optimizer=optimizer)
            switch_stage("stage_a")
            e0 = _record_eval(args, engine, model, epoch=0, variant="raw", history=eval_history,
                              best=best, save_pt_lustre_safe=save_pt_lustre_safe)
            for medium, expected in E0_EXPECTED.items():
                observed = e0["scores_pct"][medium]["full"]
                if abs(observed - expected) > E0_TOLERANCE_PP:
                    raise RuntimeError(f"Epoch 0 {medium} score {observed:.4f}% differs from registered "
                                       f"{expected:.2f}% by more than {E0_TOLERANCE_PP} pp")
            last_eval_seconds = max(last_eval_seconds, e0["median_seconds"] * 152.0)
            save_pt_lustre_safe(_training_payload(
                model=model, optimizer=optimizer, ema_model=None, sampler=sampler, profile=profile,
                stage="stage_a", epoch=0, resume_epoch=1, offset=0, updates=0,
                stage_a_updates=0, target_epochs=target_epochs, epoch_seconds=epoch_seconds,
                eval_history=eval_history, best=best), args.out / "LATEST.pt")
            start_epoch, offset = 1, 0

        compiled_operator = locals().get("probed_compiled", None)
        if compiled_operator is None and profile.get("compiled"):
            compiled_operator = torch.compile(model.operator, mode="default")
        model.train()
        if ema_model is not None:
            ema_model.eval()
        batch = int(profile["batch"])
        eval_epochs = {0, int(args.stage_a_epochs), 2, *EVAL_EPOCHS}
        current_epoch = start_epoch
        final_state = None
        while current_epoch <= target_epochs:
            if stopped():
                break
            order = training_order(groups, args.seed, current_epoch, part=engine.part)
            epoch_started = perf_counter()
            if offset < SAMPLES:
                data_io.prefetch_ahead(sampler, order, offset, batch, block=DECODE_BLOCK)
            while offset < SAMPLES:
                if stopped():
                    break
                keys = order[offset:offset + batch]
                next_offset = offset + len(keys)
                prepared = data_io.consume(sampler, keys)
                if next_offset < SAMPLES:
                    data_io.prefetch_ahead(sampler, order, next_offset, batch, block=DECODE_BLOCK)
                if stage == "stage_a":
                    learning_rate = _stage_a_lr(updates)
                else:
                    stage_b_ordinal = updates - stage_a_updates
                    total_b_samples = max(1, (target_epochs - int(args.stage_a_epochs)) * SAMPLES)
                    b_before = max(0, (current_epoch - int(args.stage_a_epochs) - 1) * SAMPLES + offset)
                    b_after = b_before + len(keys)
                    learning_rate = _stage_b_lr(
                        stage_b_ordinal, b_after, total_b_samples,
                        min(total_b_samples, STAGE_B_WARMUP_UPDATES * batch))
                _set_lr(optimizer, learning_rate)
                begin = perf_counter()
                metrics, _ = train_step(
                    engine, model, sampler, keys, optimizer, epoch=current_epoch, weights=None,
                    spatial_weight=SPATIAL_PROJECTION_WEIGHT, profile=profile, prepared=prepared,
                    compiled_operator=compiled_operator)
                _update_ema(ema_model, model)
                engine.sync()
                elapsed = perf_counter() - begin
                updates += 1
                offset = next_offset
                receipt = {"epoch": current_epoch, "updates": updates, "seen": offset,
                           "samples_per_second": len(keys) / elapsed,
                           "learning_rate": learning_rate, "stage": stage,
                           "training_compute": profile["training_compute"],
                           "compiled": bool(profile["compiled"]),
                           "activation_checkpointing": profile["activation_checkpointing"],
                           **metrics}
                if device.type == "cuda":
                    receipt["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
                log.write(json.dumps(receipt, allow_nan=False) + "\n")
                log.flush()
                if stage == "stage_a" and updates == STAGE_A_WARMUP_UPDATES:
                    print(json.dumps({"stage_a_warmup_complete": updates,
                                      "learning_rate": learning_rate}), flush=True)
            if stopped():
                break
            if offset != SAMPLES:
                raise RuntimeError("Training epoch ended before consuming the full registered roster")
            epoch_seconds.append(perf_counter() - epoch_started)
            offset = 0

            if stage == "stage_a" and current_epoch >= int(args.stage_a_epochs):
                _record_eval(args, engine, model, epoch=current_epoch, variant="raw",
                             history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
                if ema_model is None:
                    ema_model = deepcopy(model).eval().requires_grad_(False)
                _record_eval(args, engine, model=ema_model, epoch=current_epoch, variant="ema",
                             history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
                stage_a_updates = updates
                target_epochs = _estimate_target_epochs(
                    now=time(), train_deadline=train_deadline, current_epoch=current_epoch,
                    epoch_seconds=float(np.mean(epoch_seconds)),
                    eval_seconds=max(60.0, last_eval_seconds), min_epochs=args.min_epochs,
                    max_epochs=args.max_epochs, eval_epochs=eval_epochs)
                switch_stage("stage_b")
                model.set_stage("stage_b")
                if ema_model is not None:
                    ema_model.set_stage("stage_b")
                atomic_json(args.out / "STAGE_TRANSITION.json", {
                    "stage_a_end_epoch": current_epoch, "stage_a_updates": updates,
                    "target_epochs": target_epochs, "max_wall_minutes": args.max_wall_minutes,
                    "train_deadline_unix": train_deadline})
            elif stage == "stage_b":
                first_b_epoch = int(args.stage_a_epochs) + 1
                if current_epoch in (first_b_epoch, start_epoch):
                    revised = _estimate_target_epochs(
                        now=time(), train_deadline=train_deadline, current_epoch=current_epoch,
                        epoch_seconds=float(epoch_seconds[-1]),
                        eval_seconds=max(60.0, last_eval_seconds), min_epochs=args.min_epochs,
                        max_epochs=args.max_epochs, eval_epochs=eval_epochs)
                    target_epochs = max(current_epoch, revised)
                    atomic_json(args.out / "TARGET_EPOCHS.json", {
                        "epoch": current_epoch, "target_epochs": target_epochs,
                        "mean_epoch_seconds": float(np.mean(epoch_seconds)),
                        "train_deadline_unix": train_deadline})

            should_eval = current_epoch in eval_epochs or current_epoch == target_epochs
            if stage == "stage_b" and should_eval:
                already_done = {(row["epoch"], row["variant"]) for row in eval_history}
                if (current_epoch, "raw") not in already_done:
                    _record_eval(args, engine, model, epoch=current_epoch, variant="raw",
                                 history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
                if ema_model is not None and (current_epoch, "ema") not in already_done:
                    _record_eval(args, engine, model=ema_model, epoch=current_epoch, variant="ema",
                                 history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
                last_eval_seconds = max(last_eval_seconds, 60.0)

            payload = _training_payload(
                model=model, optimizer=optimizer, ema_model=ema_model, sampler=sampler,
                profile=profile, stage=stage, epoch=current_epoch,
                resume_epoch=current_epoch + 1, offset=0, updates=updates,
                stage_a_updates=stage_a_updates, target_epochs=target_epochs,
                epoch_seconds=epoch_seconds, eval_history=eval_history, best=best)
            save_pt_lustre_safe(payload, args.out / "LATEST.pt")
            print(json.dumps({"epoch": current_epoch, "stage": stage, "updates": updates,
                              "batch": batch, "epoch_seconds": epoch_seconds[-1],
                              "target_epochs": target_epochs,
                              "best_mean_full_pct": {name: value["mean_full"]
                                                     for name, value in best.items() if value}}), flush=True)
            if current_epoch >= target_epochs:
                save_pt_lustre_safe(payload, args.out / "FINAL.pt")
                final_state = (current_epoch, offset, updates)
                break
            current_epoch += 1

        if stopped():
            final_epoch = current_epoch if offset else max(0, current_epoch - 1)
            payload = _training_payload(
                model=model, optimizer=optimizer, ema_model=ema_model, sampler=sampler,
                profile=profile, stage=stage, epoch=current_epoch,
                resume_epoch=current_epoch, offset=offset, updates=updates,
                stage_a_updates=stage_a_updates, target_epochs=target_epochs,
                epoch_seconds=epoch_seconds, eval_history=eval_history, best=best,
                reason=stop_reason)
            save_pt_lustre_safe(payload, args.out / "STOPPED.pt")
            atomic_json(args.out / "STOPPED.json", {
                "reason": stop_reason, "epoch": current_epoch, "offset": offset,
                "updates": updates, "final_eval_epoch": final_epoch,
                "checkpoint": str((args.out / "STOPPED.pt").resolve())})
            final_state = (final_epoch, offset, updates)

        if final_state is not None:
            final_epoch = int(final_state[0])
            already = {(row["epoch"], row["variant"]) for row in eval_history}
            if (final_epoch, "raw") not in already:
                _record_eval(args, engine, model, epoch=final_epoch, variant="raw",
                             history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
            if ema_model is not None and (final_epoch, "ema") not in already:
                _record_eval(args, engine, model=ema_model, epoch=final_epoch, variant="ema",
                             history=eval_history, best=best, save_pt_lustre_safe=save_pt_lustre_safe)
            atomic_json(args.out / "COMPLETE.json", {
                "status": "stopped" if stopped() else "complete",
                "final_eval_epoch": final_epoch, "updates": updates,
                "best": best, "eval_history": eval_history,
                "elapsed_seconds": time() - started})
        return 0


def main(argv=None):
    from spatial_film_readout import E38_DEFAULT_DIR

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--e38-checkpoint", type=Path, default=E38_DEFAULT_DIR)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-wall-minutes", type=float, default=115.0)
    parser.add_argument("--stop-at-unix", type=int)
    parser.add_argument("--stage-a-epochs", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--min-epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument("--probe-seconds", type=float, default=90.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--reprobe-speed", action="store_true")
    parser.add_argument("--profile-json", type=Path)
    args = parser.parse_args(argv)
    if args.stage_a_epochs < 1 or args.min_epochs < args.stage_a_epochs + 1:
        parser.error("--min-epochs must be greater than --stage-a-epochs")
    if args.max_epochs < args.min_epochs:
        parser.error("--max-epochs must be at least --min-epochs")
    if args.probe_seconds <= 0 or args.max_wall_minutes <= 0:
        parser.error("probe and wall-clock budgets must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
