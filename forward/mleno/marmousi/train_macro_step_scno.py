"""Train independent MacroStepSCNO on the registered native Marmousi archive."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import gc
from hashlib import sha256
import json
from math import acos, cos, isfinite, pi, sqrt
from pathlib import Path
import signal
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time

import numpy as np
import torch

from macro_step_sampling import FRAME_BUDGET, FRAMES, MacroFrameSampler
from macro_step_scno import ieee_product


SIDE = 201
SAMPLES = 3992
INITIAL_LR = 1.5e-3
WEIGHT_DECAY = 1.e-4
WARMUP_INITIAL_LR = 2.e-4
FINAL_LR = 5.e-5
WARMUP_UPDATES = 5
LR_HORIZON_EPOCH = 50
TRAINING_PROTOCOL = "macro_step_v4_latent_residual"
RECIPE_WEIGHTS = {"D": 1.8, "E": 1.8, "C": 1., "F": 1., "A": .7, "B": .7}
TAIL_TO_FULL_GRADIENT_LIMIT = .20
WAVEFORM_CORRELATION_WEIGHT = .10
TIME_SLOPE_WEIGHT = .10
LEGACY_AUXILIARY_WEIGHTS = (.25, .45)
OLD_E11_FULL_PCT = (68.73977919048248, 66.3527051443616)
OLD_E11_CHECKPOINT_SHA256 = "0f572c7f144158af92388948d58291d33b7f6918419bcd26e8d8b74637163662"
TAIL_ADDED_SSE_LIMIT_PCT_FULL = .05
SPEED_PROFILE_VERSION = 4
TAIL_REFRESH_UPDATES = 8


class ScoreStopped(RuntimeError):
    """Deliberate interruption between sealed fixed-panel shots."""


@contextmanager
def gpu_math(device, *, tf32):
    """Keep TF32 scoped to CUDA training, including the checkpoint recomputations."""
    if torch.device(device).type != "cuda":
        yield
        return
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = tf32
        cudnn.allow_tf32 = tf32
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous


def detach_interval(epoch):
    return 4 if epoch == 1 else 8 if epoch == 2 else 16


def _cosine_phase(samples, warmup_end_sample, schedule):
    endpoint = schedule["end_epoch"] * SAMPLES
    anchor = schedule.get("resume_anchor")
    if anchor is None:
        width = endpoint - warmup_end_sample
        return min(1., max(0., (samples - warmup_end_sample) / width)), 1. / width
    width = endpoint - anchor["samples"]
    u = min(1., max(0., (samples - anchor["samples"]) / width))
    rate = anchor["initial_rate_ratio"] - 1.
    span = 1. - anchor["phase"]
    phase = anchor["phase"] + span * (u + rate * u * (1. - u)**2)
    return phase, span * (1. + rate * (1. - u) * (1. - 3. * u)) / width


def continuation_lr_schedule(previous, optimizer, samples, warmup_end_sample):
    schedule = {"warmup_formal_updates": WARMUP_UPDATES, "start": WARMUP_INITIAL_LR,
                "peak": INITIAL_LR, "end": FINAL_LR, "end_epoch": LR_HORIZON_EPOCH,
                "cosine_clock": "registered unique samples consumed"}
    if previous is None or samples < warmup_end_sample or warmup_end_sample <= 0:
        return schedule
    if previous["end_epoch"] == LR_HORIZON_EPOCH:
        return previous
    if samples >= LR_HORIZON_EPOCH * SAMPLES:
        raise ValueError("The new cosine endpoint must follow the restored sample cursor")
    group = optimizer.param_groups[0]
    saved_lr = group["lr"] / group.get("lr_multiplier", 1.)
    phase = acos(min(1., max(-1., 2. * (saved_lr - FINAL_LR) / (INITIAL_LR - FINAL_LR) - 1.))) / pi
    _, slope = _cosine_phase(samples, warmup_end_sample, previous)
    ratio = slope * (LR_HORIZON_EPOCH * SAMPLES - samples) / max(1. - phase, 1.e-12)
    tangent = min(3., max(0., ratio))
    schedule["resume_anchor"] = {"samples": samples, "base_lr": saved_lr, "phase": phase,
                                 "initial_rate_ratio": tangent, "previous_end_epoch": previous["end_epoch"],
                                 "matched_initial_slope": tangent == ratio}
    return schedule


def scheduled_learning_rate(updates, samples_after_update, warmup_end_sample, schedule=None):
    if schedule is not None and "v5w_warmup_updates" in schedule and "anti_start_sample" not in schedule:
        count = schedule["v5w_warmup_updates"]
        if updates < count:
            return schedule["warmup_start"] + (schedule["peak"] - schedule["warmup_start"]) * updates / (count - 1)
        if not 0 < warmup_end_sample < schedule["final_samples"]:
            raise ValueError("Missing V5-W warmup sample cursor")
        schedule = {**schedule, "anti_start_sample": warmup_end_sample}
    if schedule is not None and "anti_start_sample" in schedule:
        from macro_step_antioscillation import sample_lr

        return sample_lr(schedule, samples_after_update)
    if updates < WARMUP_UPDATES:
        return WARMUP_INITIAL_LR + (INITIAL_LR - WARMUP_INITIAL_LR) * updates / (WARMUP_UPDATES - 1)
    schedule = schedule or {"end_epoch": LR_HORIZON_EPOCH}
    if not 0 < warmup_end_sample < schedule["end_epoch"] * SAMPLES:
        raise ValueError("The cosine schedule needs the registered cursor at the end of warm-up")
    progress, _ = _cosine_phase(samples_after_update, warmup_end_sample, schedule)
    return FINAL_LR + .5 * (INITIAL_LR - FINAL_LR) * (1. + cos(pi * progress))


def set_update_lr(optimizer, updates, samples_after_update, warmup_end_sample, schedule=None):
    value = scheduled_learning_rate(updates, samples_after_update, warmup_end_sample, schedule)
    for group in optimizer.param_groups:
        group["lr"] = value * group.get("lr_multiplier", 1.)
    return value


V4_LR_MULTIPLIERS = {"readout_source": 1., "propagation": .65, "recurrent_gain": .20}


def make_v4_optimizer(model, device):
    """Keep optimizer motion of the sixteen-times-shared residual gain small."""
    params = {name: [] for name in V4_LR_MULTIPLIERS}
    for name, tensor in model.named_parameters():
        if name == "operator.step_decay" or name.endswith(".mix.weight"):
            group = "recurrent_gain"
        elif (name.startswith(("operator.coefficients.", "operator.src_in.", "operator.fb_in."))
              or name in ("operator.src_gain", "macro_readout_delta", "macro_prev_readout_delta")):
            group = "readout_source"
        else:
            group = "propagation"
        params[group].append(tensor)
    groups = [{"params": params[name], "name": name, "lr_multiplier": scale,
               "lr": WARMUP_INITIAL_LR * scale} for name, scale in V4_LR_MULTIPLIERS.items()]
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY, fused=torch.device(device).type == "cuda")


def training_loss(prediction, target, frame_ids, weights, observation, measured, *, epoch=1, recipe_weights=None,
                  source_supervision=None, tail_override=None, auxiliary_weights=None, v5w_formal=False):
    """Native pressure and receiver objectives with eight early macro windows."""
    pressure_sse = (prediction.float() - target.float()).square().sum(dim=(-1, -2))
    pressure_energy = target.float().square().sum(dim=(-1, -2))
    pressure_cross = (prediction.float() * target.float()).sum(dim=(-1, -2))
    prediction_energy = prediction.float().square().sum(dim=(-1, -2))
    trace = ieee_product(prediction[:, :, :4].flatten(2).float(), observation.float())
    waveform_sse = (trace - measured.float()).square().sum(dim=-1)
    waveform_energy = measured.float().square().sum(dim=-1)
    ids = torch.as_tensor(frame_ids, device=prediction.device)
    weights = torch.as_tensor(weights, device=prediction.device, dtype=torch.float32)[None]
    sample = torch.ones_like(pressure_sse[:, 0]) if recipe_weights is None else torch.as_tensor(
        recipe_weights, device=prediction.device, dtype=torch.float32)
    if sample.shape != pressure_sse.shape[:1]:
        raise ValueError("Expected one recipe weight for each native training sample")
    sample = sample / sample.mean()

    def relative(sse, energy, inclusion, floor_fraction=.01):
        full_energy = (energy * weights).sum(dim=1).clamp_min(1.e-12)
        denominator = (energy * inclusion).sum(dim=1)
        floor = floor_fraction * full_energy * inclusion.ne(0).any(dim=1)
        return (sample * (sse * inclusion).sum(dim=1) / denominator.maximum(floor).clamp_min(1.e-12)).mean()

    window_weights = weights * (ids[None] // 50 == torch.arange(8, device=ids.device)[:, None])
    numerators = ieee_product(pressure_sse, window_weights.T)
    energies = ieee_product(pressure_energy, window_weights.T)
    full_energy = (pressure_energy * weights).sum(dim=1)
    early_floor = .005 if v5w_formal else .02
    early_windows = (sample[:, None] * numerators / energies.maximum(early_floor * full_energy[:, None])
                     .clamp_min(1.e-12)).mean(dim=0)
    multipath_weights = weights * ((150 <= ids) & (ids <= 250))
    phase_weights = torch.cat((weights, multipath_weights), dim=0)
    frame_energy = ieee_product(pressure_energy, phase_weights.T)
    coarse_norm = (.12 ** 2 * frame_energy + ieee_product(prediction_energy, phase_weights.T)).clamp_min(1.e-12)
    correlation = ieee_product(pressure_cross, phase_weights.T) / (frame_energy.clamp_min(1.e-12) * coarse_norm).sqrt()
    correlation_loss = (sample[:, None] * (1. - correlation)).mean()
    # Compare secants on the actual sampled time grid, without opening adjacent labels.
    interval = (ids[1:] - ids[:-1]).clamp_min(1)
    support = ((ids[1:] <= 400) & (ids[:-1] >= 60)).to(weights)
    slope_weight = support / interval
    pressure_delta = prediction[:, 1:].float() - prediction[:, :-1].float()
    target_delta = target[:, 1:].float() - target[:, :-1].float()
    slope_error = ieee_product((pressure_delta - target_delta).square().sum((-2, -1)), slope_weight)
    slope_energy = ieee_product(target_delta.square().sum((-2, -1)), slope_weight)
    slope_loss = (sample * slope_error / slope_energy.maximum(.001 * full_energy).clamp_min(1.e-12)).mean()
    components = {
        "full": relative(pressure_sse, pressure_energy, weights),
        "multipath": relative(pressure_sse, pressure_energy, multipath_weights),
        "b5": relative(waveform_sse, waveform_energy, weights),
        "last_half": relative(pressure_sse, pressure_energy, weights * (ids >= 700), floor_fraction=1.e-5),
        "early_macro_mean": early_windows.mean(),
        "waveform_correlation": correlation_loss,
        "sampled_early_time_slope": slope_loss,
    }
    tail_weight = 0. if tail_override is None else tail_override
    loss = components["full"] + .5 * components["multipath"] + .3 * components["b5"]
    if v5w_formal:
        post = weights * ((251 <= ids) & (ids <= 400))
        components["post_multipath"] = relative(pressure_sse, pressure_energy, post, floor_fraction=.003)
        loss = loss + .35 * components["post_multipath"]
    if tail_weight:
        loss = loss + tail_weight * components["last_half"]
    loss = loss + .4 * components["early_macro_mean"]
    correlation_weight, slope_coefficient = ((WAVEFORM_CORRELATION_WEIGHT, TIME_SLOPE_WEIGHT) if v5w_formal
                                             else auxiliary_weights or LEGACY_AUXILIARY_WEIGHTS)
    loss = loss + correlation_weight * correlation_loss + slope_coefficient * slope_loss
    if source_supervision is not None:
        from macro_step_source_curriculum import SOURCE_LOSS_WEIGHT, near_source_loss

        components["near_source"] = near_source_loss(prediction, target, ids, weights, source_supervision, sample)
        loss = loss + SOURCE_LOSS_WEIGHT * components["near_source"]
    return loss, {**components, **{f"macro_{i:02d}": value for i, value in enumerate(early_windows)}}


def gradient_norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    norms = [gradient.detach().float().norm() for gradient in gradients if gradient is not None]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else loss.new_zeros(())


def capped_tail_loss(full, tail, parameters, requested_weight):
    full_norm = gradient_norm(full, parameters)
    nominal_norm = gradient_norm(requested_weight * tail, parameters)
    if not (torch.isfinite(full_norm) and torch.isfinite(nominal_norm)):
        raise FloatingPointError("The full or tail parameter gradient is nonfinite")
    limit = (.995 * TAIL_TO_FULL_GRADIENT_LIMIT) * full_norm
    scale = limit / nominal_norm.maximum(limit).clamp_min(torch.finfo(nominal_norm.dtype).tiny)
    scale = torch.where(nominal_norm == 0., 1., scale)
    return requested_weight * scale * tail, {
        "full_gradient_norm": float(full_norm),
        "last_half_gradient_norm_weighted_requested": float(nominal_norm),
        "last_half_gradient_norm_weighted_effective": float(scale * nominal_norm),
        "last_half_gradient_scale": float(scale),
        "last_half_loss_weight_effective": requested_weight * float(scale),
    }


def case_inputs(part, key):
    medium, shot = key
    velocity = np.load(part.root / part.models[medium]["velocity_path"], allow_pickle=False)
    if velocity.shape != (SIDE, SIDE):
        raise ValueError(f"Expected native velocity for {key}")
    return torch.as_tensor(velocity, dtype=torch.float32), torch.as_tensor(part.source_table[shot], dtype=torch.float32)


def receiver_labels(part, key, frames):
    directory = Path(part.directory(key))
    trace = np.load(directory / "b5.npy", mmap_mode="r", allow_pickle=False)
    if trace.shape != (FRAMES, SIDE):
        raise ValueError(f"Expected the native receiver archive for {key}")
    return trace[frames].astype(np.float32, copy=False)


def train_step(engine, model, sampler, cases, optimizer, *, detach_interval,
               io_workers=4, decode_block=64, activation_checkpointing=None, epoch=1,
               source_curriculum=True, tail_override=None, prepared=None, bf16=True, tf32=False,
               spatial_projection_weight=0., tail_cache=None, update_index=None, capture_gradient=None,
               auxiliary_weights=None, v5w_formal=False):
    device = torch.device(engine.device)
    amp = device.type == "cuda" and bf16
    if prepared is None:
        from sampled_pressure_io import SampledPressureIO

        frames, weights = sampler.sample(cases)
        inputs = [case_inputs(engine.part, key) for key in cases]
        velocity, source = (torch.stack(items).to(device) for items in zip(*inputs, strict=True))
        measured = engine.tensor(np.stack([receiver_labels(engine.part, key, frames) for key in cases])) / engine.scale
        reading = SampledPressureIO.from_training(engine, cases, frames, block=decode_block, workers=io_workers)
    else:
        frames, weights = prepared.frames, prepared.weights
        velocity = prepared.velocity.to(device, non_blocking=True)
        source = prepared.source.to(device, non_blocking=True)
        measured = prepared.receivers.to(device, non_blocking=True)
        reading = nullcontext(iter(prepared.pressure))
    if frames.shape != (FRAME_BUDGET,) or len(set(frames)) != FRAME_BUDGET:
        raise ValueError("Training can open at most the registered 64 unique label frames per sample")
    slots = torch.as_tensor(frames, device=device)
    optimizer.zero_grad(set_to_none=True)
    predicted, reference = [], []
    hidden = []
    capture = (model.operator.coefficients.register_forward_pre_hook(lambda _layer, inputs: hidden.append(inputs[0]))
               if spatial_projection_weight else nullcontext())
    with gpu_math(device, tf32=amp or tf32), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        with reading as reader:
            with capture:
                state = model.encode(velocity, source, detach_interval=detach_interval,
                                     activation_checkpointing=activation_checkpointing)
            for part in slots.split(decode_block):
                predicted.append(model.pressure(state, part))
                reference.append(reader.take_reference(engine) if prepared is None
                                 else next(reader).to(device, non_blocking=True))
    prediction, target = torch.cat(predicted, dim=1), torch.cat(reference, dim=1).detach()
    if prediction.shape != target.shape:
        raise ValueError("The MacroStepSCNO did not predict the selected native frames")
    recipe_weights = [RECIPE_WEIGHTS[engine.part.models[medium]["recipe"]] for medium, _ in cases]
    with gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
        loss, terms = training_loss(prediction, target, slots, weights, engine.matrix, measured,
                                    epoch=epoch, recipe_weights=recipe_weights,
                                    source_supervision=source if source_curriculum else None, tail_override=0.,
                                    auxiliary_weights=auxiliary_weights, v5w_formal=v5w_formal)
        if spatial_projection_weight:
            from gate_macro_step_v4_a800 import latent_projection_loss

            terms["latent_projection"] = latent_projection_loss(hidden, frames, weights, target)
            loss = loss + spatial_projection_weight * terms["latent_projection"]
    tail_weight = 0. if tail_override is None else tail_override
    tail_receipt = {"last_half_loss_weight_effective": 0.}
    with gpu_math(device, tf32=amp or tf32):
        if tail_weight:
            refresh = (tail_cache is None or update_index is None or tail_cache.get("weight") != tail_weight
                       or update_index - tail_cache.get("update", update_index) >= TAIL_REFRESH_UPDATES)
            if refresh:
                trainable = tuple(p for p in model.parameters() if p.requires_grad)
                tail_term, tail_receipt = capped_tail_loss(terms["full"], terms["last_half"], trainable, tail_weight)
                tail_receipt["tail_gradient_scope"] = "all_trainable_parameters"
                tail_receipt["tail_scale_certified_this_update"] = True
                if tail_cache is not None and update_index is not None:
                    tail_cache.update(weight=tail_weight, update=update_index, scale=tail_receipt["last_half_gradient_scale"])
                loss = loss + tail_term
            else:
                # Ratios from different sampled batches cannot certify today's full-parameter cap.
                tail_receipt.update(tail_scale_certified_this_update=False, last_half_gradient_scale=0.,
                                    last_tail_certified_update=tail_cache["update"],
                                    last_tail_certified_scale=tail_cache["scale"])
        if not torch.isfinite(loss):
            raise FloatingPointError("The native MacroStepSCNO loss is nonfinite")
        loss.backward()
    if capture_gradient is not None:
        capture_gradient(model)
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    gradient_tensors = sum(parameter.grad is not None for parameter in model.parameters())
    if gradient_tensors == 0:
        raise RuntimeError("The macro-step student did not receive supervision gradients")
    optimizer.step()
    with torch.no_grad():
        rms = (prediction.float() - target).square().mean((-1, -2)).sqrt().cpu().numpy()
        sampler.observe(cases, frames, rms)
    return {"loss": float(loss.detach()), "gradient_norm_before_clip": float(gradient),
            "gradient_tensors": gradient_tensors, "samples": len(cases), "frames_per_sample": len(frames),
            "frame_ids": frames.tolist(),
            "last_half_loss_weight": tail_weight, **tail_receipt,
            "training_compute": "bf16_amp_tf32" if amp else "fp32_tf32" if tf32 else "fp32",
            "prefetched_native_pressure": prepared is not None,
            "recipe_weights_batch_mean_one": (np.asarray(recipe_weights) / np.mean(recipe_weights)).tolist(),
            "loss_components": {key: float(value.detach()) for key, value in terms.items()}}


def training_order(groups, seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    rows = [[tuple(group[i]) for i in rng.permutation(len(group))] for group in groups]
    order = [rows[index][slot] for slot in range(4) for index in rng.permutation(len(rows))]
    if len(order) != SAMPLES or len(set(order)) != SAMPLES:
        raise ValueError("Every registered sample must appear exactly once per training epoch")
    return order


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return deepcopy(value)


def probe_capacity(engine, model, sampler, optimizer, order, *, initial, cap, epoch, budget, block, io_workers,
                   updates, warmup_end_sample, source_curriculum=True, tail_override=None,
                   data_io=None, bf16=True, tf32=False, offset=0, verify_precision=False,
                   lr_schedule=None, known_profile=None, auxiliary_weights=None, min_stable_batch=1,
                   v5w_formal=False, spatial_projection_weight=0., stop_probe=None):
    """Compare measured training throughput for real two-update CUDA trials."""
    device = torch.device(engine.device)
    if device.type != "cuda":
        raise ValueError("A training-capacity receipt requires the actual CUDA device")
    weights, moments, samples = cpu_copy(model.state_dict()), cpu_copy(optimizer.state_dict()), sampler.state_dict()
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    started = perf_counter()
    trials, observations = [], {}
    probe_order = order[offset:] + order[:offset]
    previous_compiled = getattr(model, "_compiled_training_operator", None)
    previous_batch = getattr(model, "_compiled_training_batch", None)
    if v5w_formal:
        from macro_step_antioscillation import V5W_MAX_RESERVED_GIB, V5W_WARMUP_UPDATES, select_capacity

        if bf16 or not tf32 or verify_precision:
            raise ValueError("V5-W capacity uses FP32+TF32 eager only")

    def selection(rows):
        if v5w_formal:
            return select_capacity(rows, V5W_MAX_RESERVED_GIB)
        return max((row for row in rows if row["ok"]),
                   key=lambda row: (row["samples_per_second"], row["batch"]), default=None)

    def restore():
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        gc.collect()
        torch.cuda.empty_cache()
        model.load_state_dict(weights, strict=True)
        optimizer.load_state_dict(deepcopy(moments))
        sampler.load_state_dict(samples)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)

    def compile_timeout(_signum, _frame):
        raise TimeoutError("The compiled update trial exceeded its time budget")

    def trial(batch, checkpointing, *, capture=False, compiled=None, repeats=2, timeout_seconds=None):
        ticks, rates, problem = [], [], None
        losses, gradients = [], []
        tail_certificate = {}
        trial_warmup_end = warmup_end_sample

        def capture_gradient(current):
            if any(p.dtype != torch.float32 or (p.grad is not None and p.grad.dtype != torch.float32)
                   for p in current.parameters()):
                raise RuntimeError("Expected FP32 parameters and gradients in precision comparison")
            gradients.append(torch.cat([p.grad.detach().flatten().cpu() if p.grad is not None
                                        else torch.zeros(p.numel(), dtype=torch.float32)
                                        for p in current.parameters()]))

        object.__setattr__(model, "_compiled_training_operator", compiled)
        object.__setattr__(model, "_compiled_training_batch", batch)
        torch.cuda.reset_peak_memory_stats(device)
        previous_handler = None
        if timeout_seconds is not None:
            previous_handler = signal.signal(signal.SIGALRM, compile_timeout)
            signal.alarm(timeout_seconds)
        try:
            for repeat in range(repeats):
                if stop_probe is not None and stop_probe():
                    problem = "probe stopped at an update boundary"
                    break
                torch.cuda.synchronize(device)
                tick = perf_counter()
                keys = probe_order[repeat * batch:(repeat + 1) * batch]
                cursor = (epoch - 1) * SAMPLES + min(SAMPLES, offset + (repeat + 1) * batch)
                prepared = None
                if data_io is not None:
                    if repeat == 0:
                        data_io.prefetch(sampler, keys, block=block)
                    prepared = data_io.consume(sampler, keys)
                    if repeat == 0 and repeats > 1:
                        data_io.prefetch(sampler, probe_order[batch:2 * batch], block=block)
                rates.append(set_update_lr(optimizer, updates + repeat, cursor, trial_warmup_end, lr_schedule))
                metrics = train_step(engine, model, sampler, keys,
                                     optimizer, detach_interval=16 if v5w_formal else detach_interval(epoch), io_workers=io_workers,
                                     decode_block=block, activation_checkpointing=checkpointing, epoch=epoch,
                                     source_curriculum=source_curriculum, tail_override=tail_override,
                                     prepared=prepared, bf16=bf16, tf32=tf32, tail_cache=tail_certificate,
                                     update_index=updates + repeat + 1,
                                     capture_gradient=capture_gradient if capture else None,
                                     auxiliary_weights=auxiliary_weights, v5w_formal=v5w_formal,
                                     spatial_projection_weight=spatial_projection_weight)
                if updates + repeat + 1 == (V5W_WARMUP_UPDATES if v5w_formal else WARMUP_UPDATES):
                    trial_warmup_end = cursor
                torch.cuda.synchronize(device)
                ticks.append(perf_counter() - tick)
                losses.append(metrics["loss"])
                if metrics["samples"] != batch or metrics["frames_per_sample"] != FRAME_BUDGET:
                    raise RuntimeError("A capacity probe must run two real native training batches")
        except torch.OutOfMemoryError as error:
            problem = str(error).splitlines()[0]
        finally:
            if previous_handler is not None:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_handler)
            object.__setattr__(model, "_compiled_training_operator", previous_compiled)
            object.__setattr__(model, "_compiled_training_batch", previous_batch)
            peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
            peak_allocated = torch.cuda.max_memory_allocated(device) / 2**30
            try:
                if data_io is not None:
                    data_io.discard(wait=True)
            finally:
                restore()
        row = {"batch": batch, "ok": len(ticks) == repeats and problem is None, "step_seconds": ticks,
               "trial_learning_rates": rates, "losses": losses, "activation_checkpointing": checkpointing,
               "training_compute": "bf16_amp_tf32" if bf16 else "fp32_tf32" if tf32 else "fp32",
               "peak_reserved_gib": peak_reserved, "peak_allocated_gib": peak_allocated, "error": problem}
        if row["ok"]:
            row["samples_per_second"] = repeats * batch / sum(ticks)
        return row, gradients

    if v5w_formal:
        initial_configurations = tuple((batch, True) for batch in (32, 36, 40, 44, 48) if batch <= cap)
    elif known_profile is not None:
        initial_configurations = ((known_profile["batch"], known_profile["activation_checkpointing"]),)
    else:
        initial_configurations = ((min(initial, cap), True), (min(24, cap), "even"), (min(32, cap), "even"))
    eager_warmup = None
    for batch, checkpointing in dict.fromkeys(initial_configurations):
        if stop_probe is not None and stop_probe():
            break
        if verify_precision and known_profile is not None:
            eager_warmup, _ = trial(batch, checkpointing, repeats=1)
        row, grads = trial(batch, checkpointing, capture=verify_precision)
        trials.append(row)
        if grads:
            observations[batch, checkpointing] = grads
    for batch in (32, 16, 8, 4, 2, 1):
        if selection(trials) is not None or (stop_probe is not None and stop_probe()):
            break
        if min_stable_batch <= batch <= cap and (batch, True) not in initial_configurations:
            row, grads = trial(batch, True, capture=verify_precision)
            trials.append(row)
            if grads:
                observations[batch, True] = grads
    selected = selection(trials)
    successful = [row for row in trials if selection([row]) is not None]
    receipt = {"profile_version": SPEED_PROFILE_VERSION, "detach_interval": 16 if v5w_formal else detach_interval(epoch),
               "tail_gradient_cap_active": bool(tail_override), "trials": trials, "termination": "measured_configurations",
               "decode_block": block, "probe_budget_seconds": budget,
               "max_stable_tested_batch": max((row["batch"] for row in successful), default=0),
               "profile_seconds": perf_counter() - started, "probe_updates_saved": False,
               "selection_policy": "highest_measured_samples_per_second"}
    if v5w_formal:
        receipt.update(max_reserved_gib=V5W_MAX_RESERVED_GIB, spatial_projection_weight=spatial_projection_weight)
    if selected is None:
        return receipt, None, None
    preflight, compiled_operator = None, None
    if verify_precision:
        eager = selected
        batch, checkpointing = eager["batch"], eager["activation_checkpointing"]
        eager_grads = observations[batch, checkpointing]

        def agreement(reported, measured):
            notes = []
            if reported["ok"]:
                for old_loss, new_loss, a, b in zip(eager["losses"], reported["losses"], eager_grads, measured, strict=True):
                    norm_a, norm_b = a.norm().clamp_min(1.e-20), b.norm().clamp_min(1.e-20)
                    angular = float((1. - .5 * (a / norm_a - b / norm_b).square().sum()).clamp(-1., 1.))
                    notes.append({"loss_relative_drift": abs(new_loss - old_loss) / max(abs(old_loss), 1.e-12),
                                  "gradient_cosine": angular,
                                  "gradient_relative_l2": float((b - a).norm() / norm_a)})
            return {"steps": notes, "passed": len(notes) == 2 and all(
                n["loss_relative_drift"] <= .005 and n["gradient_cosine"] >= .995
                and n["gradient_relative_l2"] <= .10 for n in notes)}

        compiled, compiled_check, candidate, compiled_warmup = None, None, None, None

        try:
            candidate = torch.compile(model.operator, mode="default")
            compiled_warmup, _ = trial(batch, checkpointing, compiled=candidate, repeats=1, timeout_seconds=120)
            if not compiled_warmup["ok"]:
                raise RuntimeError(compiled_warmup["error"] or "Compiled warmup failed")
            compiled, grads = trial(batch, checkpointing, capture=True, compiled=candidate, timeout_seconds=90)
            compiled_check = agreement(compiled, grads)
        except Exception as error:
            compiled = {"ok": False, "error": str(error)[:1600] if str(error) else type(error).__name__}
        finally:
            object.__setattr__(model, "_compiled_training_operator", previous_compiled)
            object.__setattr__(model, "_compiled_training_batch", previous_batch)
        if compiled_check and compiled_check["passed"] and compiled["samples_per_second"] > eager["samples_per_second"]:
            selected, compiled_operator = compiled, candidate
        preflight = {"state_restored_after_each_trial": True, "batch": batch, "activation_checkpointing": checkpointing,
                     "fp32_tf32_eager": eager, "compiled_default": compiled, "compiled_agreement": compiled_check,
                     "eager_warmup": eager_warmup, "compiled_warmup": compiled_warmup,
                     "selected_training_compute": selected["training_compute"],
                     "selected_compiled": compiled_operator is not None,
                     "timing_scope": "two real train updates including data and gradient capture; discarded warmup timed separately"}
    return {**receipt, **selected}, preflight, compiled_operator


@torch.inference_mode()
def forecast(engine, model, case, block):
    velocity, source = case_inputs(engine.part, case)
    engine.sync()
    start = perf_counter()
    with gpu_math(engine.device, tf32=False), torch.autocast(torch.device(engine.device).type, enabled=False):
        state = model.encode(velocity.to(engine.device)[None], source.to(engine.device)[None],
                             activation_checkpointing=False)
        frames = torch.arange(FRAMES, device=engine.device)
        pressure = torch.cat([model.pressure(state, part)[0].float() for part in frames.split(block)])
        trace = engine.observe(pressure)
    pressure, trace = pressure.cpu(), trace.cpu()
    engine.sync()
    finished = perf_counter() - start
    if (pressure.shape != (FRAMES, SIDE, SIDE) or trace.shape != (FRAMES, SIDE)
            or not pressure.isfinite().all() or not trace.isfinite().all()
            or torch.count_nonzero(pressure[0]) or torch.count_nonzero(pressure[:, 0])
            or not torch.equal(4. * pressure[1], pressure[2])):
        raise RuntimeError("Expected all 801 finite native frames with stationary initial data and free surface")
    return pressure, trace, finished


def score_case(directory, pressure, receivers):
    from native_panel_scoring import score_shot, squared

    metrics = score_shot(directory, pressure, receivers)
    reference = np.load(directory / "pressure.npy", mmap_mode="r", allow_pickle=False)
    for key, lo, hi in (("first075", 0, 150), ("pre_multipath", 60, 150), ("post_multipath", 250, 400)):
        metrics[key] = [squared(pressure[lo:hi] - reference[lo:hi]), squared(reference[lo:hi])]
    return metrics


def pooled(rows):
    result = {}
    for key in rows[0]:
        error, energy = np.sum([row[key] for row in rows], axis=0, dtype=np.float64)
        if not np.isfinite([error, energy]).all() or energy <= 0:
            raise ValueError(f"Invalid pooled reference energy for {key}")
        result[key] = float(100 * sqrt(error / energy))
    result["at_4_absolute_rms_pa"] = float(sqrt(sum(row["at_4"][0] for row in rows) / (len(rows) * SIDE * SIDE)))
    result["last_half_sse_pct_full_reference"] = float(
        100. * sum(row["last_half"][0] for row in rows) / sum(row["full"][1] for row in rows))
    return result


def fixed_score(engine, model, checkpoint, out, panels, block, epoch, *, weights_variant=None, stop_score=None):
    from score_travel import atomic_json, digest

    out.mkdir(parents=True, exist_ok=True)
    identity = digest(checkpoint / "MANIFEST.json")
    weight_identity = {}
    if weights_variant is not None:
        from macro_step_antioscillation import state_digest

        manifest = json.loads((checkpoint / "MANIFEST.json").read_bytes())
        if weights_variant == "raw":
            weights_sha = manifest["files"]["weights.zip"]["sha256"]
        elif weights_variant == "ema":
            weights_sha = state_digest(model.state_dict())
            if weights_sha != manifest["details"]["ema_weights_sha256"]:
                raise ValueError("EMA inference weights do not match the checkpoint manifest")
        else:
            raise ValueError(f"Unknown inference weights {weights_variant}")
        weight_identity = {"weights_variant": weights_variant, "weights_sha256": weights_sha}
    model.eval()
    if stop_score is not None and stop_score():
        raise ScoreStopped("Fixed-panel scoring stopped before its next forecast")
    # Heat the kernels before measuring the first scored source.
    first = panels[0], sorted(engine.part.validation[panels[0]])[0]
    forecast(engine, model, first, block)
    scores, timings = {}, {}
    def score_sealed(path, directory, seal, fields):
        row = {**seal, "scores": {"candidate": score_case(directory, *fields)}}
        atomic_json(path, row)
        return row

    with ThreadPoolExecutor(max_workers=1) as scorer:
        for medium in panels:
            rows, pending = {}, None
            shots = sorted(engine.part.validation[medium])
            for shot in shots:
                if stop_score is not None and stop_score():
                    raise ScoreStopped("Fixed-panel scoring stopped before its next forecast")
                path = out / f"{medium}_{shot:02d}.json"
                if path.is_file():
                    row = json.loads(path.read_bytes())
                    if (row["checkpoint_sha256"] != identity or row["medium"] != medium or row["shot"] != shot
                            or row["partition_sha256"] != engine.part.sha
                            or any(row.get(key) != value for key, value in weight_identity.items())):
                        raise ValueError("Interrupted evaluation contains scores from another checkpoint")
                    if weight_identity:
                        seal = json.loads((out / f"FORECAST_{path.name}").read_bytes())
                        if seal != {name: value for name, value in row.items() if name != "scores"}:
                            raise ValueError("Cached raw/EMA score does not match its forecast seal")
                    rows[shot] = row
                    continue
                key = medium, shot
                pressure, trace, elapsed = forecast(engine, model, key, block)
                fields = [(v * engine.scale).float().contiguous().numpy() for v in (pressure, trace)]
                seal = {"checkpoint_sha256": identity, "partition_sha256": engine.part.sha,
                        "medium": medium, "shot": shot, "seconds": elapsed,
                        "pressure_sha256": sha256(memoryview(fields[0]).cast("B")).hexdigest(),
                        "receivers_sha256": sha256(memoryview(fields[1]).cast("B")).hexdigest(), **weight_identity}
                atomic_json(out / f"FORECAST_{medium}_{shot:02d}.json", seal)
                if pending is not None:
                    row = pending.result()
                    rows[row["shot"]] = row
                # The worker may open references only after this shot's seal has been written.
                pending = scorer.submit(score_sealed, path, Path(engine.part.directory(key)), seal, fields)
            if pending is not None:
                row = pending.result()
                rows[row["shot"]] = row
            if len(rows) != 38:
                raise ValueError("The original fixed Marmousi panels must contain exactly 38 shots each")
            scores[medium] = pooled([rows[shot]["scores"]["candidate"] for shot in shots])
            timings[medium] = [rows[shot]["seconds"] for shot in shots]
    elapsed = median(t for seconds in timings.values() for t in seconds)
    atomic_json(out / "EVALUATION.json", {"checkpoint_sha256": identity, "partition_sha256": engine.part.sha,
                "epoch": epoch, "shots": 76, "frames": FRAMES, "grid": [SIDE, SIDE], "timestep_s": .005,
                "grid_spacing_m": 10., "scores_pct": scores, "median_seconds": elapsed,
                "median_seconds_by_panel": {medium: median(seconds) for medium, seconds in timings.items()},
                "inputs": ["velocity", "known_source", "weights"],
                "inference_compute": "fp32", "inference_tf32": False, **weight_identity,
                "timing_scope": "same-device single-shot 801 pressure and receiver samples returned to host",
                "score_io": "one previous sealed shot scored while the next GPU forecast runs"})
    return scores, elapsed


def epoch_gate(epoch, panels, current, previous, median_seconds, device_type, history=()):
    truth, initial = panels
    improvement = ({medium: previous[medium]["full"] - current[medium]["full"] for medium in panels}
                   if previous is not None else None)
    trajectory = [*history, {"epoch": epoch, "scores_pct": current}]
    first_three = trajectory[-3:]
    verified_first_three = [row["epoch"] for row in first_three] == [1, 2, 3]
    old_gain = {name: base - current[name]["full"] for name, base in zip(panels, OLD_E11_FULL_PCT, strict=True)}
    changes = []
    if verified_first_three:
        for earlier, later in zip(first_three[:-1], first_three[1:]):
            a, b = earlier["scores_pct"], later["scores_pct"]
            changes.append({"epochs": [earlier["epoch"], later["epoch"]],
                            "full_improved_pp": {name: a[name]["full"] - b[name]["full"] for name in panels},
                            "last_half_added_sse_pct_full_reference": {
                                name: b[name]["last_half_sse_pct_full_reference"] - a[name]["last_half_sse_pct_full_reference"]
                                for name in panels}})
    full_sequence = verified_first_three and all(value >= 8. for record in changes
                                                 for value in record["full_improved_pp"].values())
    late_safe = verified_first_three and all(isfinite(value) and value <= TAIL_ADDED_SSE_LIMIT_PCT_FULL
                                             for record in changes
                                             for value in record["last_half_added_sse_pct_full_reference"].values())
    gates = {"truth_full_below_45_pct": current[truth]["full"] < 45.,
             "initial_full_below_35_pct": current[initial]["full"] < 35.,
             "both_full_improved_from_old_e11": all(value > 0. for value in old_gain.values()),
             "both_full_improved_8pp_on_each_transition": full_sequence,
             "no_last_half_divergence_on_either_transition": late_safe,
             "same_gpu_inference_at_most_point_5_seconds": device_type == "cuda" and median_seconds <= .5}
    accepted_quality = (gates["truth_full_below_45_pct"] and gates["initial_full_below_35_pct"]) or (
        full_sequence and late_safe)
    approved = (gates["both_full_improved_from_old_e11"] and gates["same_gpu_inference_at_most_point_5_seconds"]
                and accepted_quality)
    last_five = trajectory[-5:]
    plateau = (epoch >= 10 and len(last_five) == 5
               and [row["epoch"] for row in last_five] == list(range(epoch - 4, epoch + 1))
               and all(b["scores_pct"][name]["full"] > 15.
                       and a["scores_pct"][name]["full"] - b["scores_pct"][name]["full"] < .5
                       for a, b in zip(last_five[:-1], last_five[1:]) for name in panels))
    later_drift = previous is not None and any(
        current[medium][window] >= previous[medium][window]
        for medium in panels for window in ("multipath", "post_multipath", "last_half"))
    early_but_drift = all(current[medium]["first075"] < 20. for medium in panels) and later_drift
    return {"epoch": epoch, "scores_pct": current, "full_improvement_pp": improvement,
            "median_seconds": median_seconds, "e3_acceptance": gates if epoch == 3 else None,
            "old_e11_checkpoint_sha256": OLD_E11_CHECKPOINT_SHA256,
            "old_e11_full_improvement_pp": old_gain, "e1_to_e3_transitions": changes,
            "last_half_divergence_limit_pct_full_reference": TAIL_ADDED_SSE_LIMIT_PCT_FULL,
            "approved_for_extended_training": epoch == 3 and approved,
            "plateau_stop": plateau,
            "plateau_rule": "four consecutive gains below 0.5 pp on both panels with both errors above 15%",
            "consider_k8_32_bases_and_feedback_noise": epoch == 3 and early_but_drift}


def health_receipt(records, *, failure=None):
    last = records[-1] if records else None
    recent = records[-5:]
    medians = {key: median(record[key] for record in recent) for key in ("full", "gradient_norm_before_clip")} if recent else None

    def acceptable(values):
        return (values is not None and isfinite(values["full"]) and isfinite(values["gradient_norm_before_clip"])
                and values["full"] < .90 and values["gradient_norm_before_clip"] < 50.)

    latest_ok, median_ok = acceptable(last), acceptable(medians)
    return {"epoch": 1, "formal_updates_only": True, "updates_reviewed": len(records), "records": records,
            "latest": last, "last_five_medians": medians, "failure": failure,
            "thresholds": {"full_strictly_below": .90, "gradient_strictly_below": 50.},
            "latest_passed": latest_ok, "recent_medians_passed": median_ok,
            "passed": failure is None and len(records) == 10 and (latest_ok or median_ok)}


def save_checkpoint(out, model, optimizer, sampler, metadata, device, *, ema_model=None):
    from checkpoint_bundle import publish

    with TemporaryDirectory(prefix="macro-step-training-") as temporary:
        stage = Path(temporary)
        torch.save(cpu_copy(model.state_dict()), stage / "weights.zip")
        state = {"optimizer": optimizer.state_dict(), "sampler": sampler.state_dict(),
                 "cpu_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        if ema_model is not None:
            from macro_step_antioscillation import state_digest

            state["ema_weights"] = cpu_copy(ema_model.state_dict())
            metadata = {**metadata, "ema_weights_sha256": state_digest(state["ema_weights"])}
        torch.save(state, stage / "training.pt")
        return publish(stage, out, metadata)


def restore_checkpoint(path, model, optimizer, sampler, device, expected_manifest):
    from checkpoint_bundle import materialize

    with TemporaryDirectory(prefix="macro-step-restore-") as temporary:
        scratch = Path(temporary)
        if materialize(path, scratch) != expected_manifest:
            raise ValueError("Checkpoint changed while loading")
        model.load_state_dict(torch.load(scratch / "weights.zip", map_location="cpu", weights_only=True), strict=True)
        state = torch.load(scratch / "training.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        return state.get("ema_weights")


def load_v5w_warm(engine, checkpoint, case):
    from audit_macro_checkpoint_spatial_span import load_model
    from compare_registered_epoch_scores import PANELS, completed_score, rows
    from pilot_macro_e38_width96 import expand_width

    details = json.loads((checkpoint / "MANIFEST.json").read_bytes())["details"]
    source_epoch = details["epoch"]
    directory, evaluation, _, native = completed_score(checkpoint.parent, source_epoch)
    if checkpoint.name != f"EPOCH_{source_epoch:04d}" or not native or evaluation.get("weights_variant", "raw") != "raw":
        raise ValueError("V5-W warm start requires a complete registered raw checkpoint with sealed fixed scores")
    for panel in PANELS:
        if len(list(rows(directory, panel, evaluation, native))) != 38:
            raise ValueError("Missing a sealed fixed-panel warm-start score")
    base, identity = load_model(engine, checkpoint, weights_variant="raw")
    if identity != evaluation["checkpoint_sha256"]:
        raise ValueError("V5-W warm-start weights differ from the scored source")
    model = expand_width(base, prev_step_readout=True)
    reference = forecast(engine, base, case, 64)[0]
    widened = forecast(engine, model, case, 64)[0]
    drift = float((reference - widened).norm() / reference.norm().clamp_min(1.e-20))
    velocity, source = [x.to(engine.device)[None] for x in case_inputs(engine.part, case)]
    source[:, 4].zero_()
    with torch.inference_mode(), gpu_math(engine.device, tf32=False):
        zero_source = not bool(model(velocity, source).count_nonzero())
    if not zero_source or not isfinite(drift) or drift >= .01:
        raise ValueError(f"V5-W warm start failed: zero_source={zero_source}, relative_drift={drift}")
    return model, evaluation["scores_pct"], {"source_checkpoint": str(checkpoint.resolve()),
            "source_checkpoint_sha256": identity, "source_epoch": source_epoch,
            "source_width": base.architecture_config()["width"], "initial_pressure_relative_drift": drift,
            "zero_source_exact": zero_source, "warm_optimizer": "new AdamW for the new formal protocol"}


def run(args):
    from macro_step_data import MacroStepData
    from macro_step_progress import e3_continuation, trajectory_policy
    from macro_step_source_curriculum import tail_weight_for_epoch
    from macro_step_scno import MacroStepSCNO
    from macro_step_train_io import MacroStepTrainIO
    from native_panel_scoring import PANELS
    from score_travel import atomic_json, digest
    from train_full_epoch_joint import official_training_groups

    v5w_formal = getattr(args, "v5w_formal", False)
    anti_enabled = getattr(args, "anti_oscillation", False) or v5w_formal
    auxiliary_weights = None
    if anti_enabled:
        import macro_step_antioscillation as anti

        auxiliary_weights = anti.AUXILIARY_WEIGHTS
    if v5w_formal:
        from macro_step_v5w_handoff import cutoff_snapshot, fixed_epoch_record, fixed_ledger_markdown, handoff_candidate
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = MacroStepData(args.device)
    device = torch.device(engine.device)
    bf16 = device.type == "cuda" and args.precision == "bf16"
    tf32 = device.type == "cuda" and args.precision == "fp32_tf32"
    training_compute = "bf16_amp_tf32" if bf16 else "fp32_tf32" if tf32 else "fp32"
    if v5w_formal and (not tf32 or "A800" not in torch.cuda.get_device_name(device).upper()):
        raise ValueError("The V5-W formal run requires the registered A800 FP32+TF32 compute path")
    if bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("The selected CUDA device has no BF16 training support")
    groups, registered = official_training_groups(engine.part)
    if len(registered) != SAMPLES or any(len(engine.part.validation[name]) != 38 for name in PANELS):
        raise ValueError("The registered TRAIN or original fixed 76-shot roster changed")
    args.out.mkdir(parents=True, exist_ok=True)
    start_epoch, offset, updates = 1, 0, 0
    previous, profile = None, None
    warmup_end_sample, health_records = 0, []
    source_curriculum, first_release_epoch = True, None
    score_history = []
    manifest = None
    continued_e3 = None
    tail_certificate = {}
    anti_config, anti_progress = None, None
    formal_origin = None
    stop_reason = None
    last_checkpoint = args.resume or (args.warm_from_checkpoint if v5w_formal else None)
    cutoff = args.physics_handoff_at_unix
    cutoff_path = args.out / f"M4_CUTOFF_{cutoff}.json" if cutoff is not None else None
    cutoff_record = (json.loads(cutoff_path.read_bytes()) if v5w_formal and cutoff_path is not None
                     and cutoff_path.is_file() else None)

    def record_cutoff_if_due():
        nonlocal cutoff_record
        if v5w_formal and cutoff_record is None:
            candidate = cutoff_snapshot(score_history, PANELS, cutoff, time())
            if candidate is not None:
                cutoff_record = candidate
                atomic_json(cutoff_path, candidate)
                atomic_json(args.out / "M4_CUTOFF.json", candidate)

    def write_stop(epoch, offset, path, reason):
        receipt = {"reason": reason, "epoch": epoch, "updates": updates,
                   "training_samples": offset, "checkpoint": str(path.resolve()) if path else None}
        if reason == "physics_handoff_time":
            receipt["latest_physics_eligible_epoch"] = score_history[-1]["epoch"]
        atomic_json(args.out / "STOPPED.json", receipt)

    def stop_after_update(signum, _frame):
        nonlocal stop_reason
        stop_reason = signal.Signals(signum).name

    def stop_requested(*, allow_handoff=True):
        nonlocal stop_reason
        if stop_reason is None and args.stop_at_unix is not None and time() >= args.stop_at_unix:
            stop_reason = "allocation_deadline_buffer"
        if (allow_handoff and not v5w_formal and stop_reason is None and args.physics_handoff_at_unix is not None
                and time() >= args.physics_handoff_at_unix and score_history
                and score_history[-1]["epoch"] > 0
                and all(row["full"] <= 18. for row in score_history[-1]["scores_pct"].values())):
            stop_reason = "physics_handoff_time"
        return stop_reason is not None

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, stop_after_update)
    signal.signal(signal.SIGTERM, stop_after_update)

    if args.resume:
        manifest = json.loads((args.resume / "MANIFEST.json").read_bytes())
        metadata = manifest["details"]
        if (metadata["architecture"] != "macro_step_scno" or metadata.get("training_protocol") != TRAINING_PROTOCOL
                or metadata["partition_sha256"] != engine.part.sha
                or metadata["seed"] != args.seed or metadata["frames_per_sample"] != FRAME_BUDGET
                or bool(metadata.get("v5w_formal")) != v5w_formal):
            raise ValueError("Resume requires MacroStepSCNO V4 and the same registered data identity")
        if v5w_formal:
            if (metadata["planned_epochs"] != args.epochs
                    or metadata["v5w_spatial_projection_weight"] != args.spatial_projection_weight):
                raise ValueError("Resume V5-W with the recorded epoch horizon and spatial projection setting")
            formal_origin = metadata["v5w_origin"]
        architecture = metadata["model_config"]
        completed = metadata["epoch_complete"]
        start_epoch = metadata["epoch"] + int(completed)
        offset = 0 if completed else metadata["training_samples"]
        updates = metadata["updates"]
        profile = metadata["training_profile"]
        previous = metadata["previous_scores_pct"]
        warmup_end_sample = metadata["warmup_end_sample"]
        health_records = metadata.get("health_first_ten_records", [])
        first_release_epoch = metadata.get("source_first_tail_release_epoch")
        score_history = metadata["epoch_score_history"]
        tail_certificate = metadata.get("tail_gradient_certificate") or {}
        anti_config = metadata.get("anti_oscillation")
        if anti_config is not None and not anti_enabled:
            raise ValueError("Resume the B32 continuation with --anti-oscillation")
        anti_progress = metadata.get("anti_progress") if anti_enabled else None
        if anti_enabled and anti_config is None:
            if not completed:
                raise ValueError("The B32 continuation requires a complete scored origin epoch")
            first_release_epoch, tail_certificate = None, {}
        if args.continue_existing_e3:
            continued_e3 = e3_continuation(args.out)
            if (start_epoch != 4 or not completed or args.resume.resolve() != (args.out / "EPOCH_0003").resolve()
                    or training_compute != "fp32" or device.type != "cuda"
                    or not continued_e3["passed"] or continued_e3["original_gate_passed"]):
                raise ValueError("The E3 checkpoint and original run do not qualify for the new continuation gate")
        if offset and profile is not None and profile.get("profile_version") == SPEED_PROFILE_VERSION:
            args.decode_block = metadata.get("decode_block", args.decode_block)
    elif any(args.out.iterdir()):
        raise ValueError("Specify the MacroStepSCNO checkpoint when appending to an existing output directory")
    else:
        architecture = json.loads(args.model_config.read_bytes()) if args.model_config else {}
    if v5w_formal and not manifest:
        warm_case = ("train_C_0048", 3)
        if warm_case not in set(map(tuple, registered)):
            raise ValueError("The registered ordinary warm-transfer comparison is missing")
        model, previous, formal_origin = load_v5w_warm(engine, args.warm_from_checkpoint, warm_case)
        score_history = [{"epoch": 0, "scores_pct": previous}]
        atomic_json(args.out / "WARM_START_V5W.json", {**formal_origin, "scores_pct": previous})
    else:
        model = MacroStepSCNO(**architecture).to(device=device, memory_format=torch.channels_last)
    architecture = model.architecture_config()
    if architecture.get("basis_version") != 3 or architecture.get("architecture_version") != 4:
        raise ValueError("The formal trainer requires V4 with the registered Hermite basis")
    if v5w_formal and (architecture["width"], architecture["macro_steps"], architecture["frames_per_step"],
                       architecture["prev_step_readout"]) != (96, 16, 50, True):
        raise ValueError("Expected V5-W width 96, 16 by 50 native frames and previous-step readout")
    if args.warm_start is not None:
        model.load_state_dict(torch.load(args.warm_start, map_location="cpu", weights_only=True), strict=True)
    sampler = MacroFrameSampler(registered, args.seed)
    optimizer = make_v4_optimizer(model, device)
    checkpoint_schedule = manifest["details"].get("learning_rate_schedule") if manifest else None
    restored_ema = restore_checkpoint(args.resume, model, optimizer, sampler, device, manifest) if manifest else None
    consumed_samples = (start_epoch - 1) * SAMPLES + offset
    ema_model = None
    if anti_enabled:
        ema_model = deepcopy(model).eval().requires_grad_(False)
        if anti_config is not None:
            has_clock = checkpoint_schedule and ("anti_start_sample" in checkpoint_schedule or
                         v5w_formal and "v5w_warmup_updates" in checkpoint_schedule)
            if restored_ema is None or anti_progress is None or not has_clock:
                raise ValueError("Incomplete EMA or sample-clock state in the B32 checkpoint")
            if anti.state_digest(restored_ema) != manifest["details"]["ema_weights_sha256"]:
                raise ValueError("Saved EMA tensors do not match the checkpoint manifest")
            ema_model.load_state_dict(restored_ema, strict=True)
            lr_schedule = checkpoint_schedule
        elif v5w_formal:
            lr_schedule = anti.v5w_schedule(args.epochs * SAMPLES)
            anti_progress = anti.initialize_progress(score_history, PANELS)
            anti_config = {"ema_decay": anti.EMA_DECAY, "waveform_correlation_weight": WAVEFORM_CORRELATION_WEIGHT,
                           "time_slope_weight": TIME_SLOPE_WEIGHT, "warmup_updates": anti.V5W_WARMUP_UPDATES}
        else:
            group = optimizer.param_groups[0]
            anchor_lr = group["lr"] / group.get("lr_multiplier", 1.)
            lr_schedule = anti.restart_schedule(consumed_samples, .5 * anchor_lr, args.epochs * SAMPLES)
            anti_config = {"source_checkpoint": str(args.resume.resolve()),
                           "source_checkpoint_sha256": digest(args.resume / "MANIFEST.json"),
                           "source_epoch": manifest["details"]["epoch"], "source_base_lr": anchor_lr,
                           "batch": args.batch, "lr_factor": .5, "ema_decay": anti.EMA_DECAY,
                           "waveform_correlation_weight": auxiliary_weights[0], "time_slope_weight": auxiliary_weights[1]}
        if any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("The B32 raw and EMA parameters must be FP32")
        raw_parameters = tuple(p.detach() for p in model.parameters())
        ema_parameters = tuple(ema_model.parameters())
    else:
        lr_schedule = continuation_lr_schedule(checkpoint_schedule, optimizer, consumed_samples, warmup_end_sample)
    del restored_ema

    def score_registered(checkpoint, epoch, *, with_ema):
        base = args.out / f"EPOCH_{epoch:04d}_SCORE"
        stop_score = score_stop_requested if v5w_formal else None
        if not with_ema:
            current, elapsed = fixed_score(engine, model, checkpoint, base, PANELS, args.score_block, epoch,
                                           stop_score=stop_score)
            return current, elapsed, None
        variants, timings = {}, {}
        for name, score_model in (("raw", model), ("ema", ema_model)):
            folder = base.with_name(f"{base.name}_{name.upper()}")
            variants[name], timings[name] = fixed_score(engine, score_model, checkpoint, folder,
                                                        PANELS, args.score_block, epoch, weights_variant=name,
                                                        stop_score=stop_score)
        selected = min(variants, key=lambda name: anti.selection_key(variants[name], PANELS))
        target = base.with_name(f"{base.name}_{selected.upper()}")
        if base.is_symlink():
            if base.resolve() != target.resolve():
                raise ValueError("The selected raw/EMA score changed across resume")
        else:
            base.symlink_to(target.name, target_is_directory=True)
        return variants[selected], timings[selected], variants

    def score_stop_requested():
        record_cutoff_if_due()
        return stop_requested(allow_handoff=False)

    def queue_m4_if_ready(policy):
        if not v5w_formal or stop_requested(allow_handoff=False):
            return False
        selection = handoff_candidate(score_history, PANELS, cutoff, cutoff_record, policy["plateau_stop"])
        if selection is None:
            return False
        from compare_registered_epoch_scores import completed_score

        directory, proof, _, native = completed_score(args.out, selection["epoch"])
        if not native or any(proof["scores_pct"][p]["full"] != v for p, v in selection["full_pct"].items()):
            raise ValueError("The M4 decision is not bound to the selected sealed V5-W weights")
        atomic_json(args.out / "M4_HANDOFF_READY.json", {**selection, "evaluation": str((directory / "EVALUATION.json").resolve()),
                    "checkpoint_sha256": proof["checkpoint_sha256"], "weights_variant": proof["weights_variant"],
                    "weights_sha256": proof["weights_sha256"]})
        return True

    def current_policy(epoch, scores, variants):
        nonlocal anti_progress
        policy = trajectory_policy(score_history)
        if anti_enabled:
            policy["tail_release_reason"] = anti.tail_release(score_history, PANELS,
                                                             first_eligible_epoch=2 if v5w_formal else 7)
            policy["plateau_stop"] = False
            if v5w_formal:
                policy["e6_diagnostic_stop"] = False
            if variants is None:
                anti_progress = anti.initialize_progress(score_history, PANELS)
            else:
                update = anti.evaluate_progress(anti_progress, variants, scores, epoch * SAMPLES, lr_schedule, PANELS)
                policy["antioscillation"] = update
                policy["plateau_stop"] = update["plateau_stop"]
        return policy

    def archive_selected(checkpoint, epoch, scores):
        if not anti_enabled:
            return
        score_dir = args.out / f"EPOCH_{epoch:04d}_SCORE"
        score_file = score_dir / "EVALUATION.json"
        score = json.loads(score_file.read_bytes())
        if v5w_formal:
            table = args.out / "FIXED_76_EPOCHS.json"
            rows = json.loads(table.read_bytes()) if table.is_file() else []
            variants = {name: json.loads((score_dir.with_name(f"{score_dir.name}_{name.upper()}")
                                          / "EVALUATION.json").read_bytes()) for name in ("raw", "ema")}
            entry = fixed_epoch_record(epoch, variants, score["weights_variant"], PANELS)
            known = next((row for row in rows if row["epoch"] == epoch), None)
            if known is not None and known != entry:
                raise ValueError("The existing V5-W ledger differs from the resumed sealed results")
            if known is None:
                rows.append(entry)
                rows.sort(key=lambda row: row["epoch"])
                atomic_json(table, rows)
            display = args.out / "FIXED_76_EPOCHS.md"
            temp = display.with_suffix(".md.tmp")
            temp.write_text(fixed_ledger_markdown(rows, PANELS), encoding="utf-8")
            temp.replace(display)
        path = args.out / "BEST_FIXED_SCORE.json"
        if path.exists() and anti.selection_key(json.loads(path.read_bytes())["scores_pct"], PANELS) <= anti.selection_key(scores, PANELS):
            return
        if "weights_sha256" not in score:
            metadata = json.loads((checkpoint / "MANIFEST.json").read_bytes())
            score["weights_sha256"] = metadata["files"]["weights.zip"]["sha256"]
        atomic_json(path, {**score, "checkpoint": str(checkpoint.resolve()),
                           "weights_variant": score.get("weights_variant", "raw"),
                           "scoring_receipt": str(score_file.resolve())})

    expected_updates, verified_updates = None, []
    if args.verify_first_updates:
        proof = json.loads(args.verify_first_updates.read_bytes())
        if ((proof["epoch"], proof["seen"], proof["first_update"]) != (start_epoch, offset, updates + 1)
                or training_compute != "fp32_tf32" or len(proof["fp32_tf32_eager"]["losses"]) != 2):
            raise ValueError("Eager replay receipt does not bind the first two resumed updates")
        expected_updates = proof["fp32_tf32_eager"]
    if manifest:
        if args.resume_receipt:
            atomic_json(args.resume_receipt, {"checkpoint": str(args.resume.resolve()),
                        "checkpoint_sha256": digest(args.resume / "MANIFEST.json"), "epoch": start_epoch,
                        "seen": offset, "updates": updates, "cosine_schedule": lr_schedule,
                        "loaded_weights_optimizer_sampler_cpu_cuda_rng": True,
                        **({"anti_oscillation": anti_config} if anti_enabled else {})})
        if (not v5w_formal and args.health_check_first_10 and len(health_records) == 10
                and not health_receipt(health_records)["passed"]):
            atomic_json(args.out / "HEALTH_FIRST10.json", health_receipt(health_records))
            print("E1 remains stopped at the saved failed health gate", flush=True)
            return
        if manifest["details"]["epoch_complete"]:
            completed_epoch = manifest["details"]["epoch"]
            if continued_e3 is not None:
                saved_eval = json.loads((args.out / "EPOCH_0003_SCORE" / "EVALUATION.json").read_bytes())
                recovered, elapsed = saved_eval["scores_pct"], saved_eval["median_seconds"]
            else:
                try:
                    recovered, elapsed, recovered_variants = score_registered(
                        args.resume, completed_epoch, with_ema=anti_enabled and "ema_weights_sha256" in manifest["details"])
                except ScoreStopped:
                    write_stop(completed_epoch, SAMPLES, args.resume, stop_reason)
                    return
            record_cutoff_if_due()
            recovered_gate = epoch_gate(completed_epoch, PANELS, recovered, previous, elapsed, device.type, score_history)
            previous = recovered
            score_history.append({"epoch": completed_epoch, "scores_pct": recovered})
            policy = current_policy(completed_epoch, recovered, None if continued_e3 else recovered_variants)
            if first_release_epoch is None and policy["tail_release_reason"]:
                first_release_epoch = completed_epoch + 1
            recovered_gate.update(long_training_policy=policy, source_first_tail_release_epoch=first_release_epoch,
                                  plateau_stop=policy["plateau_stop"])
            if anti_enabled:
                recovered_gate.update(weight_variants_scores_pct=recovered_variants, learning_rate_schedule=lr_schedule)
            if continued_e3 is not None:
                atomic_json(args.out / "EPOCH_0003_CONTINUATION_GATE.json",
                            {**continued_e3, "optimizer_and_sampler_restored": True,
                             "resume_epoch": start_epoch, "resume_updates": updates})
            else:
                atomic_json(args.out / f"EPOCH_{completed_epoch:04d}_GATE.json", recovered_gate)
                archive_selected(args.resume, completed_epoch, recovered)
            if queue_m4_if_ready(policy):
                write_stop(completed_epoch, SAMPLES, args.resume, "physics_handoff_time")
                return
            if (policy["plateau_stop"] or policy["e6_diagnostic_stop"] or
                    (not v5w_formal and completed_epoch == 3 and continued_e3 is None
                     and not recovered_gate["approved_for_extended_training"])):
                return

    if v5w_formal and not manifest:
        zero = args.out / "ZERO_STEP"
        zero_meta = {"architecture": "macro_step_scno", "training_protocol": TRAINING_PROTOCOL,
                     "model_config": architecture, "partition_sha256": engine.part.sha, "epoch": 0,
                     "epoch_complete": False, "training_samples": 0, "updates": 0,
                     "frames_per_sample": FRAME_BUDGET, "training_compute": training_compute,
                     "v5w_formal": True, "source_checkpoint_sha256": formal_origin["source_checkpoint_sha256"]}
        save_checkpoint(zero, model, optimizer, sampler, zero_meta, device, ema_model=ema_model)
        try:
            initial, elapsed = fixed_score(engine, model, zero, args.out / "ZERO_STEP_SCORE", PANELS,
                                           args.score_block, 0, weights_variant="raw", stop_score=score_stop_requested)
        except ScoreStopped:
            write_stop(0, 0, zero, stop_reason)
            return
        zero_score = {"checkpoint_sha256": digest(zero / "MANIFEST.json"), "scores_pct": initial,
                      "median_seconds": elapsed, "fixed_shots": 76, "optimizer_updates": 0}
        atomic_json(args.out / "ZERO_STEP_RESULT.json", zero_score)
        formal_origin["zero_step_checkpoint_sha256"] = zero_score["checkpoint_sha256"]
        previous = initial
        score_history = [{"epoch": 0, "scores_pct": initial}]
        anti_progress = anti.initialize_progress(score_history, PANELS)
        print(json.dumps({"v5w_zero_step": zero_score}), flush=True)

    identity = {"architecture": "macro_step_scno", "training_protocol": TRAINING_PROTOCOL,
                "partition_sha256": engine.part.sha,
                "model_config": architecture, "seed": args.seed, "frames_per_sample": FRAME_BUDGET,
                "registered_samples": SAMPLES, "learning_rate": INITIAL_LR,
                "warm_start_sha256": (manifest["details"].get("warm_start_sha256") if manifest
                                      else digest(args.warm_start) if args.warm_start else None),
                "weight_decay": WEIGHT_DECAY, "gradient_clip": 1., "lr_multipliers": V4_LR_MULTIPLIERS,
                "teacher_forcing": False, "full_prediction_shape": [FRAMES, SIDE, SIDE],
                "decode_block": args.decode_block, "score_block": args.score_block,
                "learning_rate_schedule": lr_schedule, "planned_epochs": args.epochs,
                "checkpoint_every": args.checkpoint_every, "physics_handoff_at_unix": args.physics_handoff_at_unix,
                "raw_recipe_weights": RECIPE_WEIGHTS, "source_curriculum": source_curriculum,
                "tail_to_full_gradient_cap": TAIL_TO_FULL_GRADIENT_LIMIT,
                "tail_gradient_scope": "all_trainable_parameters",
                "tail_gradient_refresh_updates": TAIL_REFRESH_UPDATES,
                "uncertified_tail_scale": 0.,
                "long_training_policy": "v4_e6_and_e3_continuation",
                "training_compute": training_compute, "formal_inference_compute": "fp32_no_tf32"}
    if anti_enabled:
        identity.update(anti_oscillation=anti_config, learning_rate=lr_schedule["peak"],
                        long_training_policy="cumulative_fixed_panel_stagnation",
                        tail_release_sse_pct=1., tail_release_consecutive_epochs=2)
    if v5w_formal:
        identity.update(v5w_formal=True, v5w_origin=formal_origin,
                        v5w_spatial_projection_weight=args.spatial_projection_weight,
                        capacity_max_reserved_gib=anti.V5W_MAX_RESERVED_GIB,
                        post_multipath_weight=.35, post_multipath_energy_floor=.003,
                        early_macro_energy_floor=.005)
    atomic_json(args.out / "REGISTERED_PLAN.json", identity)
    logging = args.update_log or args.out / "UPDATES.jsonl"
    verify_speed = args.speed_verification is not None
    data_context = (MacroStepTrainIO(engine, registered, workers=args.io_workers, pin_memory=True)
                    if device.type == "cuda" else nullcontext())
    with data_context as data_io, logging.open("a", encoding="utf-8") as log:
        if data_io is not None:
            atomic_json(args.out / "TRAINING_DATA_CACHE.json", data_io.receipt)
        for epoch in range(start_epoch, args.epochs + 1):
            record_cutoff_if_due()
            if stop_requested():
                write_stop(epoch, offset, last_checkpoint, stop_reason)
                return
            tail_override = tail_weight_for_epoch(epoch, first_release_epoch,
                                                  initial_tail_free_epochs=0 if v5w_formal else 3)
            actual_detach = 16 if v5w_formal else detach_interval(epoch)
            projection_weight = anti.v5w_projection_weight(epoch, args.spatial_projection_weight) if v5w_formal else 0.
            order = training_order(groups, args.seed, epoch)
            plan = args.out / f"EPOCH_{epoch:04d}_TRAIN_PLAN.json"
            atomic_json(plan, order)
            plan_sha = digest(plan)
            if offset and manifest["details"]["training_plan_sha256"] != plan_sha:
                raise ValueError("The resumed cursor belongs to a different ordered TRAIN pass")
            model.train()
            batch = args.batch
            checkpointing = False
            if device.type == "cuda":
                profile_matches = (profile is not None and profile.get("profile_version") == SPEED_PROFILE_VERSION
                                   and profile["detach_interval"] == actual_detach
                                   and profile.get("tail_gradient_cap_active") == bool(tail_override)
                                   and profile.get("training_compute") == training_compute
                                   and profile.get("decode_block") == args.decode_block
                                   and (not v5w_formal or (profile.get("activation_checkpointing") is True
                                        and profile.get("max_reserved_gib") == anti.V5W_MAX_RESERVED_GIB
                                        and profile.get("peak_reserved_gib", float("inf")) <= anti.V5W_MAX_RESERVED_GIB
                                        and profile.get("spatial_projection_weight") == projection_weight))
                                   and (v5w_formal or not anti_enabled or (profile.get("batch") == args.batch
                                        and profile.get("activation_checkpointing") is True)))
                if verify_speed or not profile_matches:
                    hint = profile["batch"] if profile and profile.get("profile_version") == SPEED_PROFILE_VERSION else args.batch
                    known = ({"batch": args.batch, "activation_checkpointing": True} if anti_enabled and not v5w_formal
                             else profile if profile_matches else None)
                    profile, speed_check, compiled = probe_capacity(engine, model, sampler, optimizer, order, initial=hint,
                                             cap=args.batch_cap, epoch=epoch, budget=args.probe_seconds,
                                             block=args.decode_block, io_workers=args.io_workers, updates=updates,
                                             warmup_end_sample=warmup_end_sample,
                                             source_curriculum=source_curriculum, tail_override=tail_override,
                                             data_io=data_io, bf16=bf16, tf32=tf32, offset=offset,
                                             verify_precision=verify_speed, lr_schedule=lr_schedule,
                                             known_profile=known, auxiliary_weights=auxiliary_weights,
                                             min_stable_batch=args.batch if anti_enabled and not v5w_formal else 1,
                                             v5w_formal=v5w_formal, spatial_projection_weight=projection_weight,
                                             stop_probe=stop_requested if v5w_formal else None)
                    if verify_speed and speed_check is not None:
                        if manifest is not None:
                            # Trials are disposable. Restore the signed disk checkpoint before production.
                            restore_checkpoint(args.resume, model, optimizer, sampler, device, manifest)
                            speed_check["production_checkpoint_reloaded_after_trials"] = True
                        speed_check.update(epoch=epoch, seen=offset, first_update=updates + 1)
                        atomic_json(args.speed_verification, speed_check)
                        verify_speed = False
                        if speed_check["selected_training_compute"] != training_compute:
                            tf32 = False
                            training_compute = speed_check["selected_training_compute"]
                            identity["training_compute"] = training_compute
                            atomic_json(args.out / "REGISTERED_PLAN.json", identity)
                        object.__setattr__(model, "_compiled_training_operator", compiled)
                        object.__setattr__(model, "_compiled_training_batch", profile["batch"])
                    atomic_json(args.out / f"EPOCH_{epoch:04d}_CAPACITY.json", profile)
                    if v5w_formal and stop_requested():
                        write_stop(epoch, offset, last_checkpoint, stop_reason)
                        return
                batch = profile.get("batch", 0)
                if batch <= 0:
                    raise RuntimeError("No A800 configuration completed two real 64-frame AdamW updates")
                if anti_enabled and not v5w_formal and batch != args.batch:
                    raise RuntimeError("The probed batch does not match the B32 continuation")
                checkpointing = profile["activation_checkpointing"]
                if epoch == 1 and not offset:
                    model.eval()
                    forecast(engine, model, order[0], args.score_block)
                    samples = [forecast(engine, model, key, args.score_block)[2] for key in order[1:4]]
                    atomic_json(args.out / "INITIAL_INFERENCE.json", {"device": torch.cuda.get_device_name(device),
                                "frames": FRAMES, "prediction_and_receivers_returned": True,
                                "inference_compute": "fp32", "inference_tf32": False,
                                "case_seconds": samples, "median_seconds": median(samples)})
                    model.train()
            saved_offset = offset

            def save_position(complete):
                nonlocal last_checkpoint
                name = f"EPOCH_{epoch:04d}" if complete else f"EPOCH_{epoch:04d}_SAMPLES_{offset:04d}"
                path = args.out / name
                receipt = {**identity, "epoch": epoch, "epoch_complete": complete, "updates": updates,
                           "training_samples": offset, "training_plan_sha256": plan_sha,
                           "training_profile": profile, "stable_batch": batch, "warmup_end_sample": warmup_end_sample,
                           "health_first_ten_records": health_records, "previous_scores_pct": previous,
                           "activation_checkpointing": checkpointing,
                           "detach_interval": actual_detach,
                           "source_first_tail_release_epoch": first_release_epoch,
                           "tail_gradient_certificate": tail_certificate,
                           "epoch_score_history": score_history}
                if anti_enabled:
                    receipt["anti_progress"] = anti_progress
                optimizer.zero_grad(set_to_none=True)
                if not path.is_dir():
                    save_checkpoint(path, model, optimizer, sampler, receipt, device, ema_model=ema_model)
                atomic_json(args.out / "LATEST_TRAINING.json", {**receipt, "checkpoint": str(path.resolve()),
                            "checkpoint_sha256": digest(path / "MANIFEST.json")})
                last_checkpoint = path
                return path

            if data_io is not None and offset < SAMPLES and not stop_requested():
                data_io.prefetch(sampler, order[offset:offset + batch], block=args.decode_block)
            while offset < SAMPLES and not stop_requested():
                record_cutoff_if_due()
                keys = order[offset:offset + batch]
                cursor = (epoch - 1) * SAMPLES + offset + len(keys)
                update_lr = set_update_lr(optimizer, updates, cursor, warmup_end_sample, lr_schedule)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                begin = perf_counter()
                rng_before_update = deepcopy(sampler.rng.bit_generator.state)
                prepared = data_io.consume(sampler, keys) if data_io is not None else None
                after = offset + len(keys)
                if data_io is not None and after < SAMPLES:
                    next_keys = order[after:after + batch]
                    if set(keys) & set(next_keys):
                        raise RuntimeError("Adaptive prefetch requires disjoint consecutive registered batches")
                    data_io.prefetch(sampler, next_keys, block=args.decode_block)
                try:
                    metrics = train_step(engine, model, sampler, keys, optimizer, detach_interval=actual_detach,
                                         io_workers=args.io_workers, decode_block=args.decode_block,
                                         activation_checkpointing=checkpointing, epoch=epoch,
                                         source_curriculum=source_curriculum, tail_override=tail_override,
                                         prepared=prepared, bf16=bf16, tf32=tf32, tail_cache=tail_certificate,
                                         update_index=updates + 1, auxiliary_weights=auxiliary_weights,
                                         v5w_formal=v5w_formal, spatial_projection_weight=projection_weight)
                except (FloatingPointError, RuntimeError) as error:
                    if (args.health_check_first_10 and epoch == 1 and updates < 10
                            and (isinstance(error, FloatingPointError) or "non-finite" in str(error))):
                        sampler.rng.bit_generator.state = rng_before_update
                        atomic_json(args.out / "HEALTH_FIRST10.json", health_receipt(health_records, failure=str(error)))
                        save_position(False)
                        print("E1 stopped before applying a nonfinite formal update", flush=True)
                        return
                    raise
                if ema_model is not None:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_parameters, raw_parameters, 1. - anti.EMA_DECAY)
                engine.sync()
                elapsed = perf_counter() - begin
                del prepared
                if expected_updates is not None and len(verified_updates) < 2:
                    idx = len(verified_updates)
                    expected = expected_updates["losses"][idx]
                    difference = abs(metrics["loss"] - expected) / max(abs(expected), 1.e-12)
                    verified_updates.append({"update": updates + 1, "actual_loss": metrics["loss"],
                                             "expected_eager_loss": expected, "relative_difference": difference})
                    passed = difference <= 5.e-5 and len(keys) == expected_updates["batch"]
                    atomic_json(args.recovery_verification, {"passed": passed and len(verified_updates) == 2,
                                "checkpoint_sha256": digest(args.resume / "MANIFEST.json"), "updates": verified_updates})
                    if not passed:
                        raise RuntimeError(f"Resumed update {updates + 1} did not reproduce its original eager loss")
                updates += 1
                offset += len(keys)
                if updates == (anti.V5W_WARMUP_UPDATES if v5w_formal else WARMUP_UPDATES):
                    warmup_end_sample = cursor
                    if v5w_formal:
                        lr_schedule["anti_start_sample"] = cursor
                if epoch == 1 and updates <= 10:
                    health_records.append({"update": updates, "sample_cursor": cursor, "learning_rate": update_lr,
                                           "full": metrics["loss_components"]["full"],
                                           "gradient_norm_before_clip": metrics["gradient_norm_before_clip"]})
                    if not v5w_formal and args.health_check_first_10 and updates == 10:
                        health = health_receipt(health_records)
                        atomic_json(args.out / "HEALTH_FIRST10.json", health)
                        if not health["passed"]:
                            stop_reason = "failed_first10_health_gate"
                            print("E1 stopped after the first ten formal updates failed the health gate", flush=True)
                update = {"epoch": epoch, "updates": updates, "seen": offset, "batch": len(keys), "seconds": elapsed,
                          "samples_per_second": len(keys) / elapsed, "detach_interval": actual_detach,
                          "activation_checkpointing": checkpointing, **metrics}
                if v5w_formal:
                    update["spatial_projection_weight"] = projection_weight
                update["learning_rate"] = update_lr
                if device.type == "cuda":
                    update["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
                log.write(json.dumps(update, allow_nan=False) + "\n")
                log.flush()
                complete = offset == SAMPLES
                interval = args.checkpoint_every
                checkpoint_due = complete or stop_requested() or (interval and offset // interval > saved_offset // interval)
                if checkpoint_due:
                    checkpoint = save_position(complete)
                    saved_offset = offset
            if stop_requested():
                path = save_position(offset == SAMPLES) if offset else last_checkpoint
                write_stop(epoch, offset, path, stop_reason)
                return
            try:
                current, elapsed, variants = score_registered(checkpoint, epoch, with_ema=anti_enabled)
            except ScoreStopped:
                write_stop(epoch, SAMPLES, checkpoint, stop_reason)
                return
            record_cutoff_if_due()
            gate = epoch_gate(epoch, PANELS, current, previous, elapsed, device.type, score_history)
            score_history.append({"epoch": epoch, "scores_pct": current})
            policy = current_policy(epoch, current, variants)
            if first_release_epoch is None and policy["tail_release_reason"]:
                first_release_epoch = epoch + 1
            gate.update(long_training_policy=policy, source_first_tail_release_epoch=first_release_epoch,
                        plateau_stop=policy["plateau_stop"])
            if anti_enabled:
                gate.update(weight_variants_scores_pct=variants, learning_rate_schedule=lr_schedule)
            atomic_json(args.out / f"EPOCH_{epoch:04d}_GATE.json", gate)
            archive_selected(checkpoint, epoch, current)
            print(json.dumps({"epoch": epoch, "full_pct": {medium: current[medium]["full"] for medium in PANELS},
                              "median_inference_seconds": elapsed, "gate": gate["e3_acceptance"],
                              "plateau_stop": gate["plateau_stop"]}), flush=True)
            if queue_m4_if_ready(policy):
                write_stop(epoch, SAMPLES, checkpoint, "physics_handoff_time")
                return
            if stop_requested() or policy["e6_diagnostic_stop"] or policy["plateau_stop"]:
                plateau_reason = "anti_third_stall" if anti_enabled else "post_e6_plateau"
                reason = stop_reason or ("e6_formal_score_diagnostic" if policy["e6_diagnostic_stop"] else plateau_reason)
                write_stop(epoch, SAMPLES, checkpoint, reason)
                return
            if not v5w_formal and epoch == 3 and not gate["approved_for_extended_training"]:
                return
            previous, offset = current, 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continue-existing-e3", action="store_true", help="Verify the completed original E3 and its revised continuation gate")
    parser.add_argument("--warm-start", type=Path, help="V4 weights verified by the A800 gate")
    parser.add_argument("--warm-from-checkpoint", type=Path, help="Complete registered raw checkpoint for a new V5-W run")
    parser.add_argument("--v5w-formal", action="store_true", help="Registered width-96 previous-step readout protocol")
    parser.add_argument("--spatial-projection-weight", type=float, default=.10,
                        help="V5-W auxiliary projection weight during epochs 1–5; zero thereafter")
    parser.add_argument("--model-config", type=Path, help="Constructor JSON for a fresh MacroStepSCNO run")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=3, help="Final total epoch number, including on resume")
    parser.add_argument("--batch", type=int, default=64, help="Initial capacity probe batch, or CPU batch")
    parser.add_argument("--batch-cap", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument("--probe-seconds", type=float, default=60.)
    parser.add_argument("--decode-block", type=int, default=64)
    parser.add_argument("--score-block", type=int, default=64)
    parser.add_argument("--precision", choices=("bf16", "fp32", "fp32_tf32"), default="fp32",
                        help="CUDA training math. Inference always uses strict FP32.")
    parser.add_argument("--speed-verification", type=Path, help="Receipt for three paired, non-consuming two-update trials")
    parser.add_argument("--resume-receipt", type=Path)
    parser.add_argument("--update-log", type=Path)
    parser.add_argument("--verify-first-updates", type=Path)
    parser.add_argument("--recovery-verification", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=1024)
    parser.add_argument("--anti-oscillation", action="store_true",
                        help="Resume a scored V4 epoch at B32 with lower LR, FP32 EMA and a cumulative stall gate")
    parser.add_argument("--stop-at-unix", type=int, help="Stop at a safe update boundary before allocation expiry")
    parser.add_argument("--physics-handoff-at-unix", type=int,
                        help="Earliest timed handoff if both fixed scores from a sealed checkpoint are at most 18%")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--health-check-first-10", action="store_true", default=True,
                        help="Stop at E1 update ten unless either the latest or median pair meets both bounds")
    args = parser.parse_args()
    if (min(args.epochs, args.batch, args.batch_cap, args.threads, args.io_workers, args.probe_seconds,
            args.decode_block, args.score_block) <= 0 or args.checkpoint_every < 0 or args.batch_cap > SAMPLES // 2
            or (args.resume and (args.model_config or args.warm_start)) or (args.continue_existing_e3 and not args.resume)
            or (args.speed_verification and (args.precision != "fp32_tf32" or args.device != "cuda"))
            or (args.verify_first_updates and (not args.resume or not args.recovery_verification or args.speed_verification))):
        parser.error("Specify positive capacity and runtimes, at most half TRAIN per probe batch, and one model origin")
    if args.anti_oscillation and (not args.resume or args.device != "cuda" or args.precision != "fp32_tf32"
                                  or args.batch != 32 or args.batch_cap != 32 or args.checkpoint_every != 0
                                  or args.speed_verification or args.verify_first_updates or args.continue_existing_e3):
        parser.error("The B32 continuation needs a registered CUDA resume, FP32+TF32 eager, and epoch-only saves")
    if args.warm_from_checkpoint and not args.v5w_formal:
        parser.error("--warm-from-checkpoint is available for V5-W")
    if args.v5w_formal and (bool(args.resume) == bool(args.warm_from_checkpoint) or args.warm_start
                           or args.model_config or args.device != "cuda" or args.precision != "fp32_tf32"
                           or args.checkpoint_every != 0 or args.stop_at_unix is None or args.anti_oscillation
                           or args.speed_verification or args.verify_first_updates or args.continue_existing_e3
                           or not isfinite(args.spatial_projection_weight) or args.spatial_projection_weight < 0.):
        parser.error("V5-W needs one raw warm origin or formal resume, a deadline, FP32+TF32 eager and epoch-only saves")
    run(args)
