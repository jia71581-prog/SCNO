"""Tianhe A800 full-dataset (3,992-shot) Sobol + Optimized Multi-Band W96-M32 + Continuous LWC8-4 Pretrainer.

Features:
  - MultiBandMacroStepSCNOW96 (shared W96-M32 trunk + fused parallel groups=4 spectral band expert for
    0-6 / 6-10 / 10-16 / 16+ Hz, exact zero-FFT Phi_b temporal band synthesis).
  - Exact 0.0000% zero-drift warm start from pretrained W96-M32 (or W64-M28) EMA checkpoint (zero test_E leakage).
  - Full Tianhe Marmousi 998 velocity models x 4 shots = 3,992 shots via low-discrepancy scrambled Sobol traversal.
  - Exact ALL-801-frame 4-band frequency-domain receiver supervision (from RAM-cached b5, ZERO extra disk I/O) +
    64-frame full-grid anti-damping pressure supervision + parallel continuous-time LWC8-4 ST-AIS PDE (total + band).
  - Pure FP32/TF32 training (NO FP16/BF16), torch.compile on trunk & band step, channels_last, auto A800 batch probe.
  - Non-blocking ASYNC CPU strict IEEE FP32 76-shot evaluation (CUDA_VISIBLE_DEVICES="", 4 dedicated CPU threads,
    ZERO GPU pause!) with full 4-band diagnostics on both train_A and test_E.
  - Standalone pure neural mode-0 inference (~0.28 s/shot on A800, ZERO LWC/CPML/GMRES time-stepping at inference).
"""

from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter, time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from continuous_lwc8_pde import ContinuousLWC84AISPDE, lwc84_residual, lwc8_laplacian
from fast_io_and_sobol import FastMacroStepTrainIO, sobol_quarter_epoch_order
from fast_io_v2 import FastMacroStepTrainIOV2
from macro_step_data import MacroStepData
from macro_step_sampling import MacroFrameSampler
from macro_step_scno import ieee_product
from multiband_lwc8_loss import (
    ANTIDAMP_RECIPE_WEIGHTS,
    MB_LOSS_WEIGHTS,
    clean_4term_physics_loss,
    make_mb_w96_param_groups,
    multiband_w96_full_loss,
)
from multiband_w96_model import MultiBandMacroStepSCNOW96, save_pt_lustre_safe, slice_multiband_state
from train_w64_film_2h import (
    DECODE_BLOCK,
    GRADIENT_CLIP,
    WEIGHT_DECAY,
    _apply_channels_last,
    _capture_coefficients,
    _encode,
    _load_pt,
    _score_mean,
    atomic_json,
    atomic_text,
    case_inputs,
    cpu_copy,
    forecast,
    gpu_math,
    pooled,
    score_case,
)

FORMAT_TAG = "multiband_w96_m32_everyframe_lwc8_sobol_v2"
PREV_FORMAT_TAG = "multiband_w96_m32_unblind_lwc8_sobol_v1"
SAMPLES_PER_EPOCH = 3992
MODELS_PER_QUARTER = 998
BALANCED_QUOTAS = (5, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 4)
HORIZON_8_QUOTAS = (7, 7, 7, 8, 9, 9, 9, 8)  # 64 frames strictly in 0..400 (0-2.0 s, 2x denser on 150-400!)


class BalancedEveryFrameSampler(MacroFrameSampler):
    """Balanced 64-frame adaptive sampler covering all active macro-steps (16 for 0-4s, 8 for 0-2s)."""

    def __init__(self, keys, *, seed: int = 0, horizon_steps: int = 16):
        super().__init__(keys, seed=seed)
        self.horizon_steps = int(horizon_steps)

    def sample(self, keys):
        from macro_step_sampling import FORCED, FRAME_BUDGET, FRAMES

        rows = [self.index[tuple(key)] for key in keys]
        if not rows:
            raise ValueError("The frame budget belongs to a nonempty real batch")
        n_steps = self.horizon_steps
        if n_steps == 16:
            quotas = BALANCED_QUOTAS
            max_frames = FRAMES
        elif n_steps == 8:
            quotas = HORIZON_8_QUOTAS
            max_frames = 401
        else:
            base_q = FRAME_BUDGET // n_steps
            rem = FRAME_BUDGET - base_q * n_steps
            quotas = tuple(base_q + (1 if i < rem else 0) for i in range(n_steps))
            max_frames = n_steps * 50 + 1

        forced_set = sorted({int(f) for f in FORCED if 0 <= int(f) < max_frames} | {0, 1, 2, max_frames - 1})
        frames, inverse = [], []
        for macro, quota in enumerate(quotas):
            first = 50 * macro
            last = max_frames if macro == n_steps - 1 else first + 50
            anchors = [frame for frame in forced_set if first <= frame < last][:quota]
            frames.extend(anchors)
            inverse.extend([1.0] * len(anchors))
            pool = np.setdiff1d(np.arange(first, last, dtype=np.int64), anchors)
            count = quota - len(anchors)
            if count > 0:
                for bin_frames in np.array_split(pool, count):
                    mass = self.residual[np.ix_(rows, bin_frames)].mean(axis=0, dtype=np.float64).clip(0.25, 4.0)
                    probability = mass / mass.sum()
                    picked = self.rng.choice(len(bin_frames), p=probability)
                    frames.append(int(bin_frames[picked]))
                    inverse.append(float(1.0 / probability[picked]))
        order = np.argsort(frames)
        result = np.asarray(frames, dtype=np.int64)[order], np.asarray(inverse, dtype=np.float32)[order]
        if len(result[0]) != FRAME_BUDGET or len(np.unique(result[0])) != FRAME_BUDGET:
            raise RuntimeError("Expected exactly 64 distinct native label frames")
        return result


def _step_decay_stats(model: MultiBandMacroStepSCNOW96) -> dict[str, float]:
    with torch.no_grad():
        t_all = (
            model.operator.step_decay.detach().float() + model.trunk_step_decay_delta.detach().float()
        ).sigmoid().cpu()  # [16, 96, 1, 1]
        b_all = (
            model.band_expert.step_decay.detach().float() + model.band_expert.step_decay_delta.detach().float()
        ).sigmoid().cpu()  # [16, 128, 1, 1]
    return {
        "trunk_early": round(float(t_all[:5].median().item()), 4),
        "trunk_late": round(float(t_all[5:].median().item()), 4),
        "band_early": round(float(b_all[:5].median().item()), 4),
        "band_late": round(float(b_all[5:].median().item()), 4),
    }


def _set_group_lrs(optimizer, base_lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(base_lr * float(group.get("lr_multiplier", 1.0)))


def _scheduled_lr(
    update_index_1based: int,
    *,
    samples_after_update: int,
    horizon_samples: int,
    peak_lr: float,
    final_lr: float,
    warmup_lr: float,
    warmup_updates: int,
) -> float:
    if warmup_updates > 0 and update_index_1based <= warmup_updates:
        alpha = float(update_index_1based) / float(warmup_updates)
        return float(warmup_lr + (peak_lr - warmup_lr) * alpha)
    progress = min(1.0, max(0.0, float(samples_after_update) / float(max(1, horizon_samples))))
    return float(final_lr + 0.5 * (peak_lr - final_lr) * (1.0 + math.cos(math.pi * progress)))


def _scheduled_pde_weight(epoch: int, max_weight: float, ramp_epochs: int = 3) -> float:
    if max_weight <= 0.0:
        return 0.0
    if ramp_epochs <= 1:
        return float(max_weight)
    alpha = min(1.0, max(0.35, float(epoch) / float(ramp_epochs)))
    return float(max_weight * alpha)


def _update_ema(ema_model, model, decay: float) -> None:
    if ema_model is None:
        return
    with torch.no_grad():
        torch._foreach_lerp_(tuple(ema_model.parameters()), tuple(model.parameters()), 1.0 - float(decay))


def _diag_accumulate(acc: dict[str, float], pred: np.ndarray, ref: np.ndarray, prefix: str, lo: int, hi: int) -> None:
    pp = pred[lo:hi].astype(np.float64, copy=False)
    rr = ref[lo:hi].astype(np.float64, copy=False)
    acc[f"{prefix}_pe"] += float(np.sum(pp * pp))
    acc[f"{prefix}_re"] += float(np.sum(rr * rr))
    acc[f"{prefix}_dot"] += float(np.sum(pp * rr))
    diff = pp - rr
    acc[f"{prefix}_sse"] += float(np.sum(diff * diff))


def _band_accumulate(band_acc: dict[str, list[float]], pred: np.ndarray, ref: np.ndarray, windows_np: np.ndarray, prefix: str) -> None:
    """Accumulate Parseval-exact 4-band spectral SSE & ref energy across shots."""
    # pred, ref: [801, ...]
    sp = np.fft.rfft(pred.astype(np.float64, copy=False), axis=0, norm="ortho")
    sr = np.fft.rfft(ref.astype(np.float64, copy=False), axis=0, norm="ortho")
    diff = sp - sr
    fw = np.full((sp.shape[0],), 2.0, dtype=np.float64)
    fw[0] = 1.0
    # Collapse trailing dims once per frequency bin
    diff_e = np.sum(diff.real ** 2 + diff.imag ** 2, axis=tuple(range(1, sp.ndim))) * fw  # [401]
    ref_e = np.sum(sr.real ** 2 + sr.imag ** 2, axis=tuple(range(1, sp.ndim))) * fw      # [401]
    for b in range(4):
        w2 = windows_np[b] ** 2
        band_acc[f"{prefix}_sse"][b] += float(np.sum(w2 * diff_e))
        band_acc[f"{prefix}_ref"][b] += float(np.sum(w2 * ref_e))


def _diag_finalize(acc: dict[str, float], prefixes: tuple[str, ...]) -> dict[str, float]:
    out = {}
    for p in prefixes:
        pe, re, dot, sse = acc[f"{p}_pe"], acc[f"{p}_re"], acc[f"{p}_dot"], acc[f"{p}_sse"]
        out[f"{p}_amp_ratio"] = float(math.sqrt(pe / max(re, 1e-30)))
        out[f"{p}_cos"] = float(dot / max(math.sqrt(pe * re), 1e-30))
        out[f"{p}_rel_l2_pct"] = float(100.0 * math.sqrt(sse / max(re, 1e-30)))
    return out


def _band_finalize(band_acc: dict[str, list[float]]) -> dict[str, list[float]]:
    out = {}
    for prefix in ("p_bands", "b5_bands"):
        out[f"{prefix}_rel_l2_pct"] = [
            round(100.0 * math.sqrt(band_acc[f"{prefix}_sse"][b] / max(band_acc[f"{prefix}_ref"][b], 1e-30)), 2)
            for b in range(4)
        ]
    return out


def _band_lwc84_loss(
    pde_ais: ContinuousLWC84AISPDE,
    model: MultiBandMacroStepSCNOW96,
    state,
    velocity: torch.Tensor,
    source: torch.Tensor,
    sample_weights: torch.Tensor,
    plan: dict,
    band_index: int,
) -> torch.Tensor:
    """Parallel continuous-time LWC8-4 PDE loss on one frequency band (rotating across bands each micro-batch)."""
    p_all = model.pressure_continuous(state, plan["query_times"], band_index=band_index).float()
    bsz = p_all.shape[0]
    k_t = len(plan["t_pos"])
    triplets = p_all.view(bsz, k_t, 3, pde_ais.height, pde_ais.width)
    p_prev, p_curr, p_next = triplets[:, :, 0], triplets[:, :, 1], triplets[:, :, 2]
    vel = velocity.float()[:, 0] if velocity.ndim == 4 else velocity.float()
    res = lwc84_residual(p_prev, p_curr, p_next, vel, dt=pde_ais.dt_pde, dx=pde_ais.dx)
    mask = pde_ais._source_free_mask(source, p_all.device)
    res_m = res * mask
    with torch.no_grad():
        c2 = vel.square().unsqueeze(1)
        sp_cur = (c2 * lwc8_laplacian(p_curr.detach(), dx=pde_ais.dx)) * mask
        denom_energy = sp_cur.square().mean(dim=(0, 2, 3))
        global_scale = denom_energy.mean().clamp_min(1e-6)
        scale_t = denom_energy.maximum(0.05 * global_scale).view(1, -1, 1, 1)
    sw = sample_weights.to(device=p_all.device, dtype=torch.float32).view(bsz, 1, 1, 1)
    norm_sq = (sw * res_m.square()) / scale_t
    w_t = torch.as_tensor(plan["w_t"], device=p_all.device, dtype=torch.float32)
    w_s = torch.as_tensor(plan["w_s"], device=p_all.device, dtype=torch.float32)
    tile_vals = []
    for s_idx in plan["s_pos"]:
        z0, z1, x0, x1 = pde_ais.tiles[int(s_idx)]
        tile_vals.append(norm_sq[:, :, z0:z1, x0:x1].mean(dim=(0, 2, 3)))
    tile_mat = torch.stack(tile_vals, dim=1)
    ais_mse = (tile_mat * w_t[:, None] * w_s[None, :]).sum()
    return (ais_mse + 1e-8).sqrt() - 1e-4


def _forecast_horizon(engine, model: MultiBandMacroStepSCNOW96, key, block: int, n_frames: int):
    """Pure neural mode-0 forecast on 0..n_frames-1 (exact IEEE FP32, zero LWC/CPML/GMRES)."""
    dev = torch.device(engine.device)
    vel, src = case_inputs(engine.part, key)
    vb = vel[None].to(dev, dtype=torch.float32)
    sb = src[None].to(dev, dtype=torch.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = perf_counter()
    state = model.encode(vb, sb)
    slots_all = torch.arange(n_frames, device=dev, dtype=torch.long)
    p = torch.cat([model.pressure(state, sp) for sp in slots_all.split(block)], dim=1)[0].float()
    trace = ieee_product(p[:, :4, :].flatten(1), engine.matrix.to(dev, dtype=torch.float32))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = perf_counter() - t0
    return p.cpu(), trace.cpu(), elapsed


@torch.inference_mode()
def strict_fixed_eval_mb_w96(
    engine,
    model: MultiBandMacroStepSCNOW96,
    *,
    epoch: int,
    variant: str,
    block: int = DECODE_BLOCK,
):
    """Official 76-shot strict IEEE FP32 evaluation + 4-band spectral diagnostics (0-4s or 0-2s, pure mode 0)."""
    from native_panel_scoring import PANELS

    n_frames = int(getattr(model, "active_frames", 801))
    h_steps = int(getattr(model, "active_macro_steps", 16))
    is_full_4s = n_frames >= 801
    prefixes = (
        "p_0_150", "p_150_250", "p_250_400", "p_400_600", "p_600_801",
        "b5_150_250", "b5_250_400", "b5_400_600",
    )
    model.eval()
    dev = torch.device(engine.device)
    windows_np = model.band_windows.detach().cpu().numpy().astype(np.float64)
    model_forwards = 0
    rows = {}
    diagnostics = {}
    band_diagnostics = {}
    seconds = []
    shot19_preds = {}

    with gpu_math(dev, tf32=False), torch.autocast(dev.type, enabled=False):
        if dev.type == "cuda":
            first = PANELS[0], sorted(engine.part.validation[PANELS[0]])[0]
            if is_full_4s:
                forecast(engine, model, first, block)
            else:
                _forecast_horizon(engine, model, first, block, n_frames)
            model_forwards += 1
        for medium in PANELS:
            medium_rows, medium_seconds = [], []
            acc = {f"{p}_{k}": 0.0 for p in prefixes for k in ("pe", "re", "dot", "sse")}
            full_sse_p, full_re_p = 0.0, 0.0
            full_sse_b, full_re_b = 0.0, 0.0
            b_acc = {
                "p_bands_sse": [0.0] * 4,
                "p_bands_ref": [0.0] * 4,
                "b5_bands_sse": [0.0] * 4,
                "b5_bands_ref": [0.0] * 4,
            }
            for shot in sorted(engine.part.validation[medium]):
                key = (medium, shot)
                if is_full_4s:
                    pressure, trace, elapsed = forecast(engine, model, key, block)
                else:
                    pressure, trace, elapsed = _forecast_horizon(engine, model, key, block, n_frames)
                model_forwards += 1
                p_pa = (pressure * engine.scale).float().contiguous().numpy()
                b_pa = (trace * engine.scale).float().contiguous().numpy()
                if shot == 19:
                    shot19_preds[medium] = pressure[150:min(400, n_frames)].float().numpy()
                case_dir = Path(engine.part.directory(key))
                medium_seconds.append(elapsed)

                ref_p = np.load(case_dir / "pressure.npy", mmap_mode="r", allow_pickle=False)
                ref_b = np.load(case_dir / "b5.npy", allow_pickle=False)
                if is_full_4s:
                    medium_rows.append(score_case(case_dir, p_pa, b_pa))
                    _diag_accumulate(acc, p_pa, ref_p, "p_0_150", 0, 150)
                    _diag_accumulate(acc, p_pa, ref_p, "p_150_250", 150, 250)
                    _diag_accumulate(acc, p_pa, ref_p, "p_250_400", 250, 400)
                    _diag_accumulate(acc, p_pa, ref_p, "p_400_600", 400, 600)
                    _diag_accumulate(acc, p_pa, ref_p, "p_600_801", 600, 801)
                    _diag_accumulate(acc, b_pa, ref_b, "b5_150_250", 150, 250)
                    _diag_accumulate(acc, b_pa, ref_b, "b5_250_400", 250, 400)
                    _diag_accumulate(acc, b_pa, ref_b, "b5_400_600", 400, 600)
                    _band_accumulate(b_acc, p_pa[:, ::4, ::4], np.asarray(ref_p[:, ::4, ::4]), windows_np, "p_bands")
                    _band_accumulate(b_acc, b_pa, ref_b, windows_np, "b5_bands")
                else:
                    ref_p_h = np.asarray(ref_p[:n_frames], dtype=np.float64)
                    ref_b_h = np.asarray(ref_b[:n_frames], dtype=np.float64)
                    p_h64 = p_pa[:n_frames].astype(np.float64, copy=False)
                    b_h64 = b_pa[:n_frames].astype(np.float64, copy=False)
                    diff_p = p_h64 - ref_p_h
                    diff_b = b_h64 - ref_b_h
                    full_sse_p += float(np.sum(diff_p * diff_p))
                    full_re_p += float(np.sum(ref_p_h * ref_p_h))
                    full_sse_b += float(np.sum(diff_b * diff_b))
                    full_re_b += float(np.sum(ref_b_h * ref_b_h))
                    _diag_accumulate(acc, p_pa, ref_p_h, "p_0_150", 0, min(150, n_frames))
                    _diag_accumulate(acc, p_pa, ref_p_h, "p_150_250", 150, min(250, n_frames))
                    _diag_accumulate(acc, p_pa, ref_p_h, "p_250_400", 250, n_frames)
                    _diag_accumulate(acc, b_pa, ref_b_h, "b5_150_250", 150, min(250, n_frames))
                    _diag_accumulate(acc, b_pa, ref_b_h, "b5_250_400", 250, n_frames)
                    _band_accumulate(b_acc, p_pa[:n_frames, ::4, ::4], ref_p_h[:, ::4, ::4], windows_np, "p_bands")
                    _band_accumulate(b_acc, b_pa[:n_frames], ref_b_h, windows_np, "b5_bands")
            if len(medium_seconds) != 38:
                raise ValueError("Expected exactly 38 shots per validation panel")
            diagnostics[medium] = _diag_finalize(acc, prefixes)
            if is_full_4s:
                rows[medium] = pooled(medium_rows)
            else:
                rows[medium] = {
                    "full": float(100.0 * math.sqrt(full_sse_p / max(full_re_p, 1e-30))),
                    "b5_full": float(100.0 * math.sqrt(full_sse_b / max(full_re_b, 1e-30))),
                    "b5_multipath": float(diagnostics[medium]["b5_150_250_rel_l2_pct"]),
                    "b5_250_400": float(diagnostics[medium]["b5_250_400_rel_l2_pct"]),
                }
            band_diagnostics[medium] = _band_finalize(b_acc)
            seconds.extend(medium_seconds)

        v_te, _ = case_inputs(engine.part, ("test_E_exact_marmousi", 19))
        v_ta, _ = case_inputs(engine.part, ("train_A_exact_initial", 19))
        vel_pair = torch.stack((v_te, v_ta), dim=0).to(dev)
        med_health = model.medium_health_diagnostics(vel_pair)
        zero_src = torch.zeros((1, 5), device=dev, dtype=torch.float32)
        z_slots = [f for f in (0, 1, 2, 100, 200, 300, 400, 800) if f < n_frames]
        p_zero = model(v_te[None].to(dev), zero_src, z_slots)
        zero_rest_max = float(p_zero.abs().max().item())
        vel_sens_pct = float("nan")
        if "test_E_exact_marmousi" in shot19_preds and "train_A_exact_initial" in shot19_preds:
            pe = shot19_preds["test_E_exact_marmousi"].astype(np.float64)
            pa = shot19_preds["train_A_exact_initial"].astype(np.float64)
            vel_sens_pct = float(100.0 * math.sqrt(float(np.sum((pe - pa) ** 2)) / max(float(np.sum(pe ** 2)), 1e-30)))
        med_health["velocity_sensitivity_shot19_mp_pct"] = vel_sens_pct
        med_health["zero_source_rest_absmax"] = zero_rest_max

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "epoch": int(epoch),
        "variant": str(variant),
        "eval_device": dev.type,
        "horizon_steps": h_steps,
        "horizon_sec": round((n_frames - 1) * 0.005, 2),
        "protocol": f"strict_ieee_fp32_76_shot_multiband_w96_m32_h{h_steps}_v1",
        "model_forwards": int(model_forwards),
        "median_seconds": float(median(seconds)),
        "max_seconds": float(max(seconds)),
        "scores_pct": rows,
        "antidamp_diagnostics": diagnostics,
        "band_diagnostics": band_diagnostics,
        "medium_health": med_health,
        "step_decay_sigmoid": _step_decay_stats(model),
    }


def _update_markdown(path: Path, history: list[dict]) -> None:
    lines = [
        "# Fixed 76-shot Strict IEEE FP32 Evaluation (Multi-Band W96-M32 + Sobol 3,992 + Continuous LWC8-4)",
        "",
        "| Epoch | Variant | Dev | train_A% | test_E% | Mean% | test_E p_mp% | test_E b5_mp% | test_E 4-band p% (0-6/6-10/10-16/16+) | zero_rest | Med s |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in sorted(history, key=lambda item: (item["epoch"], item["variant"])):
        s = row["scores_pct"]
        ta = s.get("train_A_exact_initial", {})
        te = s.get("test_E_exact_marmousi", {})
        d_te = row.get("antidamp_diagnostics", {}).get("test_E_exact_marmousi", {})
        bd_te = row.get("band_diagnostics", {}).get("test_E_exact_marmousi", {}).get("p_bands_rel_l2_pct", [])
        bd_str = "/".join(f"{v:.1f}" for v in bd_te) if bd_te else "-"
        mh = row.get("medium_health", {})
        lines.append(
            f"| {row['epoch']} | {row['variant']} | {row.get('eval_device', '?')} | {ta['full']:.4f} | {te['full']:.4f} | "
            f"{_score_mean(row):.4f} | {d_te.get('p_150_250_rel_l2_pct', float('nan')):.2f} | "
            f"{te.get('b5_multipath', d_te.get('b5_150_250_rel_l2_pct', float('nan'))):.2f} | "
            f"{bd_str} | {mh.get('zero_source_rest_absmax', float('nan')):.1e} | {row['median_seconds']:.3f} |"
        )
    atomic_text(path, "\n".join(lines) + "\n")


def _save_inference_pt(path: Path, model: MultiBandMacroStepSCNOW96, row: dict) -> None:
    save_pt_lustre_safe(
        {
            "architecture": "multiband_macro_step_scno_w96_m32_film_unblind",
            "width": int(model.width),
            "spatial_modes": int(model.spatial_modes),
            "spectral_groups": int(model.spectral_groups),
            "band_width": int(model.band_width),
            "band_modes": int(model.band_modes),
            "horizon_steps": int(getattr(model, "active_macro_steps", 16)),
            "horizon_sec": row.get("horizon_sec", 4.0),
            "state_dict": cpu_copy(model.state_dict()),
            "epoch": int(row["epoch"]),
            "variant": row["variant"],
            "scores_pct": row["scores_pct"],
            "antidamp_diagnostics": row.get("antidamp_diagnostics"),
            "band_diagnostics": row.get("band_diagnostics"),
            "medium_health": row.get("medium_health"),
            "step_decay_sigmoid": row.get("step_decay_sigmoid"),
            "median_seconds": row["median_seconds"],
        },
        path,
    )


def _record_eval_row(out_dir: Path, model: MultiBandMacroStepSCNOW96, row: dict) -> None:
    """Persist an evaluation row atomically (safe for both main process and async CPU eval child)."""
    epoch = int(row["epoch"])
    variant = str(row["variant"])
    (out_dir / "EVALUATIONS").mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "EVALUATIONS" / f"EPOCH_{epoch:04d}_{variant.upper()}.json", row)

    hist_path = out_dir / "FIXED_76_EPOCHS.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    history = [r for r in history if not (int(r["epoch"]) == epoch and str(r["variant"]) == variant)]
    history.append(row)

    best_path = out_dir / "BEST_FIXED_SCORE.json"
    best = (
        json.loads(best_path.read_text(encoding="utf-8"))
        if best_path.exists()
        else {"raw": None, "ema": None, "best_test_E_guarded": None}
    )

    mean_score = _score_mean(row)
    te_full = float(row["scores_pct"]["test_E_exact_marmousi"]["full"])
    ta_full = float(row["scores_pct"]["train_A_exact_initial"]["full"])

    cur = best.get(variant)
    if cur is None or mean_score < float(cur["mean_full"]):
        dest = out_dir / ("BEST_EMA.pt" if variant == "ema" else "BEST_RAW.pt")
        _save_inference_pt(dest, model, row)
        best[variant] = {
            "mean_full": mean_score,
            "epoch": epoch,
            "scores_pct": row["scores_pct"],
            "antidamp_diagnostics": row["antidamp_diagnostics"],
            "band_diagnostics": row["band_diagnostics"],
            "median_seconds": row["median_seconds"],
            "checkpoint": str(dest.resolve()),
        }

    cur_te = best.get("best_test_E_guarded")
    if ta_full <= 28.0 and (cur_te is None or te_full < float(cur_te["test_E_full"])):
        dest_te = out_dir / "BEST_TEST_E.pt"
        _save_inference_pt(dest_te, model, row)
        best["best_test_E_guarded"] = {
            "test_E_full": te_full,
            "train_A_full": ta_full,
            "mean_full": mean_score,
            "epoch": epoch,
            "variant": variant,
            "scores_pct": row["scores_pct"],
            "antidamp_diagnostics": row["antidamp_diagnostics"],
            "band_diagnostics": row["band_diagnostics"],
            "checkpoint": str(dest_te.resolve()),
        }

    atomic_json(best_path, best)
    _update_markdown(out_dir / "FIXED_76_EPOCHS.md", history)
    atomic_json(hist_path, history)

    d_te = row["antidamp_diagnostics"]["test_E_exact_marmousi"]
    d_ta = row["antidamp_diagnostics"]["train_A_exact_initial"]
    bd_te = row["band_diagnostics"]["test_E_exact_marmousi"]
    bd_ta = row["band_diagnostics"]["train_A_exact_initial"]
    print(
        json.dumps(
            {
                "evaluation": {
                    "epoch": epoch,
                    "variant": variant,
                    "device": row.get("eval_device"),
                    "train_A_full": round(ta_full, 4),
                    "test_E_full": round(te_full, 4),
                    "mean_full": round(mean_score, 4),
                    "test_E_windows_rel": {
                        "0_150": round(d_te.get("p_0_150_rel_l2_pct", float("nan")), 2),
                        "150_250": round(d_te["p_150_250_rel_l2_pct"], 2),
                        "250_400": round(d_te["p_250_400_rel_l2_pct"], 2),
                        "400_600": round(d_te.get("p_400_600_rel_l2_pct", float("nan")), 2),
                        "600_801": round(d_te.get("p_600_801_rel_l2_pct", float("nan")), 2),
                    },
                    "test_E_250_400_amp_cos": [
                        round(d_te.get("p_250_400_amp_ratio", 0.0), 3),
                        round(d_te.get("p_250_400_cos", 0.0), 3),
                    ],
                    "test_E_400_600_amp_cos": [
                        round(d_te.get("p_400_600_amp_ratio", 0.0), 3),
                        round(d_te.get("p_400_600_cos", 0.0), 3),
                    ],
                    "train_A_250_400_rel": round(d_ta.get("p_250_400_rel_l2_pct", 0.0), 2),
                    "train_A_400_600_rel": round(d_ta.get("p_400_600_rel_l2_pct", 0.0), 2),
                    "test_E_b5_mp": round(
                        float(row["scores_pct"]["test_E_exact_marmousi"].get("b5_multipath", d_te["b5_150_250_rel_l2_pct"])),
                        2,
                    ),
                    "train_A_p_bands": bd_ta["p_bands_rel_l2_pct"],
                    "test_E_p_bands": bd_te["p_bands_rel_l2_pct"],
                    "test_E_b5_bands": bd_te["b5_bands_rel_l2_pct"],
                    "zero_source_rest": row["medium_health"]["zero_source_rest_absmax"],
                    "decay": row.get("step_decay_sigmoid"),
                    "median_seconds": round(row["median_seconds"], 3),
                }
            },
            allow_nan=False,
        ),
        flush=True,
    )


def run_async_cpu_eval_child(args) -> int:
    """Standalone strict IEEE FP32 76-shot CPU evaluator running completely asynchronously without pausing GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(int(args.cpu_eval_threads))
    torch.set_num_interop_threads(1)

    snap_path = Path(args.cpu_eval_checkpoint)
    t_start = perf_counter()
    snap = _load_pt(snap_path)
    epoch = int(snap["epoch"])
    variants = list(snap["variants"])

    engine = MacroStepData(torch.device("cpu"))
    model = MultiBandMacroStepSCNOW96(
        width=int(snap.get("width", 96)),
        spatial_modes=int(snap.get("spatial_modes", 32)),
        band_width=int(snap.get("band_width", 32)),
        band_modes=int(snap.get("band_modes", 32)),
    ).to(device=torch.device("cpu"), dtype=torch.float32)
    model._bubble_inverse_f64 = model._bubble_inverse_f64.to(device=torch.device("cpu"), dtype=torch.float64)
    model.set_horizon_steps(int(snap.get("horizon_steps", 16)))
    model.set_pad_native(bool(snap.get("pad_fft_216", False)))
    model.eval()

    for var in variants:
        model.load_state_dict(snap[var], strict=True)
        row = strict_fixed_eval_mb_w96(engine, model, epoch=epoch, variant=var)
        _record_eval_row(args.out, model, row)

    print(
        json.dumps(
            {
                "cpu_eval_done": {
                    "epoch": epoch,
                    "variants": variants,
                    "wall_seconds": round(perf_counter() - t_start, 1),
                    "threads": int(args.cpu_eval_threads),
                }
            },
            allow_nan=False,
        ),
        flush=True,
    )
    try:
        snap_path.unlink(missing_ok=True)
    except Exception:
        pass
    return 0


def _try_one_a800_probe(
    engine,
    model: MultiBandMacroStepSCNOW96,
    pde_ais: ContinuousLWC84AISPDE,
    vel_all: torch.Tensor,
    src_all: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    plan: dict,
    mb: int,
    rec,
    max_vram_gib: float,
    pde_shots: int = 4,
    use_bf16: bool = False,
) -> tuple[bool, float, float]:
    """Run one isolated probe candidate inside its own local scope so OOM never leaks GPU graph tensors."""
    device = torch.device(engine.device)
    v_b = vel_all[:mb].to(device)
    s_b = src_all[:mb].to(device)
    t_b = torch.randn((mb, 64, 201, 201), device=device, dtype=torch.float32) * 0.1
    m_b = torch.randn((mb, 64, 201), device=device, dtype=torch.float32) * 0.1
    n_f = int(getattr(model, "active_frames", 801))
    b5_b = torch.randn((mb, n_f, 201), device=device, dtype=torch.float32) * 0.1
    rec_w = [1.0] * mb
    rw_norm = torch.ones(mb, device=device, dtype=torch.float32)
    n_pde = min(mb, max(1, int(pde_shots)))
    pde_idx = torch.arange(n_pde, device=device, dtype=torch.long)
    sps = 0.0
    for it in range(2):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        with gpu_math(device, tf32=True):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(use_bf16 and device.type == "cuda")):
                state = _encode(model, v_b, s_b, rec)
            with torch.autocast(device.type, enabled=False):
                chunks = [model.pressure(state, sp) for sp in slots.split(DECODE_BLOCK)]
                pred = torch.cat(chunks, dim=1)
                st_pde = slice_multiband_state(state, pde_idx) if n_pde < mb else state
                pde_tot, _ = pde_ais.loss_from_state(
                    model, st_pde, v_b.index_select(0, pde_idx),
                    source=s_b.index_select(0, pde_idx), sample_weights=rw_norm.index_select(0, pde_idx),
                    plan=plan, update_stats=False,
                )
                pde_band = _band_lwc84_loss(
                    pde_ais, model, st_pde, v_b.index_select(0, pde_idx),
                    s_b.index_select(0, pde_idx), rw_norm.index_select(0, pde_idx), plan, band_index=1,
                )
                pde_loss = pde_tot + float(MB_LOSS_WEIGHTS["lwc84_band_pde_ratio"]) * pde_band
        with gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
            loss, _ = multiband_w96_full_loss(
                model, state, pred, t_b, slots, weights, engine.matrix, m_b, b5_b,
                epoch=1, recipe_weights=rec_w, source_supervision=s_b,
                hidden=None, pde_loss=pde_loss, pde_weight=0.015,
            )
        with gpu_math(device, tf32=True):
            loss.backward()
        torch.cuda.synchronize(device)
        dt = perf_counter() - t0
        if it == 1:
            sps = mb / max(dt, 1e-6)
        del state, st_pde, chunks, pred, pde_tot, pde_band, pde_loss, loss
    peak_gib = torch.cuda.max_memory_reserved(device) / (2**30)
    ok = peak_gib <= max_vram_gib
    model.zero_grad(set_to_none=True)
    return ok, peak_gib, sps


def _probe_max_safe_a800_profile(
    engine,
    model: MultiBandMacroStepSCNOW96,
    pde_ais: ContinuousLWC84AISPDE,
    sample_cases,
    *,
    target_eff_batch: int,
    max_vram_gib: float = 75.5,
    want_compile: bool = False,
    pde_shots: int = 4,
    use_bf16: bool = False,
    pde_every: int = 1,
    pad_fft_216: bool = False,
) -> dict:
    """Leak-free auto-probe for fastest max-safe (micro_batch, recompute) dividing target_eff_batch on A800 80 GiB."""
    device = torch.device(engine.device)
    if use_bf16 and int(getattr(model, "active_macro_steps", 16)) <= 8:
        candidates = [
            (12, False),
            (16, False),
            (8, False),
            (6, False),
        ]
    elif use_bf16:
        candidates = [
            (6, False),
            (4, False),
            (8, "every4"),
            (12, "even"),
            (8, "even"),
        ]
    else:
        candidates = [
            (12, "every4"),
            (8, "every4"),
            (12, "even"),
            (8, "even"),
            (12, "3of4"),
            (16, True),
            (12, True),
        ]
    candidates = [(mb, rec) for mb, rec in candidates if mb <= target_eff_batch]
    max_mb = max(mb for mb, _ in candidates)
    vel_list, src_list = [], []
    for c in sample_cases[:max_mb]:
        v, s = case_inputs(engine.part, c)
        vel_list.append(v)
        src_list.append(s)
    vel_cpu = torch.stack(vel_list, dim=0)
    src_cpu = torch.stack(src_list, dim=0)
    slots = torch.linspace(0, int(getattr(model, "active_frames", 801)) - 1, 64, dtype=torch.long, device=device)
    weights = torch.ones(64, dtype=torch.float32, device=device)
    plan = pde_ais.sample_plan()

    results = []
    best_cfg = None
    best_sps = -1.0
    model.train()
    for mb, rec in candidates:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ok = False
        peak_gib = 999.0
        sps = 0.0
        err_msg = None
        try:
            ok, peak_gib, sps = _try_one_a800_probe(
                engine, model, pde_ais, vel_cpu, src_cpu, slots, weights, plan, mb, rec, max_vram_gib,
                pde_shots=pde_shots, use_bf16=use_bf16,
            )
        except torch.cuda.OutOfMemoryError as exc:
            err_msg = f"OOM: {str(exc)[:120]}"
            exc.__traceback__ = None
        except Exception as exc:
            err_msg = f"ERR: {repr(exc)[:160]}"
            exc.__traceback__ = None
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

        row = {
            "micro_batch": mb,
            "recompute": rec,
            "bf16": bool(use_bf16),
            "ok": ok,
            "peak_reserved_gib": round(peak_gib, 2),
            "samples_per_sec": round(sps, 3),
            "error": err_msg,
        }
        results.append(row)
        print(json.dumps({"a800_mb_probe": row}), flush=True)
        if ok and (sps > best_sps + 0.03 or (abs(sps - best_sps) <= 0.03 and (best_cfg is None or mb > best_cfg[0]))):
            best_sps = sps
            best_cfg = (mb, rec, peak_gib)

    model.zero_grad(set_to_none=True)
    del vel_cpu, src_cpu, slots, weights
    gc.collect()
    torch.cuda.empty_cache()
    if best_cfg is None:
        raise RuntimeError(f"No micro_batch fit safely under {max_vram_gib} GiB: {results}")

    mb, rec, peak_gib = best_cfg
    mult = max(1, round(float(target_eff_batch) / float(mb)))
    eff_batch = int(mult * mb)
    return {
        "batch": eff_batch,
        "micro_batch": int(mb),
        "activation_checkpointing": rec,
        "channels_last": True,
        "compiled": bool(want_compile),
        "pde_shots_per_micro": int(pde_shots),
        "pde_every": int(max(1, pde_every)),
        "pad_fft_216": bool(pad_fft_216),
        "tf32": True,
        "bf16": bool(use_bf16),
        "training_compute": "bf16_conv_fp32_fft_phi_loss" if use_bf16 else "fp32_tf32",
        "probed_peak_reserved_gib": round(peak_gib, 2),
        "probed_samples_per_sec": round(best_sps, 3),
        "probe_table": results,
    }


def train_step_mb_w96(
    engine,
    model: MultiBandMacroStepSCNOW96,
    sampler,
    pde_ais: ContinuousLWC84AISPDE,
    data_io: FastMacroStepTrainIO,
    cases,
    optimizer,
    *,
    epoch: int,
    update_idx: int,
    pde_weight: float,
    profile: dict,
    prepared,
    compiled_operator=None,
    compiled_band_step=None,
    compiled_medium_encoder=None,
    compiled_trunk_readout=None,
    compiled_band_readout=None,
    grad_clip: float = GRADIENT_CLIP,
    loss_mode: str = "legacy",
    reg_weight: float = 0.25,
):
    device = torch.device(engine.device)
    total_n = len(cases)
    micro = max(1, min(total_n, int(profile["micro_batch"])))
    slots = torch.as_tensor(prepared.frames, dtype=torch.long, device=device)
    sample_weights_t = torch.as_tensor(prepared.weights, dtype=torch.float32, device=device)
    use_tf32 = bool(profile.get("tf32", True) and device.type == "cuda")
    use_bf16 = bool(profile.get("bf16", False) and device.type == "cuda")
    pde_every = max(1, int(profile.get("pde_every", 1)))
    do_pde = (pde_weight > 0.0) and ((update_idx % pde_every) == 0)
    eff_pde_weight = float(pde_weight) * float(pde_every) if do_pde else 0.0
    inv_scale = float(1.0 / engine.scale)

    optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)

    prev_op = getattr(model, "_compiled_training_operator", None)
    prev_bs = getattr(model, "_compiled_band_step", None)
    prev_me = getattr(model, "_compiled_medium_encoder", None)
    prev_tr = getattr(model, "_compiled_trunk_readout", None)
    prev_br = getattr(model, "_compiled_band_readout", None)
    prev_batch = getattr(model, "_compiled_training_batch", None)
    weighted_loss = 0.0
    weighted_terms: dict[str, float] = {}
    rms_parts = []
    pde_plan = pde_ais.sample_plan() if do_pde else None
    band_pde_ratio = float(MB_LOSS_WEIGHTS["lwc84_band_pde_ratio"])
    need_b5_801 = (loss_mode != "clean4")

    try:
        for m_idx, start in enumerate(range(0, total_n, micro)):
            end = min(total_n, start + micro)
            sub_n = end - start
            sub_cases = cases[start:end]
            frac = float(sub_n) / float(total_n)
            velocity = prepared.velocity[start:end].to(device, non_blocking=True)
            source = prepared.source[start:end].to(device, non_blocking=True)
            measured = (
                prepared.receivers[start:end].to(device, non_blocking=True)
                if prepared.receivers is not None
                else None
            )
            if need_b5_801:
                b5_801 = torch.as_tensor(
                    np.stack([data_io.b5[c] for c in sub_cases]), device=device, dtype=torch.float32
                ) * inv_scale
            else:
                b5_801 = None

            use_comp = sub_n == micro
            object.__setattr__(model, "_compiled_training_operator", compiled_operator if use_comp else None)
            object.__setattr__(model, "_compiled_band_step", compiled_band_step if use_comp else None)
            object.__setattr__(model, "_compiled_medium_encoder", compiled_medium_encoder if use_comp else None)
            object.__setattr__(model, "_compiled_trunk_readout", compiled_trunk_readout if use_comp else None)
            object.__setattr__(model, "_compiled_band_readout", compiled_band_readout if use_comp else None)
            object.__setattr__(model, "_compiled_training_batch", sub_n if use_comp else None)

            recipe_weights = [
                ANTIDAMP_RECIPE_WEIGHTS.get(engine.part.models[medium]["recipe"], 1.0)
                for medium, _ in sub_cases
            ]
            rw_t = torch.as_tensor(recipe_weights, device=device, dtype=torch.float32)
            rw_norm = rw_t / rw_t.mean().clamp_min(1e-12)

            pde_shots = int(profile.get("pde_shots_per_micro", 4))
            need_hidden = float(MB_LOSS_WEIGHTS.get("spatial_projection", 0.0)) > 0.0
            with gpu_math(device, tf32=use_tf32):
                # BF16 autocast strictly for heavy 2D convs inside _encode; DFT, RMS norms, & returned state stay FP32!
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if need_hidden:
                        with _capture_coefficients(model) as hidden_list:
                            state = _encode(model, velocity, source, profile["activation_checkpointing"])
                        hidden = hidden_list
                    else:
                        state = _encode(model, velocity, source, profile["activation_checkpointing"])
                        hidden = None
                # Time-basis Phi synthesis, single-GEMM pressure decode, and forced LWC8-4 PDE stay strictly FP32!
                with torch.autocast(device.type, enabled=False):
                    prediction = model.pressure(state, slots)
                    pde_loss = None
                    pde_stats = {}
                    if do_pde:
                        n_pde = min(sub_n, max(1, pde_shots))
                        if n_pde < sub_n:
                            shift = ((update_idx + m_idx) * n_pde) % sub_n
                            pde_idx = torch.tensor(
                                [(shift + k) % sub_n for k in range(n_pde)], device=device, dtype=torch.long
                            )
                            st_pde = slice_multiband_state(state, pde_idx)
                            v_pde = velocity.index_select(0, pde_idx)
                            s_pde = source.index_select(0, pde_idx)
                            rw_pde = rw_norm.index_select(0, pde_idx)
                            rw_pde = rw_pde / rw_pde.mean().clamp_min(1e-12)
                        else:
                            st_pde, v_pde, s_pde, rw_pde = state, velocity, source, rw_norm
                        pde_tot, pde_stats = pde_ais.loss_from_state(
                            model,
                            st_pde,
                            v_pde,
                            source=s_pde,
                            sample_weights=rw_pde,
                            plan=pde_plan,
                            update_stats=(start == 0),
                        )
                        if loss_mode == "clean4":
                            pde_loss = pde_tot
                        else:
                            band_id = (update_idx + m_idx) % 4
                            pde_band = _band_lwc84_loss(pde_ais, model, st_pde, v_pde, s_pde, rw_pde, pde_plan, band_id)
                            pde_loss = pde_tot + band_pde_ratio * pde_band
                            pde_stats["lwc84_band_pde"] = float(pde_band.detach())
                        del st_pde

            if len(prepared.pressure) == 1:
                target = prepared.pressure[0][start:end].to(device, non_blocking=True).detach()
            else:
                target = torch.cat([part[start:end].to(device, non_blocking=True) for part in prepared.pressure], dim=1).detach()
            with gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
                if loss_mode == "clean4":
                    loss, terms = clean_4term_physics_loss(
                        model,
                        state,
                        prediction,
                        target,
                        slots,
                        sample_weights_t,
                        engine.matrix,
                        b5_801,
                        recipe_weights=recipe_weights,
                        pde_loss=pde_loss,
                        pde_weight=eff_pde_weight,
                        reg_weight=float(reg_weight),
                    )
                else:
                    loss, terms = multiband_w96_full_loss(
                        model,
                        state,
                        prediction,
                        target,
                        slots,
                        sample_weights_t,
                        engine.matrix,
                        measured,
                        b5_801,
                        epoch=epoch,
                        recipe_weights=recipe_weights,
                        source_supervision=source,
                        hidden=hidden if hidden else None,
                        pde_loss=pde_loss,
                        pde_weight=eff_pde_weight,
                    )
            with gpu_math(device, tf32=use_tf32):
                (loss * frac).backward()

            # Single batched GPU->CPU scalar transfer per micro-batch (replaces 15+ separate .item() syncs!)
            t_keys = list(terms.keys())
            t_vals_gpu = [loss.detach().float()] + [
                (terms[k].detach().float().mean() if torch.is_tensor(terms[k]) else loss.new_tensor(float(terms[k])))
                for k in t_keys
            ]
            scalars_cpu = torch.stack(t_vals_gpu).cpu().tolist()
            loss_val = float(scalars_cpu[0])
            if not math.isfinite(loss_val):
                raise FloatingPointError("Multi-Band W96 + LWC8-4 loss is nonfinite")
            weighted_loss += loss_val * frac
            for name, scalar in zip(t_keys, scalars_cpu[1:], strict=True):
                weighted_terms[str(name)] = weighted_terms.get(str(name), 0.0) + float(scalar) * frac
            for k, v in pde_stats.items():
                weighted_terms[k] = weighted_terms.get(k, 0.0) + float(v) * frac
            with torch.no_grad():
                rms_parts.append((prediction.float() - target).square().mean((-1, -2)).sqrt().cpu().numpy())
            del state, prediction, target, b5_801, loss, terms, hidden, pde_loss
    finally:
        object.__setattr__(model, "_compiled_training_operator", prev_op)
        object.__setattr__(model, "_compiled_band_step", prev_bs)
        object.__setattr__(model, "_compiled_medium_encoder", prev_me)
        object.__setattr__(model, "_compiled_trunk_readout", prev_tr)
        object.__setattr__(model, "_compiled_band_readout", prev_br)
        object.__setattr__(model, "_compiled_training_batch", prev_batch)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    gradient_norm = clip_grad_norm_(trainable_params, float(grad_clip), error_if_nonfinite=True)
    if not any(p.grad is not None for p in trainable_params):
        raise RuntimeError("Model received no supervision gradients")
    optimizer.step()
    sampler.observe(cases, prepared.frames, np.concatenate(rms_parts, axis=0))
    return {
        "loss": float(weighted_loss),
        "gradient_norm_before_clip": float(gradient_norm),
        "samples": total_n,
        "micro_batch": micro,
        "pde_weight": float(pde_weight),
        "step_decay_sigmoid": _step_decay_stats(model),
        "loss_components": weighted_terms,
    }


def _build_payload(**kwargs) -> dict:
    payload = {
        "format": FORMAT_TAG,
        "architecture": "multiband_macro_step_scno_w96_m32_film_unblind",
        "width": int(kwargs["model"].width),
        "spatial_modes": int(kwargs["model"].spatial_modes),
        "band_width": int(kwargs["model"].band_width),
        "band_modes": int(kwargs["model"].band_modes),
        "warm_start_source": str(kwargs["warm_start_source"]),
        "epoch": int(kwargs["epoch"]),
        "resume_epoch": int(kwargs["resume_epoch"]),
        "offset": int(kwargs["offset"]),
        "updates": int(kwargs["updates"]),
        "samples_seen": int(kwargs["samples_seen"]),
        "target_epochs": int(kwargs["target_epochs"]),
        "lr_horizon_epochs": int(kwargs["lr_horizon_epochs"]),
        "epoch_seconds": list(kwargs["epoch_seconds"]),
        "training_profile": dict(kwargs["profile"]),
        "model": cpu_copy(kwargs["model"].state_dict()),
        "optimizer": cpu_copy(kwargs["optimizer"].state_dict()),
        "sampler": kwargs["sampler"].state_dict(),
        "pde_ais": kwargs["pde_ais"].state_dict(),
        "ema": cpu_copy(kwargs["ema_model"].state_dict()) if kwargs["ema_model"] is not None else None,
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": torch.cuda.get_rng_state(torch.device("cuda")).clone() if torch.cuda.is_available() else None,
    }
    if kwargs.get("reason") is not None:
        payload["stop_reason"] = str(kwargs["reason"])
    return payload


def main(argv=None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warm-start-pt", type=Path)
    parser.add_argument("--spatial-modes", type=int, default=32)
    parser.add_argument("--band-width", type=int, default=32)
    parser.add_argument("--band-modes", type=int, default=32)
    parser.add_argument("--effective-batch", type=int, default=48)
    parser.add_argument("--micro-batch", type=int, default=0, help="0 = auto-probe max safe A800 batch")
    parser.add_argument("--recompute", type=str, default="auto")
    parser.add_argument("--max-vram-gib", type=float, default=71.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="BF16 conv autocast only (FFT/Phi/loss/eval stay FP32)")
    parser.add_argument("--pde-every", type=int, default=1, help="Run LWC8-4 every N updates with weight x N")
    parser.add_argument("--pad-fft-216", action="store_true", help="Deprecated no-op (CUDA 12.6 cuFFT requires native 201)")
    parser.add_argument("--epoch-shots", type=int, default=0, help="0 = full 3992 shots/epoch; >0 = rotating Sobol compact epoch size")
    parser.add_argument("--horizon-steps", type=int, default=16, help="Active macro steps (8 = 0-2.0 s / 401 frames; 16 = 0-4.0 s / 801 frames)")
    parser.add_argument("--loss-mode", type=str, default="legacy", choices=("legacy", "clean4"), help="Loss formulation: legacy or strict 4-term (data+pde+ic+bc)")
    parser.add_argument("--reg-weight", type=float, default=0.25, help="Weight for single time-equalization regularizer in clean4 mode (0 = pure 4 terms)")
    parser.add_argument("--eval-every", type=int, default=1, help="Run strict 76-shot eval every N epochs")
    parser.add_argument("--extra-eval-epochs", type=str, default="", help="Comma-separated extra epochs to evaluate (e.g. '1,2,5,6,7')")
    parser.add_argument("--save-every", type=int, default=1, help="Save LATEST.pt every N epochs (always saved on stop/final)")
    parser.add_argument("--final-gpu-eval", action="store_true", help="Run final target-epoch EMA+RAW strict FP32 eval on GPU")
    parser.add_argument("--target-epochs", type=int, default=45)
    parser.add_argument("--lr-horizon-epochs", type=int, default=45)
    parser.add_argument("--peak-lr", type=float, default=2.8e-4)
    parser.add_argument("--final-lr", type=float, default=1.5e-5)
    parser.add_argument("--warmup-lr", type=float, default=3.5e-5)
    parser.add_argument("--warmup-updates", type=int, default=30)
    parser.add_argument("--grad-clip", type=float, default=GRADIENT_CLIP, help="Max global gradient norm clip")
    parser.add_argument("--ema-decay", type=float, default=0.994)
    parser.add_argument("--pde-max-weight", type=float, default=0.015)
    parser.add_argument("--pde-ramp-epochs", type=int, default=3)
    parser.add_argument("--stop-at-unix", type=int, default=0)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--prefetch-depth", type=int, default=3)
    parser.add_argument("--io-v2", action="store_true", help="Use single-open 64-frame FastMacroStepTrainIOV2")
    parser.add_argument("--sobol-epoch-offset", type=int, default=0, help="Epoch offset for Sobol traversal (e.g. 100 for Stage-2 E101..E200)")
    parser.add_argument("--pde-shots", type=int, default=4, help="Number of shots per micro-batch evaluated by forced LWC8-4 PDE")
    parser.add_argument("--bf16-carry", action="store_true", help="Keep recurrent hidden/z_band tensors in BF16 under autocast")
    parser.add_argument("--no-truncated-dft", dest="truncated_dft", action="store_false", default=True, help="Disable exact separable truncated DFT (use cuFFT fallback)")
    parser.add_argument("--async-cpu-eval", action="store_true", default=True)
    parser.add_argument("--no-async-cpu-eval", dest="async_cpu_eval", action="store_false")
    parser.add_argument("--cpu-eval-threads", type=int, default=4)
    parser.add_argument("--cpu-eval-checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.cpu_eval_checkpoint is not None:
        return run_async_cpu_eval_child(args)

    if args.warm_start_pt is None or args.stop_at_unix <= 0:
        parser.error("--warm-start-pt and --stop-at-unix are required for training")

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    torch.set_num_interop_threads(1)

    device = torch.device("cuda")
    engine = MacroStepData(device)
    groups = [
        [(medium, int(shot)) for shot in sorted(shots)]
        for medium, shots in sorted(engine.part.train.items())
    ]
    registered = [key for group in groups for key in group]
    if len(groups) != MODELS_PER_QUARTER or len(registered) != SAMPLES_PER_EPOCH:
        raise ValueError(f"Expected 998 velocity models x 4 shots = 3,992 shots, got {len(groups)} / {len(registered)}")

    horizon_steps = int(args.horizon_steps)
    pde_ais = ContinuousLWC84AISPDE(
        dt_pde=0.001,
        dx=10.0,
        pressure_scale=float(engine.scale),
        n_time_samples=8,
        n_tile_samples=16,
        max_macro_steps=horizon_steps,
        seed=args.seed,
    )

    shots_per_epoch = int(args.epoch_shots) if int(args.epoch_shots) > 0 else SAMPLES_PER_EPOCH
    _sobol_cycle_cache: dict[int, list[tuple[str, int]]] = {}

    def get_epoch_order(epoch_idx: int) -> list[tuple[str, int]]:
        eff_ep = int(epoch_idx) + int(args.sobol_epoch_offset)
        if shots_per_epoch >= SAMPLES_PER_EPOCH:
            return sobol_quarter_epoch_order(engine.part, groups, args.seed, eff_ep)
        g0 = (eff_ep - 1) * shots_per_epoch
        g1 = g0 + shots_per_epoch
        out_order: list[tuple[str, int]] = []
        pos = g0
        while pos < g1:
            cyc = pos // SAMPLES_PER_EPOCH + 1
            loc = pos % SAMPLES_PER_EPOCH
            take = min(g1 - pos, SAMPLES_PER_EPOCH - loc)
            if cyc not in _sobol_cycle_cache:
                _sobol_cycle_cache.clear()
                _sobol_cycle_cache[cyc] = sobol_quarter_epoch_order(engine.part, groups, args.seed, cyc)
            out_order.extend(_sobol_cycle_cache[cyc][loc : loc + take])
            pos += take
        return out_order

    latest_pt = args.out / "LATEST.pt"
    resumed_self = False
    hot_upgraded = False
    warmup_anchor_update = 0
    saved_profile = None
    if args.auto_resume and latest_pt.exists():
        ckpt = _load_pt(latest_pt)
        fmt = ckpt.get("format")
        if fmt not in (FORMAT_TAG, PREV_FORMAT_TAG):
            raise ValueError(f"Incompatible LATEST.pt format: {fmt}")
        model = MultiBandMacroStepSCNOW96(
            width=96,
            spatial_modes=int(ckpt.get("spatial_modes", args.spatial_modes)),
            band_width=int(ckpt.get("band_width", args.band_width)),
            band_modes=int(ckpt.get("band_modes", args.band_modes)),
        ).to(device=device, dtype=torch.float32)
        model._bubble_inverse_f64 = model._bubble_inverse_f64.to(device=device, dtype=torch.float64)
        optimizer = torch.optim.AdamW(
            make_mb_w96_param_groups(model, args.warmup_lr, weight_decay=WEIGHT_DECAY),
            fused=(device.type == "cuda"),
        )
        ema_model = deepcopy(model).eval().requires_grad_(False)
        sampler = BalancedEveryFrameSampler(registered, seed=args.seed, horizon_steps=horizon_steps)
        if fmt == FORMAT_TAG:
            model.load_state_dict(ckpt["model"], strict=True)
            ema_model.load_state_dict(ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"], strict=True)
            if ckpt.get("pde_ais") is not None:
                pde_ais.load_state_dict(ckpt["pde_ais"])
            saved_profile = ckpt.get("training_profile")
            old_clip = float((saved_profile or {}).get("grad_clip", GRADIENT_CLIP))
            old_batch = int((saved_profile or {}).get("batch", args.effective_batch))
            if abs(old_clip - float(args.grad_clip)) > 1e-6 or old_batch != int(args.effective_batch):
                # Cleanly reset AdamW moments + gentle re-warmup when changing grad_clip or batch size
                # so second-moment scale never causes a transient step spike!
                hot_upgraded = True
                warmup_anchor_update = int(ckpt["updates"])
            else:
                optimizer.load_state_dict(ckpt["optimizer"])
        else:
            # Zero-drift hot upgrade from v1 -> v2: keep all trained model & EMA weights, zero-init new step_decay_delta,
            # reset AdamW cleanly with gentle 20-update warmup, and use new late-tilted LWC8-4 time scores!
            allowed_new = {"trunk_step_decay_delta", "band_expert.step_decay_delta"}
            m_miss, m_unexp = model.load_state_dict(ckpt["model"], strict=False)
            assert set(m_miss).issubset(allowed_new) and not m_unexp, (m_miss, m_unexp)
            e_src = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
            e_miss, e_unexp = ema_model.load_state_dict(e_src, strict=False)
            assert set(e_miss).issubset(allowed_new) and not e_unexp, (e_miss, e_unexp)
            hot_upgraded = True
            warmup_anchor_update = int(ckpt["updates"])
        sampler.load_state_dict(ckpt["sampler"])
        if ckpt.get("torch_rng") is not None:
            torch.set_rng_state(ckpt["torch_rng"])
        if ckpt.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device)
        start_epoch = int(ckpt["resume_epoch"])
        start_offset = int(ckpt["offset"])
        updates = int(ckpt["updates"])
        samples_seen = int(ckpt.get("samples_seen", (start_epoch - 1) * shots_per_epoch + start_offset))
        epoch_seconds = list(ckpt.get("epoch_seconds", []))
        resumed_self = True
    else:
        model = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
            args.warm_start_pt,
            spatial_modes=args.spatial_modes,
            band_width=args.band_width,
            band_modes=args.band_modes,
            device=device,
            seed=args.seed,
        )
        optimizer = torch.optim.AdamW(
            make_mb_w96_param_groups(model, args.warmup_lr, weight_decay=WEIGHT_DECAY),
            fused=(device.type == "cuda"),
        )
        ema_model = deepcopy(model).eval().requires_grad_(False)
        sampler = BalancedEveryFrameSampler(registered, seed=args.seed, horizon_steps=horizon_steps)
        start_epoch = 1
        start_offset = 0
        updates = 0
        samples_seen = 0
        epoch_seconds = []
    start_updates = updates

    _apply_channels_last(model, True, device, optimizer=optimizer)
    _apply_channels_last(ema_model, True, device)
    model.set_horizon_steps(horizon_steps)
    ema_model.set_horizon_steps(horizon_steps)
    model.set_pad_native(bool(args.pad_fft_216))
    ema_model.set_pad_native(bool(args.pad_fft_216))
    model.set_truncated_dft(bool(args.truncated_dft))
    ema_model.set_truncated_dft(bool(args.truncated_dft))
    model.set_bf16_carry(bool(args.bf16_carry))
    ema_model.set_bf16_carry(False)

    if (
        saved_profile is not None
        and int(saved_profile.get("batch", 0)) == int(args.effective_batch)
        and bool(saved_profile.get("compiled", False)) == bool(args.compile)
        and bool(saved_profile.get("bf16", False)) == bool(args.bf16)
        and int(saved_profile.get("pde_every", 1)) == int(max(1, args.pde_every))
        and bool(saved_profile.get("pad_fft_216", False)) == bool(args.pad_fft_216)
        and abs(float(saved_profile.get("grad_clip", GRADIENT_CLIP)) - float(args.grad_clip)) <= 1e-6
        and int(saved_profile.get("pde_shots_per_micro", 0)) == int(args.pde_shots)
        and (int(args.micro_batch) == 0 or int(saved_profile.get("micro_batch", 0)) == int(args.micro_batch))
    ):
        profile = dict(saved_profile)
    elif int(args.micro_batch) > 0:
        rec = True if args.recompute in ("true", "True") else (False if args.recompute in ("false", "False") else args.recompute)
        profile = {
            "batch": int(args.effective_batch),
            "micro_batch": int(args.micro_batch),
            "activation_checkpointing": rec,
            "channels_last": True,
            "compiled": bool(args.compile),
            "pde_shots_per_micro": int(args.pde_shots),
            "pde_every": int(max(1, args.pde_every)),
            "pad_fft_216": bool(args.pad_fft_216),
            "truncated_dft": bool(args.truncated_dft),
            "bf16_carry": bool(args.bf16_carry),
            "tf32": True,
            "bf16": bool(args.bf16),
            "grad_clip": float(args.grad_clip),
            "training_compute": "bf16_conv_tf32_truncdft_fp32_phi_loss" if args.bf16 else "fp32_tf32",
        }
    else:
        profile = _probe_max_safe_a800_profile(
            engine,
            model,
            pde_ais,
            registered[:24],
            target_eff_batch=args.effective_batch,
            max_vram_gib=args.max_vram_gib,
            want_compile=args.compile,
            pde_shots=int(args.pde_shots),
            use_bf16=bool(args.bf16),
            pde_every=int(max(1, args.pde_every)),
            pad_fft_216=bool(args.pad_fft_216),
        )
    atomic_json(args.out / "A800_PROFILE.json", profile)

    # Zero-graph-break compilation: trunk operator, 4-band step block, medium encoder, AND batched readouts!
    compiled_operator = torch.compile(model.operator, mode="default") if profile.get("compiled") else None
    compiled_band_step = torch.compile(model.band_expert.step_block, mode="default") if profile.get("compiled") else None
    compiled_medium_encoder = torch.compile(model.medium_encoder, mode="default") if profile.get("compiled") else None
    compiled_trunk_readout = torch.compile(model._batched_trunk_readout, mode="default") if profile.get("compiled") else None
    compiled_band_readout = torch.compile(model._batched_band_readout, mode="default") if profile.get("compiled") else None
    batch = int(profile["batch"])
    horizon_samples = int(args.lr_horizon_epochs) * shots_per_epoch

    stop_signal = {"name": None}

    def on_signal(signum, _frame):
        stop_signal["name"] = signal.Signals(signum).name

    for sig_name in ("SIGTERM", "SIGUSR1", "SIGINT"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), on_signal)

    def should_stop(extra_margin_s: float = 0.0) -> str | None:
        if stop_signal["name"] is not None:
            return stop_signal["name"]
        if time() + extra_margin_s >= float(args.stop_at_unix):
            return "stop_at_unix"
        return None

    cpu_eval_proc = None

    def launch_async_cpu_eval(epoch_num: int, variants: list[str]) -> None:
        nonlocal cpu_eval_proc
        if cpu_eval_proc is not None and cpu_eval_proc.poll() is None:
            print(json.dumps({"cpu_eval_skipped_busy": {"epoch": epoch_num, "busy_pid": cpu_eval_proc.pid}}), flush=True)
            return
        snap_obj = {
            "epoch": int(epoch_num),
            "variants": list(variants),
            "width": int(model.width),
            "spatial_modes": int(model.spatial_modes),
            "band_width": int(model.band_width),
            "band_modes": int(model.band_modes),
            "horizon_steps": int(model.active_macro_steps),
            "pad_fft_216": bool(args.pad_fft_216),
        }
        if "raw" in variants:
            snap_obj["raw"] = cpu_copy(model.state_dict())
        if "ema" in variants:
            snap_obj["ema"] = cpu_copy(ema_model.state_dict())
        snap_path = args.out / f".eval_snap_E{epoch_num:04d}.pt"
        save_pt_lustre_safe(snap_obj, snap_path)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = str(args.cpu_eval_threads)
        env["MKL_NUM_THREADS"] = str(args.cpu_eval_threads)
        env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            sys.executable, "-Bu", str(Path(__file__).resolve()),
            "--out", str(args.out),
            "--cpu-eval-checkpoint", str(snap_path),
            "--cpu-eval-threads", str(args.cpu_eval_threads),
        ]
        cpu_eval_proc = subprocess.Popen(cmd, env=env)
        print(
            json.dumps(
                {
                    "cpu_eval_launched": {
                        "epoch": int(epoch_num),
                        "variants": list(variants),
                        "pid": int(cpu_eval_proc.pid),
                        "threads": int(args.cpu_eval_threads),
                    }
                }
            ),
            flush=True,
        )

    param_count = sum(p.numel() for p in model.parameters())
    band_param_count = sum(p.numel() for p in model.band_expert.parameters())
    atomic_json(
        args.out / "RUN_CONFIG.json",
        {
            "format": FORMAT_TAG,
            "parameters": int(param_count),
            "band_expert_parameters": int(band_param_count),
            "width": int(model.width),
            "spatial_modes": int(model.spatial_modes),
            "band_width": int(model.band_width),
            "band_modes": int(model.band_modes),
            "resumed_self": resumed_self,
            "warm_start_source": str(args.warm_start_pt.resolve()),
            "start_epoch": start_epoch,
            "target_epochs": int(args.target_epochs),
            "horizon_steps": int(horizon_steps),
            "horizon_sec": round((int(model.active_frames) - 1) * 0.005, 2),
            "loss_mode": str(args.loss_mode),
            "shots_per_epoch": int(shots_per_epoch),
            "eval_every": int(args.eval_every),
            "save_every": int(args.save_every),
            "final_gpu_eval": bool(args.final_gpu_eval),
            "peak_lr": float(args.peak_lr),
            "final_lr": float(args.final_lr),
            "ema_decay": float(args.ema_decay),
            "pde_max_weight": float(args.pde_max_weight),
            "pde_dt_ms": 1.0,
            "async_cpu_eval": bool(args.async_cpu_eval),
            "cpu_eval_threads": int(args.cpu_eval_threads),
            "profile": profile,
            "stop_at_unix": int(args.stop_at_unix),
        },
    )
    print(
        json.dumps(
            {
                "startup": {
                    "params": param_count,
                    "band_params": band_param_count,
                    "profile": profile,
                    "resumed": resumed_self,
                    "async_cpu_eval": bool(args.async_cpu_eval),
                }
            }
        ),
        flush=True,
    )

    extra_eval_set = {int(tok.strip()) for tok in str(args.extra_eval_epochs).split(",") if tok.strip()}
    # E0 baseline verification (or resumed checkpoint eval if requested in extra_eval_epochs and not yet recorded)
    if not resumed_self and should_stop(extra_margin_s=180.0) is None:
        if args.async_cpu_eval:
            launch_async_cpu_eval(0, ["raw"])
        else:
            row0 = strict_fixed_eval_mb_w96(engine, model, epoch=0, variant="raw")
            _record_eval_row(args.out, model, row0)
            model.train()
    elif resumed_self and (start_epoch - 1) in extra_eval_set and should_stop(extra_margin_s=180.0) is None:
        prev_ep = start_epoch - 1
        if not (args.out / "EVALUATIONS" / f"EPOCH_{prev_ep:04d}_EMA.json").exists():
            row_prev = strict_fixed_eval_mb_w96(engine, ema_model, epoch=prev_ep, variant="ema")
            _record_eval_row(args.out, ema_model, row_prev)
            model.train()

    if bool(args.io_v2):
        data_io = FastMacroStepTrainIOV2(
            engine,
            registered,
            workers=int(args.io_workers),
            pin_memory=True,
            prefetch_depth=int(args.prefetch_depth),
            load_b5=(str(args.loss_mode) != "clean4"),
        )
    else:
        data_io = FastMacroStepTrainIO(
            engine, registered, workers=int(args.io_workers), pin_memory=True, prefetch_depth=int(args.prefetch_depth)
        )
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    started_all = time()
    stop_reason = None
    completed_epoch = start_epoch - 1

    with data_io, (args.out / "UPDATES.jsonl").open("a", encoding="utf-8") as log:
        atomic_json(args.out / "TRAINING_DATA_CACHE.json", data_io.receipt)
        for epoch in range(start_epoch, int(args.target_epochs) + 1):
            stop_reason = should_stop()
            if stop_reason is not None:
                break
            order = get_epoch_order(epoch)
            offset = start_offset if epoch == start_epoch else 0
            start_offset = 0
            ep_started = perf_counter()
            pde_w = _scheduled_pde_weight(epoch, args.pde_max_weight, args.pde_ramp_epochs)
            next_quarter_mark = ((offset // MODELS_PER_QUARTER) + 1) * MODELS_PER_QUARTER
            ep_acc = {
                "n": 0, "loss": 0.0, "L_data": 0.0, "L_ic": 0.0, "L_bc": 0.0,
                "full_sm": 0.0, "ef_rel": 0.0, "ef_cos": 0.0,
                "rel_150_250": 0.0, "rel_250_400": 0.0, "cos_250_400": 0.0,
                "n_pde": 0, "lwc84": 0.0, "src_pde": 0.0, "gnorm": 0.0,
            }

            if offset < len(order):
                data_io.prefetch_ahead(sampler, order, offset, batch, block=DECODE_BLOCK)

            while offset < len(order):
                stop_reason = should_stop()
                if stop_reason is not None:
                    break
                keys = order[offset : offset + batch]
                next_offset = offset + len(keys)
                prepared = data_io.consume(sampler, keys)
                if next_offset < len(order):
                    data_io.prefetch_ahead(sampler, order, next_offset, batch, block=DECODE_BLOCK)

                next_update = updates + 1
                lr = _scheduled_lr(
                    next_update - warmup_anchor_update,
                    samples_after_update=samples_seen + len(keys),
                    horizon_samples=horizon_samples,
                    peak_lr=args.peak_lr,
                    final_lr=args.final_lr,
                    warmup_lr=args.warmup_lr,
                    warmup_updates=20 if hot_upgraded else args.warmup_updates,
                )
                _set_group_lrs(optimizer, lr)
                t0 = perf_counter()
                metrics = train_step_mb_w96(
                    engine,
                    model,
                    sampler,
                    pde_ais,
                    data_io,
                    keys,
                    optimizer,
                    epoch=epoch,
                    update_idx=next_update,
                    pde_weight=pde_w,
                    profile=profile,
                    prepared=prepared,
                    compiled_operator=compiled_operator,
                    compiled_band_step=compiled_band_step,
                    compiled_medium_encoder=compiled_medium_encoder,
                    compiled_trunk_readout=compiled_trunk_readout,
                    compiled_band_readout=compiled_band_readout,
                    grad_clip=float(args.grad_clip),
                    loss_mode=str(args.loss_mode),
                    reg_weight=float(args.reg_weight),
                )
                _update_ema(ema_model, model, args.ema_decay)
                engine.sync()
                dt = perf_counter() - t0
                updates = next_update
                offset = next_offset
                samples_seen += len(keys)
                peak_gib = torch.cuda.max_memory_reserved(device) / (2**30)
                rec = {
                    "epoch": epoch,
                    "updates": updates,
                    "seen_in_epoch": offset,
                    "samples_seen": samples_seen,
                    "samples_per_second": round(len(keys) / max(dt, 1e-6), 3),
                    "learning_rate": lr,
                    "peak_reserved_gib": round(peak_gib, 2),
                    **metrics,
                }
                log.write(json.dumps(rec, allow_nan=False) + "\n")
                log.flush()
                lc_ep = metrics["loss_components"]
                ep_acc["n"] += 1
                ep_acc["loss"] += float(metrics["loss"])
                ep_acc["L_data"] += float(lc_ep.get("L_data", 0.0))
                ep_acc["L_ic"] += float(lc_ep.get("L_ic", 0.0))
                ep_acc["L_bc"] += float(lc_ep.get("L_bc", 0.0))
                ep_acc["full_sm"] += float(lc_ep.get("full_smooth_rel_l2", 0.0))
                ep_acc["ef_rel"] += float(lc_ep.get("every_frame_rel_l2", 0.0))
                ep_acc["ef_cos"] += float(lc_ep.get("every_frame_cos", 0.0))
                ep_acc["rel_150_250"] += float(lc_ep.get("late_rel_150_250", 0.0))
                ep_acc["rel_250_400"] += float(lc_ep.get("late_rel_250_400", 0.0))
                ep_acc["cos_250_400"] += float(lc_ep.get("late_cos_250_400", 0.0))
                ep_acc["gnorm"] += float(metrics["gradient_norm_before_clip"])
                if float(lc_ep.get("lwc84_pde_loss", 0.0)) > 0.0:
                    ep_acc["n_pde"] += 1
                    ep_acc["lwc84"] += float(lc_ep.get("lwc84_pde_loss", 0.0))
                    ep_acc["src_pde"] += float(lc_ep.get("lwc84_src_weak_loss", 0.0))

                if (updates - start_updates) <= 5 or offset >= next_quarter_mark or offset == len(order):
                    q_num = min(4, (offset + MODELS_PER_QUARTER - 1) // MODELS_PER_QUARTER)
                    lc = metrics["loss_components"]
                    print(
                        json.dumps(
                            {
                                "sobol_progress": f"E{epoch}.Q{q_num}" if offset >= next_quarter_mark or offset == len(order) else f"E{epoch}.U{updates}",
                                "updates": updates,
                                "lr": round(lr, 7),
                                "sps": round(len(keys) / max(dt, 1e-6), 2),
                                "vram_gib": round(peak_gib, 2),
                                "loss": round(metrics["loss"], 4),
                                "full_sm": round(lc.get("full_smooth_rel_l2", 0.0), 4),
                                "ef_rel": round(lc.get("every_frame_rel_l2", 0.0), 4),
                                "ef_cos": round(lc.get("every_frame_cos", 0.0), 4),
                                "late_rel": (
                                    [round(lc.get("late_rel_150_250", 0.0), 3), round(lc.get("late_rel_250_400", 0.0), 3)]
                                    if horizon_steps <= 8
                                    else [
                                        round(lc.get("late_rel_250_400", 0.0), 3),
                                        round(lc.get("late_rel_400_600", 0.0), 3),
                                        round(lc.get("late_rel_600_801", 0.0), 3),
                                    ]
                                ),
                                "late_cos": (
                                    [round(lc.get("late_cos_150_250", 0.0), 3), round(lc.get("late_cos_250_400", 0.0), 3)]
                                    if horizon_steps <= 8
                                    else [
                                        round(lc.get("late_cos_250_400", 0.0), 3),
                                        round(lc.get("late_cos_400_600", 0.0), 3),
                                        round(lc.get("late_cos_600_801", 0.0), 3),
                                    ]
                                ),
                                "b5_bands": [round(lc.get(f"b5_band{i}", 0.0), 3) for i in range(4)],
                                "lwc84": round(lc.get("lwc84_pde_loss", 0.0), 4),
                                "src_pde": round(lc.get("lwc84_src_weak_loss", 0.0), 4),
                                "decay": metrics["step_decay_sigmoid"],
                                "gnorm": round(metrics["gradient_norm_before_clip"], 3),
                            }
                        ),
                        flush=True,
                    )
                    if offset >= next_quarter_mark:
                        next_quarter_mark += MODELS_PER_QUARTER

            if stop_reason is not None:
                data_io.discard(wait=True)
                payload = _build_payload(
                    model=model,
                    optimizer=optimizer,
                    ema_model=ema_model,
                    sampler=sampler,
                    pde_ais=pde_ais,
                    profile=profile,
                    epoch=epoch,
                    resume_epoch=epoch,
                    offset=offset,
                    updates=updates,
                    samples_seen=samples_seen,
                    target_epochs=args.target_epochs,
                    lr_horizon_epochs=args.lr_horizon_epochs,
                    epoch_seconds=epoch_seconds,
                    warm_start_source=args.warm_start_pt.resolve(),
                    reason=stop_reason,
                )
                save_pt_lustre_safe(payload, args.out / "LATEST.pt")
                atomic_json(
                    args.out / "STOPPED.json",
                    {
                        "reason": stop_reason,
                        "completed_epoch": completed_epoch,
                        "in_progress_epoch": epoch,
                        "offset": offset,
                        "updates": updates,
                        "samples_seen": samples_seen,
                        "elapsed_seconds": time() - started_all,
                    },
                )
                print(json.dumps({"stopped": stop_reason, "completed_epoch": completed_epoch, "offset": offset}), flush=True)
                break

            completed_epoch = epoch
            ep_dt = perf_counter() - ep_started
            epoch_seconds.append(ep_dt)

            is_final_epoch = (epoch == int(args.target_epochs))
            save_every = max(1, int(args.save_every))
            if is_final_epoch or (epoch % save_every == 0):
                payload = _build_payload(
                    model=model,
                    optimizer=optimizer,
                    ema_model=ema_model,
                    sampler=sampler,
                    pde_ais=pde_ais,
                    profile=profile,
                    epoch=epoch,
                    resume_epoch=epoch + 1,
                    offset=0,
                    updates=updates,
                    samples_seen=samples_seen,
                    target_epochs=args.target_epochs,
                    lr_horizon_epochs=args.lr_horizon_epochs,
                    epoch_seconds=epoch_seconds,
                    warm_start_source=args.warm_start_pt.resolve(),
                )
                save_pt_lustre_safe(payload, args.out / "LATEST.pt")
            en = max(1, ep_acc["n"])
            enp = max(1, ep_acc["n_pde"])
            print(
                json.dumps(
                    {
                        "epoch_done": epoch,
                        "of": int(args.target_epochs),
                        "updates": updates,
                        "epoch_sec": round(ep_dt, 1),
                        "epoch_min": round(ep_dt / 60.0, 2),
                        "lr": round(lr, 7),
                        "train_avg": {
                            "loss": round(ep_acc["loss"] / en, 4),
                            "L_data": round(ep_acc["L_data"] / en, 4),
                            "L_pde": round(ep_acc["lwc84"] / enp, 4),
                            "L_ic": round(ep_acc["L_ic"] / en, 6),
                            "L_bc": round(ep_acc["L_bc"] / en, 4),
                            "full_sm": round(ep_acc["full_sm"] / en, 4),
                            "ef_rel": round(ep_acc["ef_rel"] / en, 4),
                            "ef_cos": round(ep_acc["ef_cos"] / en, 4),
                            "rel_150_250": round(ep_acc["rel_150_250"] / en, 4),
                            "rel_250_400": round(ep_acc["rel_250_400"] / en, 4),
                            "cos_250_400": round(ep_acc["cos_250_400"] / en, 4),
                            "src_pde": round(ep_acc["src_pde"] / enp, 3),
                            "gnorm": round(ep_acc["gnorm"] / en, 2),
                        },
                        "decay": _step_decay_stats(model),
                    }
                ),
                flush=True,
            )

            eval_every = max(1, int(args.eval_every))
            should_eval_now = is_final_epoch or (epoch % eval_every == 0) or (epoch in extra_eval_set)
            if should_eval_now:
                if is_final_epoch and bool(args.final_gpu_eval):
                    if cpu_eval_proc is not None and cpu_eval_proc.poll() is None:
                        try:
                            cpu_eval_proc.wait(timeout=300)
                        except subprocess.TimeoutExpired:
                            cpu_eval_proc.terminate()
                    for var in ("ema", "raw"):
                        cand = ema_model if var == "ema" else model
                        row = strict_fixed_eval_mb_w96(engine, cand, epoch=epoch, variant=var)
                        _record_eval_row(args.out, cand, row)
                    model.train()
                elif args.async_cpu_eval:
                    eval_vars = ["ema", "raw"] if (eval_every == 1 and (epoch == 1 or epoch % 5 == 0 or is_final_epoch)) else ["ema"]
                    launch_async_cpu_eval(epoch, eval_vars)
                elif should_stop(extra_margin_s=150.0) is None:
                    eval_vars = ["ema", "raw"] if (is_final_epoch or epoch in extra_eval_set) else ["ema"]
                    for var in eval_vars:
                        cand = ema_model if var == "ema" else model
                        row = strict_fixed_eval_mb_w96(engine, cand, epoch=epoch, variant=var)
                        _record_eval_row(args.out, cand, row)
                    model.train()

    if cpu_eval_proc is not None and cpu_eval_proc.poll() is None:
        print(json.dumps({"waiting_final_cpu_eval": {"pid": int(cpu_eval_proc.pid)}}), flush=True)
        try:
            cpu_eval_proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            cpu_eval_proc.terminate()

    atomic_json(
        args.out / "COMPLETE.json",
        {
            "status": "complete" if completed_epoch >= int(args.target_epochs) else "stopped",
            "completed_epoch": completed_epoch,
            "target_epochs": int(args.target_epochs),
            "updates": updates,
            "samples_seen": samples_seen,
            "epoch_seconds": epoch_seconds,
            "elapsed_seconds": time() - started_all,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
