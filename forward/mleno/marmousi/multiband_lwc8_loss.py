"""Multi-Band + Every-Frame Equalized Phase/Envelope + Continuous LWC8-4 PDE Objective for 3,992-Shot Pretraining.

Tier-1 Every-Frame Upgrade:
  1. Per-frame scale-invariant Smooth RelL2 + Per-frame Phase Cosine (1 - cos) + Per-frame Log-RMS energy
     across EVERY active sampled frame t in [1..800] (guarantees early, multipath, post-multipath, AND late frames
     all receive balanced O(1) gradients regardless of 10^-6 amplitude decay!).
  2. Spatial wave-packet envelope loss (5x5 pooled local RMS) on late windows (250-400, 400-600, 600-801)
     to pull late reflections into exact arrival time & energy even when high-frequency phase is misaligned.
  3. Full-801-frame 4-band frequency-domain + late-window (250-400, 400-600, 600-801) receiver (b5) cosine & RelL2
     computed directly from RAM-cached b5_801 (ZERO extra disk I/O).
  4. Differential LR group with 2.0x multiplier & 0.0 WD for per-step decay residuals (trunk_step_decay_delta,
     band_expert.step_decay_delta) so late macro-steps (5..15) immediately un-damp.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from antidamp_lwc8_loss import (
    ANTIDAMP_RECIPE_WEIGHTS,
    W96_LOSS_WEIGHTS,
    _normalize_sample_weights,
    w96_antidamp_lwc8_loss,
)
from multiband_w96_model import MultiBandMacroStepSCNOW96, MultiBandMacroStepState

BAND_LOSS_WEIGHTS = (0.25, 1.00, 1.00, 0.35)

MB_LR_MULTIPLIERS = {
    "step_decay_delta": 2.00,
    "band_expert": 1.40,
    "medium_conditioning": 1.05,
    "readout": 0.90,
    "recurrent_gain": 0.80,
    "propagation": 0.65,
}

MB_LOSS_WEIGHTS = {
    **W96_LOSS_WEIGHTS,
    # Disable redundant 16-step 96x96 Gram ridge solve & hidden retention (~35 ms/shot + ~8 GiB VRAM saved!)
    "spatial_projection": 0.0,
    # v2.1 Gradient-Audited Fix: disable phase-blind amplitude pumpers (every_frame_log_rms & late_envelope_rel_l2)
    # that drove d(cos 4-6)=-0.50 & d(rel 4-6)=+2.25; keep phase-aligned RelL2 + Cosine + Forced LWC8-4!
    "b5_801_band_spectral": 0.35,
    "b5_801_full_smooth": 0.20,
    "b5_801_late_windows": 0.22,
    "every_frame_rel_l2": 0.28,
    "every_frame_cos": 0.26,
    "every_frame_log_rms": 0.0,
    "late_window_cos": 0.28,
    "late_window_rel_l2": 0.28,
    "late_envelope_rel_l2": 0.0,
    "lwc84_pde_max": 0.015,
    "lwc84_band_pde_ratio": 0.25,
}


def make_mb_w96_param_groups(model: MultiBandMacroStepSCNOW96, base_lr: float, weight_decay: float = 1e-4):
    """Build differential-LR AdamW parameter groups for MultiBandMacroStepSCNOW96 (zero WD on norms/biases/gains)."""
    model.set_stage("stage_b")
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    no_decay_exact = {
        "operator.step_decay",
        "operator.src_gain",
        "film_readout.step_gain",
        "band_expert.step_decay",
        "band_expert.step_gain",
        "trunk_step_decay_delta",
        "band_expert.step_decay_delta",
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name in ("trunk_step_decay_delta", "band_expert.step_decay_delta"):
            group = "step_decay_delta"
        elif name.startswith("band_expert."):
            group = "band_expert"
        elif name.startswith("medium_encoder.") or ".film." in name or ".decay_film." in name:
            group = "medium_conditioning"
        elif (
            name.startswith("film_readout.")
            or name in ("macro_readout_delta", "macro_prev_readout_delta")
            or name.startswith(("operator.coefficients.", "operator.src_in.", "operator.fb_in."))
            or name == "operator.src_gain"
        ):
            group = "readout"
        elif name == "operator.step_decay" or name.endswith(".mix.weight"):
            group = "recurrent_gain"
        else:
            group = "propagation"

        is_no_decay = (
            (name in no_decay_exact)
            or name.endswith(".bias")
            or ("norm" in name)
            or (parameter.ndim <= 1)
        )
        buckets.setdefault((group, is_no_decay), []).append(parameter)

    param_groups = []
    for group in ("step_decay_delta", "band_expert", "medium_conditioning", "readout", "recurrent_gain", "propagation"):
        mult = float(MB_LR_MULTIPLIERS[group])
        for is_no_decay in (False, True):
            params = buckets.get((group, is_no_decay))
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "name": f"{group}_nodecay" if is_no_decay else group,
                    "base_group": group,
                    "lr_multiplier": mult,
                    "lr": float(base_lr * mult),
                    "weight_decay": 0.0 if is_no_decay else float(weight_decay),
                }
            )
    return param_groups


def _rfft_band_energy(re: torch.Tensor, im: torch.Tensor, freq_weights: torch.Tensor) -> torch.Tensor:
    return ((re.square() + im.square()) * freq_weights[:, None]).sum(dim=(-1, -2))


def every_frame_and_late_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    slots,
    sample_weights: torch.Tensor,
    *,
    need_log_rms: bool = False,
    need_envelope: bool = False,
    max_frame: int = 801,
) -> dict[str, torch.Tensor]:
    """Scale-invariant per-frame RelL2, Cosine, Log-RMS across EVERY active frame + Late Window Cosine & Envelope."""
    pred_f = prediction.float()  # [B, T, H, W]
    targ_f = target.float()
    ids = torch.as_tensor(slots, device=pred_f.device, dtype=torch.long).flatten()
    sw = sample_weights.to(device=pred_f.device, dtype=torch.float32)  # [B]

    # Per-frame spatial energies [B, T]
    sse_bt = (pred_f - targ_f).square().sum(dim=(-1, -2))
    pe_bt = pred_f.square().sum(dim=(-1, -2))
    re_bt = targ_f.square().sum(dim=(-1, -2))
    dot_bt = (pred_f * targ_f).sum(dim=(-1, -2))

    # Safe near-zero onset guard (1e-4 floor / 2e-5 gate): prevents near-zero frames like frame 18 (re=2e-5)
    # from triggering ef_rel=6.3 / gnorm=68 spikes while keeping all real wave frames 25..800 well-normalized!
    shot_max_e = re_bt.amax(dim=1, keepdim=True).clamp_min(1e-12)  # [B, 1]
    tiny_floor = 1e-4 * shot_max_e  # [B, 1]
    nonzero_mask = (ids > 0).to(torch.float32)[None, :]  # [1, T]
    active_gate = nonzero_mask * (re_bt / (re_bt + 2e-5 * shot_max_e))  # [B, T]

    # 1. Per-frame equalized Smooth RelL2 (every active frame 1..800 has O(1) scale-invariant gradient!)
    denom_bt = re_bt.maximum(tiny_floor).clamp_min(1e-20)
    frame_rel = (sse_bt / denom_bt + 1e-6).sqrt() - 1e-3  # [B, T]
    gate_sum = active_gate.sum(dim=1).clamp_min(1e-6)
    ef_rel = (sw * ((active_gate * frame_rel).sum(dim=1) / gate_sum)).mean()

    # 2. Per-frame Cosine alignment (1 - cos): shrinking pred -> 0 CANNOT reduce this!
    eps_bt = 0.01 * denom_bt
    cos_denom = ((pe_bt + eps_bt) * (re_bt + eps_bt)).sqrt().clamp_min(1e-20)
    frame_cos_loss = 1.0 - (dot_bt / cos_denom).clamp(-1.0, 1.0)
    ef_cos = (sw * ((active_gate * frame_cos_loss).sum(dim=1) / gate_sum)).mean()

    # 3. Per-frame Log-RMS amplitude preservation (detached diagnostic when disabled)
    if need_log_rms:
        log_rms_bt = 0.5 * (torch.log(pe_bt + eps_bt) - torch.log(re_bt + eps_bt))
        ef_logrms = (sw * ((active_gate * log_rms_bt.square()).sum(dim=1) / gate_sum)).mean()
    else:
        with torch.no_grad():
            log_rms_bt = 0.5 * (torch.log(pe_bt + eps_bt) - torch.log(re_bt + eps_bt))
            ef_logrms = (sw * ((active_gate * log_rms_bt.square()).sum(dim=1) / gate_sum)).mean()

    # 4. Dedicated Late Windows (250-400, 400-600, 600-801): low-floor RelL2 + Cosine (+ optional Envelope)
    late_rel_parts, late_cos_parts, late_env_parts = [], [], []
    out_terms: dict[str, torch.Tensor] = {
        "every_frame_rel_l2": ef_rel,
        "every_frame_cos": ef_cos,
        "every_frame_log_rms": ef_logrms,
    }
    if int(max_frame) <= 401:
        win_specs = (
            ("150_250", 150, 250, 5e-4),
            ("250_400", 250, 401, 2e-4),
        )
        w_late = [0.35, 0.65]
        zero_const = pred_f.new_zeros(())
        for unused in ("400_600", "600_801"):
            out_terms[f"late_rel_{unused}"] = zero_const
            out_terms[f"late_cos_{unused}"] = zero_const
            out_terms[f"late_env_{unused}"] = zero_const
    else:
        win_specs = (
            ("250_400", 250, 400, 2e-4),
            ("400_600", 400, 600, 1e-5),
            ("600_801", 600, 801, 1e-7),
        )
        w_late = [0.50, 0.35, 0.15]

    for name, lo, hi, flr in win_specs:
        sel = torch.nonzero((ids >= lo) & (ids < hi), as_tuple=False).flatten()
        if sel.numel() == 0:
            zero = pred_f.new_zeros(())
            out_terms[f"late_rel_{name}"] = zero
            out_terms[f"late_cos_{name}"] = zero
            out_terms[f"late_env_{name}"] = zero
            continue
        w_sse = sse_bt[:, sel].sum(dim=1)
        w_pe = pe_bt[:, sel].sum(dim=1)
        w_re = re_bt[:, sel].sum(dim=1)
        w_dot = dot_bt[:, sel].sum(dim=1)
        w_floor = (flr * shot_max_e[:, 0]).clamp_min(1e-18)
        w_gate = w_re / (w_re + 0.05 * w_floor)
        w_norm = (sw * w_gate).sum().clamp_min(1e-6)

        w_rel = ((w_sse / w_re.maximum(w_floor)) + 1e-6).sqrt() - 1e-3
        l_rel = (sw * w_gate * w_rel).sum() / w_norm

        w_cos = (w_dot / ((w_pe + 0.01 * w_floor) * (w_re + 0.01 * w_floor)).sqrt().clamp_min(1e-20)).clamp(-1.0, 1.0)
        l_cos = (sw * w_gate * (1.0 - w_cos)).sum() / w_norm

        if need_envelope:
            b_sz, n_s, h, w = pred_f[:, sel].shape
            p_sq = F.avg_pool2d(pred_f[:, sel].reshape(b_sz * n_s, 1, h, w).square(), kernel_size=5, stride=2, padding=2)
            t_sq = F.avg_pool2d(targ_f[:, sel].reshape(b_sz * n_s, 1, h, w).square(), kernel_size=5, stride=2, padding=2)
            env_eps = (1e-6 * w_floor.view(b_sz, 1, 1, 1)).expand(b_sz, n_s, 1, 1).reshape(b_sz * n_s, 1, 1, 1)
            p_env = (p_sq + env_eps).sqrt().reshape(b_sz, n_s, -1)
            t_env = (t_sq + env_eps).sqrt().reshape(b_sz, n_s, -1)
            env_sse = (p_env - t_env).square().sum(dim=(-1, -2))
            env_re = t_env.square().sum(dim=(-1, -2)).maximum(1e-6 * w_floor)
            l_env = (sw * w_gate * (((env_sse / env_re) + 1e-6).sqrt() - 1e-3)).sum() / w_norm
        else:
            l_env = pred_f.new_zeros(())

        out_terms[f"late_rel_{name}"] = l_rel
        out_terms[f"late_cos_{name}"] = l_cos
        out_terms[f"late_env_{name}"] = l_env
        late_rel_parts.append(l_rel)
        late_cos_parts.append(l_cos)
        late_env_parts.append(l_env)

    w_late = w_late[: len(late_rel_parts)]
    w_sum = sum(w_late) if w_late else 1.0
    out_terms["late_window_rel_l2"] = (
        sum(wi * v for wi, v in zip(w_late, late_rel_parts)) / w_sum if late_rel_parts else pred_f.new_zeros(())
    )
    out_terms["late_window_cos"] = (
        sum(wi * v for wi, v in zip(w_late, late_cos_parts)) / w_sum if late_cos_parts else pred_f.new_zeros(())
    )
    out_terms["late_envelope_rel_l2"] = (
        sum(wi * v for wi, v in zip(w_late, late_env_parts)) / w_sum if late_env_parts else pred_f.new_zeros(())
    )
    return out_terms


def multiband_b5_801_loss(
    model: MultiBandMacroStepSCNOW96,
    state: MultiBandMacroStepState,
    obs_matrix: torch.Tensor,
    b5_true_801: torch.Tensor,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Exact ALL-801-frame 4-band frequency-domain + full-time + late-window (250-801) receiver loss."""
    spec_re, spec_im, b5_total = model.observe_b5_full_801(state, obs_matrix)  # [B, 4, N_f, 201], [B, N_t, 201]
    n_frames = int(b5_total.shape[1])
    true_f = b5_true_801[:, :n_frames].to(device=b5_total.device, dtype=torch.float32)

    true_spec = torch.fft.rfft(true_f, dim=1, norm="ortho")
    true_re, true_im = true_spec.real, true_spec.imag

    fw = torch.full((true_re.shape[1],), 2.0, device=true_re.device, dtype=torch.float32)
    fw[0] = 1.0
    full_spec_e = _rfft_band_energy(true_re, true_im, fw).clamp_min(1e-12)

    band_losses = []
    for b in range(4):
        w_b = model.band_windows[b].float()[:, None]
        t_re_b = true_re * w_b
        t_im_b = true_im * w_b
        err_e = _rfft_band_energy(spec_re[:, b] - t_re_b, spec_im[:, b] - t_im_b, fw)
        ref_e = _rfft_band_energy(t_re_b, t_im_b, fw).maximum(1e-4 * full_spec_e).clamp_min(1e-12)
        smooth_rel = (err_e / ref_e + 1e-6).sqrt() - 1e-3
        band_losses.append((sample_weights * smooth_rel).mean())

    w_sum = float(sum(BAND_LOSS_WEIGHTS))
    band_weighted = sum(w * l for w, l in zip(BAND_LOSS_WEIGHTS, band_losses, strict=True)) / w_sum

    # Full-801-frame synthesized receiver smooth RelL2
    full_err = (b5_total - true_f).square().sum(dim=(-1, -2))
    full_ref = true_f.square().sum(dim=(-1, -2)).clamp_min(1e-12)
    b5_801_full = (sample_weights * ((full_err / full_ref + 1e-6).sqrt() - 1e-3)).mean()

    # Exact ALL-FRAME late-window receiver RelL2 + Cosine (0-2s focuses on 150-250 & 250-400; 0-4s on 250-801)
    late_b5_parts = []
    b5_win_specs = (
        (
            (150, 250, 5e-4, 0.40, 0.50, 0.50),
            (250, 401, 2e-4, 0.60, 0.55, 0.45),
        )
        if n_frames <= 401
        else (
            (250, 400, 2e-4, 0.65, 0.50, 0.50),
            (400, 600, 1e-5, 0.25, 0.75, 0.25),
            (600, 801, 1e-7, 0.10, 0.75, 0.25),
        )
    )
    for lo, hi, flr, wt, rel_w, cos_w in b5_win_specs:
        p_w = b5_total[:, lo:hi]
        t_w = true_f[:, lo:hi]
        w_sse = (p_w - t_w).square().sum(dim=(-1, -2))
        w_pe = p_w.square().sum(dim=(-1, -2))
        w_re = t_w.square().sum(dim=(-1, -2))
        w_dot = (p_w * t_w).sum(dim=(-1, -2))
        w_flr = (flr * full_ref).clamp_min(1e-18)
        w_gate = w_re / (w_re + 0.05 * w_flr)
        w_norm = (sample_weights * w_gate).sum().clamp_min(1e-6)
        rel_l = (sample_weights * w_gate * (((w_sse / w_re.maximum(w_flr)) + 1e-6).sqrt() - 1e-3)).sum() / w_norm
        cos_v = (w_dot / ((w_pe + 0.01 * w_flr) * (w_re + 0.01 * w_flr)).sqrt().clamp_min(1e-20)).clamp(-1.0, 1.0)
        cos_l = (sample_weights * w_gate * (1.0 - cos_v)).sum() / w_norm
        late_b5_parts.append(wt * (rel_w * rel_l + cos_w * cos_l))
    b5_801_late = sum(late_b5_parts)
    return band_weighted, b5_801_full, b5_801_late, band_losses


def multiband_w96_full_loss(
    model: MultiBandMacroStepSCNOW96,
    state: MultiBandMacroStepState,
    prediction_64: torch.Tensor,
    target_64: torch.Tensor,
    slots,
    weights,
    matrix: torch.Tensor,
    measured_64: torch.Tensor,
    b5_true_801: torch.Tensor,
    *,
    epoch: int,
    recipe_weights,
    source_supervision,
    hidden=None,
    pde_loss=None,
    pde_weight: float = 0.0,
    loss_weights: dict[str, float] | None = None,
):
    """Combined 64-frame full-grid + every-frame phase/envelope + 801-frame 4-band & late b5 + LWC8-4 PDE loss."""
    cfg = dict(MB_LOSS_WEIGHTS)
    if loss_weights:
        cfg.update(loss_weights)

    total_loss, terms = w96_antidamp_lwc8_loss(
        prediction_64,
        target_64,
        slots,
        weights,
        matrix,
        measured_64,
        epoch=epoch,
        recipe_weights=recipe_weights,
        source_supervision=source_supervision,
        hidden=hidden,
        pde_loss=pde_loss,
        pde_weight=pde_weight,
        loss_weights=cfg,
    )

    sample = _normalize_sample_weights(recipe_weights, int(prediction_64.shape[0]), prediction_64.device)

    # 1. Every-frame scale-invariant RelL2 + Cosine + Log-RMS + Late Window Cosine & Spatial Envelope
    ef_terms = every_frame_and_late_losses(
        prediction_64,
        target_64,
        slots,
        sample,
        need_log_rms=float(cfg["every_frame_log_rms"]) > 0.0,
        need_envelope=float(cfg["late_envelope_rel_l2"]) > 0.0,
        max_frame=int(getattr(model, "active_frames", 801)),
    )
    terms.update(ef_terms)
    total_loss = (
        total_loss
        + float(cfg["every_frame_rel_l2"]) * ef_terms["every_frame_rel_l2"]
        + float(cfg["every_frame_cos"]) * ef_terms["every_frame_cos"]
        + float(cfg["late_window_rel_l2"]) * ef_terms["late_window_rel_l2"]
        + float(cfg["late_window_cos"]) * ef_terms["late_window_cos"]
    )
    if float(cfg["every_frame_log_rms"]) > 0.0:
        total_loss = total_loss + float(cfg["every_frame_log_rms"]) * ef_terms["every_frame_log_rms"]
    if float(cfg["late_envelope_rel_l2"]) > 0.0:
        total_loss = total_loss + float(cfg["late_envelope_rel_l2"]) * ef_terms["late_envelope_rel_l2"]

    # 2. All-801-frame 4-band spectral + full + late-window receiver supervision
    band_spec, b5_801_full, b5_801_late, per_band = multiband_b5_801_loss(
        model, state, matrix, b5_true_801, sample
    )
    terms["b5_801_band_spectral"] = band_spec
    terms["b5_801_full_smooth"] = b5_801_full
    terms["b5_801_late_windows"] = b5_801_late
    for i, bl in enumerate(per_band):
        terms[f"b5_band{i}"] = bl

    total_loss = (
        total_loss
        + float(cfg["b5_801_band_spectral"]) * band_spec
        + float(cfg["b5_801_full_smooth"]) * b5_801_full
        + float(cfg["b5_801_late_windows"]) * b5_801_late
    )
    return total_loss, terms


_BC_MASK_CACHE: dict[tuple[int, int, int, str], torch.Tensor] = {}


def _get_bc_mask(h: int, w: int, cpml_cells: int, device: torch.device) -> torch.Tensor:
    key = (int(h), int(w), int(cpml_cells), str(device))
    mask = _BC_MASK_CACHE.get(key)
    if mask is None:
        c = int(cpml_cells)
        mask = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
        mask[:, :, -c:, :] = 1.0
        mask[:, :, :, :c] = 1.0
        mask[:, :, :, -c:] = 1.0
        _BC_MASK_CACHE[key] = mask
    return mask


def clean_4term_physics_loss(
    model: MultiBandMacroStepSCNOW96,
    state: MultiBandMacroStepState,
    prediction_64: torch.Tensor,
    target_64: torch.Tensor,
    slots,
    weights,
    matrix: torch.Tensor,
    b5_true_full: torch.Tensor | None,
    *,
    recipe_weights,
    pde_loss=None,
    pde_weight: float = 0.0,
    bc_weight: float = 0.10,
    ic_weight: float = 1.0,
    reg_weight: float = 0.25,
    cpml_cells: int = 20,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clean Physics-Informed loss with pure full-wavefield data loss + PDE + IC + BC + 1 time-equalization reg:
      L = L_data + lambda_pde * L_pde + lambda_ic * L_ic + lambda_bc * L_bc + lambda_reg * R_time_eq

    Zero GPU->CPU synchronizations inside the loss!
    """
    p = prediction_64.float()
    t = target_64.float()
    bsz, _, h, w = p.shape
    ids = torch.as_tensor(slots, device=p.device, dtype=torch.long).flatten()
    fw = torch.as_tensor(weights, device=p.device, dtype=torch.float32)[None]
    sw = _normalize_sample_weights(recipe_weights, bsz, p.device)

    diff = p - t
    sse_bt = diff.square().sum(dim=(-1, -2))
    pe_bt = p.square().sum(dim=(-1, -2))
    re_bt = t.square().sum(dim=(-1, -2))
    dot_bt = (p * t).sum(dim=(-1, -2))

    # 1. L_data: PURE full-wavefield 0-2.0 s smooth RelL2
    full_num = (sse_bt * fw).sum(dim=1)
    full_den = (re_bt * fw).sum(dim=1).clamp_min(1e-12)
    l_data = (sw * (((full_num / full_den) + 1e-6).sqrt() - 1e-3)).mean()

    # 2. L_pde: gradient-calibrated forced LWC8-4 ST-AIS residual
    l_pde = pde_loss if (pde_loss is not None and float(pde_weight) > 0.0) else p.new_zeros(())

    # 3. L_ic: exact t=0 initial condition residual (0.0 via hard causal seal, smooth sqrt guard avoids 0*inf=NaN!)
    sel0_f = (ids == 0).to(torch.float32)  # [T]
    ic_mse = ((pe_bt.mean(dim=0) / float(h * w)) * sel0_f).sum().div(sel0_f.sum().clamp_min(1.0))
    l_ic = (ic_mse + 1e-12).sqrt() - 1e-6

    # 4. L_bc: z=0 free surface (exact 0.0 via hard seal) + cached left/right/bottom absorbing boundary strip RelL2
    l_bc_top = (p[:, :, 0, :].square().mean() + 1e-12).sqrt() - 1e-6
    bc_mask = _get_bc_mask(h, w, cpml_cells, p.device)
    bc_sse = ((diff * bc_mask).square().sum(dim=(-1, -2)) * fw).sum(dim=1)
    bc_re = ((t * bc_mask).square().sum(dim=(-1, -2)) * fw).sum(dim=1).maximum(1e-4 * full_den).clamp_min(1e-12)
    l_bc_abs = (sw * (((bc_sse / bc_re) + 1e-6).sqrt() - 1e-3)).mean()
    l_bc = l_bc_top + l_bc_abs

    # 5. Single time-equalized per-frame RelL2 regularizer (counteracts geometric-spreading energy decay)
    shot_max_e = re_bt.amax(dim=1, keepdim=True).clamp_min(1e-12)
    tiny_floor = 1e-4 * shot_max_e
    active_gate = (ids > 0).to(torch.float32)[None, :] * (re_bt / (re_bt + 2e-5 * shot_max_e))
    gate_sum = active_gate.sum(dim=1).clamp_min(1e-6)
    frame_rel = (sse_bt / re_bt.maximum(tiny_floor).clamp_min(1e-20) + 1e-6).sqrt() - 1e-3
    l_reg = (sw * ((active_gate * frame_rel).sum(dim=1) / gate_sum)).mean()

    total = (
        l_data
        + float(pde_weight) * l_pde
        + float(ic_weight) * l_ic
        + float(bc_weight) * l_bc
        + float(reg_weight) * l_reg
    )

    # Detached diagnostics only (pure GPU mask math, ZERO GPU->CPU syncs!)
    with torch.no_grad():
        eps_bt = 0.01 * re_bt.maximum(tiny_floor).clamp_min(1e-20)
        ef_cos_diag = (sw * ((active_gate * (1.0 - (dot_bt / ((pe_bt + eps_bt) * (re_bt + eps_bt)).sqrt().clamp_min(1e-20)).clamp(-1.0, 1.0))).sum(dim=1) / gate_sum)).mean()
        win_rels, win_coss = {}, {}
        for name, lo, hi, flr in (("150_250", 150, 250, 5e-4), ("250_400", 250, 401, 2e-4)):
            m_f = ((ids >= lo) & (ids < hi)).to(torch.float32)[None, :]
            has_w = (m_f.sum() > 0).to(torch.float32)
            w_sse = (sse_bt * m_f).sum(dim=1)
            w_pe = (pe_bt * m_f).sum(dim=1)
            w_re = (re_bt * m_f).sum(dim=1)
            w_dot = (dot_bt * m_f).sum(dim=1)
            w_floor = (flr * shot_max_e[:, 0]).clamp_min(1e-18)
            w_gate = w_re / (w_re + 0.05 * w_floor)
            w_norm = (sw * w_gate).sum().clamp_min(1e-6)
            win_rels[name] = has_w * ((sw * w_gate * (((w_sse / w_re.maximum(w_floor)) + 1e-6).sqrt() - 1e-3)).sum() / w_norm)
            w_cos = (w_dot / ((w_pe + 0.01 * w_floor) * (w_re + 0.01 * w_floor)).sqrt().clamp_min(1e-20)).clamp(-1.0, 1.0)
            win_coss[name] = has_w * ((sw * w_gate * (1.0 - w_cos)).sum() / w_norm)

    terms = {
        "L_data": l_data,
        "L_pde": l_pde,
        "L_ic": l_ic,
        "L_bc": l_bc,
        "L_reg": l_reg,
        "full_smooth_rel_l2": l_data,
        "every_frame_rel_l2": l_reg,
        "every_frame_cos": ef_cos_diag,
        "late_rel_150_250": win_rels["150_250"],
        "late_rel_250_400": win_rels["250_400"],
        "late_cos_150_250": win_coss["150_250"],
        "late_cos_250_400": win_coss["250_400"],
    }
    return total, terms


__all__ = [
    "ANTIDAMP_RECIPE_WEIGHTS",
    "BAND_LOSS_WEIGHTS",
    "MB_LOSS_WEIGHTS",
    "MB_LR_MULTIPLIERS",
    "clean_4term_physics_loss",
    "every_frame_and_late_losses",
    "make_mb_w96_param_groups",
    "multiband_b5_801_loss",
    "multiband_w96_full_loss",
]
