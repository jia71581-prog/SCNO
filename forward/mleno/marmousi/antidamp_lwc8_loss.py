"""Anti-damping, recipe-balanced, energy-preserving + full-field smooth RelL2 + LWC8-4 PDE objective for W96 Unblind."""

from __future__ import annotations

import numpy as np
import torch

from macro_step_scno import ieee_product
from spatial_film_readout import save_pt_lustre_safe
try:
    from v5w_objective import training_loss
except ImportError:
    from train_macro_step_scno import training_loss
from unblind_w96_model import MacroStepSCNOW96FiLMUnblind


# Sharp fault Marmousi models D+E get 50.88% effective weight across 3,992 shots
ANTIDAMP_RECIPE_WEIGHTS = {
    "E": 2.8,
    "D": 2.5,
    "F": 1.1,
    "B": 0.9,
    "C": 0.8,
    "A": 0.7,
}

# Differential LR for warm-expanded W96 (already unblinded at W64 E70!)
W96_LR_MULTIPLIERS = {
    "medium_conditioning": 1.25,
    "readout": 1.00,
    "recurrent_gain": 0.85,
    "propagation": 0.70,
}

W96_LOSS_WEIGHTS = {
    "tail_override": 0.01,
    "full_smooth_rel_l2": 0.60,
    "spatial_projection": 0.10,
    "multipath_rel_l2": 0.25,
    "multipath_log_rms": 0.18,
    "surface_rel_l2": 0.20,
    "surface_corr": 0.15,
    "surface_log_rms": 0.22,
    "spatial_grad": 0.10,
    "lwc84_pde_max": 0.04,
}


def make_w96_param_groups(model: MacroStepSCNOW96FiLMUnblind, base_lr: float, weight_decay: float = 1e-4):
    """Build Stage-B AdamW groups with differential LRs and zero weight decay on gains/norms/biases."""
    model.set_stage("stage_b")
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    no_decay_exact = {"operator.step_decay", "operator.src_gain", "film_readout.step_gain"}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("medium_encoder.") or ".film." in name or ".decay_film." in name:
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
    for group in ("medium_conditioning", "readout", "recurrent_gain", "propagation"):
        mult = float(W96_LR_MULTIPLIERS[group])
        for is_no_decay in (False, True):
            params = buckets.get((group, is_no_decay))
            if not params:
                continue
            param_groups.append({
                "params": params,
                "name": f"{group}_nodecay" if is_no_decay else group,
                "base_group": group,
                "lr_multiplier": mult,
                "lr": float(base_lr * mult),
                "weight_decay": 0.0 if is_no_decay else float(weight_decay),
            })
    return param_groups


def _normalize_sample_weights(recipe_weights, batch_size: int, device) -> torch.Tensor:
    if recipe_weights is None:
        return torch.ones((batch_size,), device=device, dtype=torch.float32)
    sample = torch.as_tensor(recipe_weights, device=device, dtype=torch.float32)
    if sample.shape != (batch_size,):
        raise ValueError(f"Expected recipe_weights shape ({batch_size},), got {tuple(sample.shape)}")
    return sample / sample.mean().clamp_min(1e-12)


def weighted_latent_projection_loss(hidden, frames, weights, target, sample_weights: torch.Tensor):
    """Recipe-weighted spatial span supervision on 2x2 strided native grids."""
    macro = np.minimum(np.asarray(frames) // 50, 15)
    sample = sample_weights.to(device=target.device, dtype=torch.float32)
    sse = target.new_zeros(())
    energy = target.new_zeros(())
    for step, live in enumerate(hidden):
        rows = np.flatnonzero(macro == step)
        if not len(rows):
            continue
        label = target[:, rows, 1::2, ::2].float().flatten(2)
        fields = live[:, :, 1::2, ::2].float().flatten(2)
        time_weight = label.new_tensor(np.asarray(weights)[rows])
        with torch.no_grad():
            gram = fields @ fields.transpose(-1, -2)
            diagonal = gram.diagonal(dim1=-2, dim2=-1)
            ridge = (0.10 * diagonal.mean(dim=-1, keepdim=True)).clamp_min(1e-4)
            diagonal.add_(ridge)
            fit = torch.linalg.solve_ex(gram, fields @ label.transpose(-1, -2)).result.transpose(-1, -2)
            per_sample_energy = label.square().sum(dim=-1) @ time_weight
            energy = energy + (sample * per_sample_energy).sum()
        per_sample_sse = (fit @ fields - label).square().sum(dim=-1) @ time_weight
        sse = sse + (sample * per_sample_sse).sum()
    return sse / energy.clamp_min(1e-12)


def _smooth_rel_l2_window(sse_t, energy_t, full_energy, ids, weights, sample, lo: int, hi: int,
                          floor_fraction: float) -> torch.Tensor:
    mask = ((ids >= lo) & (ids < hi)).to(torch.float32)
    if not bool(mask.any()):
        return sse_t.new_zeros(())
    num = (sse_t * mask * weights).sum(dim=1)
    den = (energy_t * mask * weights).sum(dim=1).maximum(floor_fraction * full_energy).clamp_min(1e-12)
    ratio = num / den
    smooth_l2 = (ratio + 1e-6).sqrt() - 1e-3
    return (sample * smooth_l2).mean()


def _log_rms_energy_window(pred_e_t, true_e_t, full_true_e, ids, weights, sample, lo: int, hi: int,
                           floor_fraction: float) -> torch.Tensor:
    mask = ((ids >= lo) & (ids < hi)).to(torch.float32)
    if not bool(mask.any()):
        return pred_e_t.new_zeros(())
    e_pred = (pred_e_t * mask * weights).sum(dim=1)
    e_true = (true_e_t * mask * weights).sum(dim=1)
    e_floor = (floor_fraction * full_true_e).clamp_min(1e-12)
    log_rms_diff = 0.5 * (torch.log(e_pred + e_floor) - torch.log(e_true + e_floor))
    return (sample * log_rms_diff.square()).mean()


def _surface_receiver_window_losses(traces, measured, ids, weights, sample, lo: int, hi: int,
                                    floor_fraction: float):
    mask = ((ids >= lo) & (ids < hi)).to(torch.float32)
    if not bool(mask.any()):
        zero = traces.new_zeros(())
        return zero, zero, zero
    err_t = (traces - measured).square().sum(dim=-1)
    true_e_t = measured.square().sum(dim=-1)
    pred_e_t = traces.square().sum(dim=-1)
    full_e = (true_e_t * weights).sum(dim=1).clamp_min(1e-12)

    rel_l2 = _smooth_rel_l2_window(err_t, true_e_t, full_e, ids, weights, sample, lo, hi, floor_fraction)
    log_rms = _log_rms_energy_window(pred_e_t, true_e_t, full_e, ids, weights, sample, lo, hi, floor_fraction)

    dot_sum = ((traces * measured).sum(dim=-1) * mask * weights).sum(dim=1)
    pred_sum = (pred_e_t * mask * weights).sum(dim=1)
    true_sum = (true_e_t * mask * weights).sum(dim=1)
    e_floor = (floor_fraction * full_e).clamp_min(1e-12)
    active_gate = true_sum / (true_sum + 0.5 * e_floor)
    denom = ((pred_sum + 0.02 * e_floor) * (true_sum + 0.02 * e_floor)).sqrt().clamp_min(1e-12)
    corr = (dot_sum / denom).clamp(-1.0, 1.0)
    gate_w = sample * active_gate
    corr_loss = (gate_w * (1.0 - corr)).sum() / gate_w.sum().clamp_min(1e-6)
    return rel_l2, corr_loss, log_rms


def _spatial_grad_window_loss(prediction, target, ids, weights, sample, lo: int = 150, hi: int = 400,
                              floor_fraction: float = 0.005) -> torch.Tensor:
    sel = torch.nonzero((ids >= lo) & (ids < hi), as_tuple=False).flatten()
    if sel.numel() == 0:
        return prediction.new_zeros(())
    with torch.no_grad():
        t_full = target.float()
        full_gz = (t_full[:, :, 1:, :] - t_full[:, :, :-1, :]).square().sum(dim=(-1, -2))
        full_gx = (t_full[:, :, :, 1:] - t_full[:, :, :, :-1]).square().sum(dim=(-1, -2))
        full_grad_energy = ((full_gz + full_gx) * weights).sum(dim=1).clamp_min(1e-12)

    p_sub = prediction[:, sel].float()
    t_sub = target[:, sel].float()
    w_sub = weights[:, sel]
    dz_err = (p_sub[:, :, 1:, :] - p_sub[:, :, :-1, :]) - (t_sub[:, :, 1:, :] - t_sub[:, :, :-1, :])
    dx_err = (p_sub[:, :, :, 1:] - p_sub[:, :, :, :-1]) - (t_sub[:, :, :, 1:] - t_sub[:, :, :, :-1])
    sse_g = (dz_err.square().sum(dim=(-1, -2)) + dx_err.square().sum(dim=(-1, -2))) * w_sub
    dz_t = t_sub[:, :, 1:, :] - t_sub[:, :, :-1, :]
    dx_t = t_sub[:, :, :, 1:] - t_sub[:, :, :, :-1]
    eng_g = (dz_t.square().sum(dim=(-1, -2)) + dx_t.square().sum(dim=(-1, -2))) * w_sub
    num = sse_g.sum(dim=1)
    den = eng_g.sum(dim=1).maximum(floor_fraction * full_grad_energy).clamp_min(1e-12)
    smooth_l2 = (num / den + 1e-6).sqrt() - 1e-3
    return (sample * smooth_l2).mean()


def w96_antidamp_lwc8_loss(
    prediction,
    target,
    slots,
    weights,
    matrix,
    measured,
    *,
    epoch: int,
    recipe_weights,
    source_supervision,
    hidden=None,
    pde_loss=None,
    pde_weight: float = 0.0,
    loss_weights: dict[str, float] | None = None,
):
    """Strict pure-FP32 anti-damping + full smooth RelL2 + continuous LWC8-4 PDE objective."""
    cfg = dict(W96_LOSS_WEIGHTS)
    if loss_weights:
        cfg.update(loss_weights)

    total_loss, terms = training_loss(
        prediction,
        target,
        slots,
        weights,
        matrix,
        measured,
        epoch=epoch,
        recipe_weights=recipe_weights,
        source_supervision=source_supervision,
        tail_override=float(cfg["tail_override"]),
        v5w_formal=True,
    )

    batch_size = int(prediction.shape[0])
    ids = torch.as_tensor(slots, device=prediction.device)
    frame_weights = torch.as_tensor(weights, device=prediction.device, dtype=torch.float32)[None]
    sample = _normalize_sample_weights(recipe_weights, batch_size, prediction.device)

    # 1. Non-squared full-field smooth RelL2 (maintains strong O(1) gradient below 20%!)
    pred_f = prediction.float()
    targ_f = target.float()
    p_sse_t = (pred_f - targ_f).square().sum(dim=(-1, -2))
    p_true_e_t = targ_f.square().sum(dim=(-1, -2))
    p_pred_e_t = pred_f.square().sum(dim=(-1, -2))
    p_full_e = (p_true_e_t * frame_weights).sum(dim=1).clamp_min(1e-12)

    full_num = (p_sse_t * frame_weights).sum(dim=1)
    full_smooth = ((full_num / p_full_e) + 1e-6).sqrt() - 1e-3
    full_smooth_loss = (sample * full_smooth).mean()
    terms["full_smooth_rel_l2"] = full_smooth_loss
    total_loss = total_loss + float(cfg["full_smooth_rel_l2"]) * full_smooth_loss

    # 2. Recipe-weighted latent spatial span projection
    sp_w = float(cfg["spatial_projection"])
    if hidden is not None and sp_w > 0.0:
        spatial = weighted_latent_projection_loss(
            hidden,
            slots.detach().cpu().numpy() if torch.is_tensor(slots) else np.asarray(slots),
            weights.detach().cpu().numpy() if torch.is_tensor(weights) else np.asarray(weights),
            target,
            sample,
        )
        total_loss = total_loss + sp_w * spatial
        terms["spatial_projection"] = spatial

    # 3. Full-field multipath smooth RelL2 + symmetric anti-damping log-RMS energy (150-250 & 250-400)
    p_rel_list, p_log_list = [], []
    for lo, hi, flr in ((150, 250, 0.005), (250, 400, 0.003)):
        r_val = _smooth_rel_l2_window(p_sse_t, p_true_e_t, p_full_e, ids, frame_weights, sample, lo, hi, flr)
        e_val = _log_rms_energy_window(p_pred_e_t, p_true_e_t, p_full_e, ids, frame_weights, sample, lo, hi, flr)
        terms[f"multipath_rel_{lo}_{hi}"] = r_val
        terms[f"multipath_log_rms_{lo}_{hi}"] = e_val
        p_rel_list.append(r_val)
        p_log_list.append(e_val)
    p_rel_mean = torch.stack(p_rel_list).mean()
    p_log_mean = torch.stack(p_log_list).mean()
    terms["multipath_rel_mean"] = p_rel_mean
    terms["multipath_log_rms_mean"] = p_log_mean
    total_loss = total_loss + float(cfg["multipath_rel_l2"]) * p_rel_mean + float(cfg["multipath_log_rms"]) * p_log_mean

    # 4. Surface receiver (b5) split multipath RelL2 + gated correlation + anti-damping log-RMS energy
    traces = ieee_product(pred_f[:, :, :4].flatten(2), matrix.float())
    measured_t = measured.to(device=traces.device, dtype=traces.dtype)
    if measured_t.ndim == 2:
        measured_t = measured_t.unsqueeze(0).expand(traces.shape[0], -1, -1)

    b_rel_list, b_corr_list, b_log_list = [], [], []
    for lo, hi, flr in ((150, 250, 0.003), (250, 400, 0.003)):
        br, bc, bl = _surface_receiver_window_losses(
            traces, measured_t, ids, frame_weights, sample, lo, hi, flr
        )
        terms[f"b5_rel_{lo}_{hi}"] = br
        terms[f"b5_corr_{lo}_{hi}"] = bc
        terms[f"b5_log_rms_{lo}_{hi}"] = bl
        b_rel_list.append(br)
        b_corr_list.append(bc)
        b_log_list.append(bl)
    b_rel_mean = torch.stack(b_rel_list).mean()
    b_corr_mean = torch.stack(b_corr_list).mean()
    b_log_mean = torch.stack(b_log_list).mean()
    terms["b5_rel_mean"] = b_rel_mean
    terms["b5_corr_mean"] = b_corr_mean
    terms["b5_log_rms_mean"] = b_log_mean
    total_loss = (
        total_loss
        + float(cfg["surface_rel_l2"]) * b_rel_mean
        + float(cfg["surface_corr"]) * b_corr_mean
        + float(cfg["surface_log_rms"]) * b_log_mean
    )

    # 5. Multipath spatial wavefront gradient sharpness
    sg_w = float(cfg["spatial_grad"])
    if sg_w > 0.0:
        sg = _spatial_grad_window_loss(prediction, target, ids, frame_weights, sample, 150, 400, 0.005)
        terms["spatial_grad_150_400"] = sg
        total_loss = total_loss + sg_w * sg

    # 6. Parallel continuous-time pure standard LWC8-4 ST-AIS PDE constraint (ZERO time-marching!)
    if pde_loss is not None and float(pde_weight) > 0.0:
        terms["lwc84_pde"] = pde_loss
        total_loss = total_loss + float(pde_weight) * pde_loss

    return total_loss, terms


__all__ = [
    "ANTIDAMP_RECIPE_WEIGHTS",
    "W96_LOSS_WEIGHTS",
    "W96_LR_MULTIPLIERS",
    "make_w96_param_groups",
    "save_pt_lustre_safe",
    "w96_antidamp_lwc8_loss",
    "weighted_latent_projection_loss",
]
