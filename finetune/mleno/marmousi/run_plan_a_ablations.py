"""Plan-A Strict IEEE FP32 Ablation Suite on NVIDIA A800 (0-2.0 s, 76-shot Marmousi + Shot-19 FT)."""
from __future__ import annotations

import json
from argparse import ArgumentParser
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


def _log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def _pool_init():
    return {
        "full": [0.0, 0.0],
        "w0_150": [0.0, 0.0],
        "w150_250": [0.0, 0.0],
        "w250_400": [0.0, 0.0],
        "w250_400_dot_pe": [0.0, 0.0],
        "b5_full": [0.0, 0.0],
        "b5_150_250": [0.0, 0.0],
        "b5_250_400": [0.0, 0.0],
        "b5_250_400_dot_pe": [0.0, 0.0],
        "bands": [[0.0, 0.0] for _ in range(4)],
    }


def _accum_pool(pool: dict, p_pred: torch.Tensor, p_ref: torch.Tensor, b5_pred: torch.Tensor, b5_ref: torch.Tensor, win4: torch.Tensor):
    p = p_pred.to(torch.float64)
    r = p_ref.to(torch.float64)
    bp = b5_pred.to(torch.float64)
    br = b5_ref.to(torch.float64)

    for k, a, b in (
        ("full", p, r),
        ("w0_150", p[:150], r[:150]),
        ("w150_250", p[150:250], r[150:250]),
        ("w250_400", p[250:401], r[250:401]),
        ("b5_full", bp, br),
        ("b5_150_250", bp[150:250], br[150:250]),
        ("b5_250_400", bp[250:401], br[250:401]),
    ):
        d = a - b
        pool[k][0] += float((d * d).sum().item())
        pool[k][1] += float((b * b).sum().item())

    pool["w250_400_dot_pe"][0] += float((p[250:401] * r[250:401]).sum().item())
    pool["w250_400_dot_pe"][1] += float((p[250:401] * p[250:401]).sum().item())
    pool["b5_250_400_dot_pe"][0] += float((bp[250:401] * br[250:401]).sum().item())
    pool["b5_250_400_dot_pe"][1] += float((bp[250:401] * bp[250:401]).sum().item())

    # Exact 4-band Parseval-consistent frequency decomposition over 401 frames
    pf = torch.fft.rfft(p, dim=0, norm="ortho")
    rf = torch.fft.rfft(r, dim=0, norm="ortho")
    df = pf - rf
    # Squared amplitude per frequency bin summed over (H, W)
    d2 = (df.real * df.real + df.imag * df.imag).sum(dim=(1, 2))  # [201]
    r2 = (rf.real * rf.real + rf.imag * rf.imag).sum(dim=(1, 2))  # [201]
    # Multiply by w_b^2 (matches irfft(w_b * rfft(x)) L2 norm by Parseval!)
    w2 = win4 * win4  # [4, 201]
    # Note: rfft bins 1..N//2-1 appear twice in full spectrum; Wait: exact irfft Parseval uses weights [1, 2, ..., 2, 1] for even N, [1, 2, ..., 2] for odd N=401!
    mult = torch.full_like(d2, 2.0)
    mult[0] = 1.0
    for bi in range(4):
        pool["bands"][bi][0] += float((w2[bi] * mult * d2).sum().item())
        pool["bands"][bi][1] += float((w2[bi] * mult * r2).sum().item())


def _finalize_pool(pool: dict) -> dict:
    def pct(k):
        return round(100.0 * math.sqrt(pool[k][0] / max(pool[k][1], 1e-30)), 4)

    late_cos = pool["w250_400_dot_pe"][0] / math.sqrt(max(pool["w250_400_dot_pe"][1] * pool["w250_400"][1], 1e-30))
    late_amp = math.sqrt(pool["w250_400_dot_pe"][1] / max(pool["w250_400"][1], 1e-30))
    b5_late_cos = pool["b5_250_400_dot_pe"][0] / math.sqrt(max(pool["b5_250_400_dot_pe"][1] * pool["b5_250_400"][1], 1e-30))
    bands = [round(100.0 * math.sqrt(s / max(r, 1e-30)), 2) for s, r in pool["bands"]]
    return {
        "full": pct("full"),
        "w0_150": pct("w0_150"),
        "w150_250": pct("w150_250"),
        "w250_400": pct("w250_400"),
        "w250_400_cos": round(late_cos, 4),
        "w250_400_amp": round(late_amp, 4),
        "b5_full": pct("b5_full"),
        "b5_150_250": pct("b5_150_250"),
        "b5_250_400": pct("b5_250_400"),
        "b5_250_400_cos": round(b5_late_cos, 4),
        "p_bands_4": bands,
    }


def _eval_single_shot_metrics(p_pred: torch.Tensor, p_ref: torch.Tensor, b5_pred: torch.Tensor, b5_ref: torch.Tensor, win4: torch.Tensor) -> dict:
    pool = _pool_init()
    _accum_pool(pool, p_pred, p_ref, b5_pred, b5_ref, win4)
    res = _finalize_pool(pool)
    p = p_pred.to(torch.float64)
    r = p_ref.to(torch.float64)
    bp = b5_pred.to(torch.float64)
    br = b5_ref.to(torch.float64)
    res["full_cos"] = round(float((p * r).sum().item() / math.sqrt(max(float((p * p).sum().item() * (r * r).sum().item()), 1e-30))), 5)
    res["b5_full_cos"] = round(float((bp * br).sum().item() / math.sqrt(max(float((bp * bp).sum().item() * (br * br).sum().item()), 1e-30))), 5)
    return res


MB_LR_MULTIPLIERS = {
    "step_decay_delta": 2.00,
    "band_expert": 1.40,
    "medium_conditioning": 1.05,
    "readout": 0.90,
    "recurrent_gain": 0.80,
    "propagation": 0.65,
}


def _make_bank_param_groups(named_names: list[str], bank_params: list[torch.Tensor], base_lr: float, weight_decay: float):
    buckets: dict[tuple[str, bool], list[torch.Tensor]] = {}
    no_decay_exact = {
        "operator.step_decay",
        "operator.src_gain",
        "film_readout.step_gain",
        "band_expert.step_decay",
        "band_expert.step_gain",
        "trunk_step_decay_delta",
        "band_expert.step_decay_delta",
    }
    for name, p in zip(named_names, bank_params, strict=True):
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
        is_no_decay = (name in no_decay_exact) or name.endswith(".bias") or ("norm" in name) or (p.ndim <= 1)
        buckets.setdefault((group, is_no_decay), []).append(p)

    groups = []
    for group in ("step_decay_delta", "band_expert", "medium_conditioning", "readout", "recurrent_gain", "propagation"):
        mult = float(MB_LR_MULTIPLIERS[group])
        for is_no_decay in (False, True):
            ps = buckets.get((group, is_no_decay))
            if ps:
                groups.append(
                    {
                        "params": ps,
                        "lr_multiplier": mult,
                        "lr": float(base_lr * mult),
                        "weight_decay": 0.0 if is_no_decay else float(weight_decay),
                    }
                )
    return groups


def _lr_schedule(step_1based: int, total_steps: int, peak_lr: float, final_lr: float, warmup_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step_1based <= warmup_steps:
        alpha = float(step_1based) / float(warmup_steps)
        return float(warmup_lr + (peak_lr - warmup_lr) * alpha)
    prog = min(1.0, max(0.0, float(step_1based - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return float(final_lr + 0.5 * (peak_lr - final_lr) * (1.0 + math.cos(math.pi * prog)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path,
                        help="Directory with the three registered ablation checkpoints")
    args = parser.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    _log(f"Starting Plan-A Ablation Suite on {torch.cuda.get_device_name(0)}")

    from macro_step_data import MacroStepData
    from macro_step_scno import ieee_product
    from multiband_w96_model import MultiBandMacroStepSCNOW96, MultiBandMacroStepState, build_band_windows_f64
    from train_w64_film_2h import _apply_channels_last, _encode, case_inputs, gpu_math
    from unblind_w96_model import MacroStepSCNOW96FiLMUnblind

    work = args.work_dir
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = MacroStepData(device)
    slots = torch.arange(401, dtype=torch.long, device=device)
    win4 = build_band_windows_f64(frames=401, dt=0.005).to(device=device, dtype=torch.float64)

    # ------------------------------------------------------------------
    # Preload all 76 validation shots into host RAM once (8 parallel I/O threads)
    # ------------------------------------------------------------------
    def _load_one(panel: str, s: int):
        key = (panel, s)
        vel, src = case_inputs(engine.part, key)
        cdir = Path(engine.part.directory(key))
        p_ref = np.array(np.load(cdir / "pressure.npy", mmap_mode="r", allow_pickle=False)[:401], dtype=np.float32)
        b5_ref = np.array(np.load(cdir / "b5.npy", allow_pickle=False)[:401], dtype=np.float32)
        return panel, s, vel, src, p_ref, b5_ref

    cache: dict[str, list] = {"test_E_exact_marmousi": [None] * 38, "train_A_exact_initial": [None] * 38}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_load_one, pan, s) for pan in cache for s in range(38)]
        for f in futs:
            pan, s, vel, src, p_ref, b5_ref = f.result()
            cache[pan][s] = (vel, src, p_ref, b5_ref)
    _log(f"Preloaded all 76 validation shots in {time.time()-t0:.1f}s")

    receipt = {"protocol": "strict_ieee_fp32_0_2s_401f_plan_a_ablation", "archived_0_2s": {}, "posthoc_4band": {}, "shot19_ft_ablation": {}}

    # ------------------------------------------------------------------
    # PART 1: Unified 0-2.0 s re-eval of archived single-band W96 & legacy 4s MB-W96
    # ------------------------------------------------------------------
    def _eval_76_generic(model, label: str):
        model.eval()
        out = {}
        with torch.inference_mode(), gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
            for pan in ("test_E_exact_marmousi", "train_A_exact_initial"):
                pl = _pool_init()
                for s in range(38):
                    vel, src, p_ref_np, b5_ref_np = cache[pan][s]
                    st = model.encode(vel[None].to(device, dtype=torch.float32), src[None].to(device, dtype=torch.float32))
                    p_norm = model.pressure(st, slots)[0].float()
                    b5_norm = ieee_product(p_norm[:, :4, :].flatten(1), engine.matrix.float())
                    p_pred = p_norm * engine.scale
                    b5_pred = b5_norm * engine.scale
                    _accum_pool(
                        pl,
                        p_pred,
                        torch.from_numpy(p_ref_np).to(device),
                        b5_pred,
                        torch.from_numpy(b5_ref_np).to(device),
                        win4,
                    )
                out[pan] = _finalize_pool(pl)
        _log(f"[PART1 {label}] test_E={out['test_E_exact_marmousi']['full']:.2f}% train_A={out['train_A_exact_initial']['full']:.2f}% bands_E={out['test_E_exact_marmousi']['p_bands_4']}")
        return out

    # 1A: Single-band W96-M32 (w/o 4-band expert, 28.28M)
    w96_sd_obj = torch.load(work / "w96_singleband_BEST_EMA.pt", map_location="cpu", weights_only=False)
    w96_sd = w96_sd_obj["state_dict"] if "state_dict" in w96_sd_obj else w96_sd_obj
    m_w96 = MacroStepSCNOW96FiLMUnblind(width=96, spatial_modes=32, spectral_groups=8).to(device)
    m_w96.load_state_dict(w96_sd, strict=True)
    receipt["archived_0_2s"]["single_band_w96_28M"] = {
        "params": int(sum(p.numel() for p in m_w96.parameters())),
        "panels": _eval_76_generic(m_w96, "single_band_w96"),
    }
    del m_w96, w96_sd_obj, w96_sd
    torch.cuda.empty_cache()

    # 1B: Multi-Band W96-M32 trained with legacy 4.0 s multi-term loss (36.92M)
    m_mb4s = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
        work / "mb_legacy4s_BEST_EMA.pt", spatial_modes=32, band_width=32, band_modes=32, device=device
    )
    m_mb4s.set_horizon_steps(16)
    m_mb4s.set_truncated_dft(True)
    receipt["archived_0_2s"]["multiband_legacy_4s_36M"] = {
        "params": int(sum(p.numel() for p in m_mb4s.parameters())),
        "panels": _eval_76_generic(m_mb4s, "multiband_legacy_4s"),
    }
    del m_mb4s
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 2: Post-hoc 4-Band Spectral Expert Ablation on Final 60-pass BEST_EMA.pt
    # ------------------------------------------------------------------
    m_e600 = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
        work / "BEST_EMA.pt", spatial_modes=32, band_width=32, band_modes=32, device=device
    )
    m_e600.set_horizon_steps(8)
    m_e600.set_truncated_dft(True)
    m_e600.eval()

    variants = ("full_4band", "trunk_only_no_4band", "drop_b0_0_6hz", "drop_b1_6_10hz", "drop_b2_10_16hz", "drop_b3_16plus")
    pools_ph = {v: {pan: _pool_init() for pan in ("test_E_exact_marmousi", "train_A_exact_initial")} for v in variants}

    with torch.inference_mode(), gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
        for pan in ("test_E_exact_marmousi", "train_A_exact_initial"):
            for s in range(38):
                vel, src, p_ref_np, b5_ref_np = cache[pan][s]
                p_ref = torch.from_numpy(p_ref_np).to(device)
                b5_ref = torch.from_numpy(b5_ref_np).to(device)
                st = m_e600.encode(vel[None].to(device, dtype=torch.float32), src[None].to(device, dtype=torch.float32))

                for v in variants:
                    if v == "full_4band":
                        st_v = st
                    elif v == "trunk_only_no_4band":
                        st_v = MultiBandMacroStepState(st.base_state, st.base_coeffs, torch.zeros_like(st.delta_coeffs))
                    else:
                        bi = {"drop_b0_0_6hz": 0, "drop_b1_6_10hz": 1, "drop_b2_10_16hz": 2, "drop_b3_16plus": 3}[v]
                        dc = st.delta_coeffs.clone()
                        dc[:, bi] = 0.0
                        st_v = MultiBandMacroStepState(st.base_state, st.base_coeffs, dc)
                    p_norm = m_e600.pressure(st_v, slots)[0].float()
                    b5_norm = ieee_product(p_norm[:, :4, :].flatten(1), engine.matrix.float())
                    _accum_pool(pools_ph[v][pan], p_norm * engine.scale, p_ref, b5_norm * engine.scale, b5_ref, win4)

    for v in variants:
        receipt["posthoc_4band"][v] = {pan: _finalize_pool(pools_ph[v][pan]) for pan in ("test_E_exact_marmousi", "train_A_exact_initial")}
        te = receipt["posthoc_4band"][v]["test_E_exact_marmousi"]
        ta = receipt["posthoc_4band"][v]["train_A_exact_initial"]
        _log(f"[PART2 {v:20s}] test_E={te['full']:.2f}% (late={te['w250_400']:.2f}%/{te['w250_400_cos']:.3f}, b5={te['b5_full']:.2f}%, bands={te['p_bands_4']}) | train_A={ta['full']:.2f}%")

    del m_e600
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 3: Shot-19 (0-based 18) 400-Step Instance Fine-Tuning Initialization Ablation
    #         (A) Random Init (From-Scratch) vs (B) 60-pass Pretrained (BEST_EMA.pt)
    #         Exact same two-stage 200+200 differential AdamW schedule as Table S17!
    # ------------------------------------------------------------------
    vel18, src18, p_ref18_np, b5_ref18_np = cache["test_E_exact_marmousi"][18]
    vel_gpu = vel18[None].to(device, dtype=torch.float32)
    src_gpu = src18[None].to(device, dtype=torch.float32)
    p_ref18 = torch.from_numpy(p_ref18_np).to(device, dtype=torch.float32)
    b5_ref18 = torch.from_numpy(b5_ref18_np).to(device, dtype=torch.float32)
    targ_norm = (p_ref18 * float(1.0 / engine.scale))[None]  # [1, 401, 201, 201]

    def _run_shot19_400(mode_name: str, ckpt_path: Path | None):
        ts = time.time()
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        if ckpt_path is None:
            proto = MultiBandMacroStepSCNOW96(width=96, spatial_modes=32, spectral_groups=8, band_width=32, band_modes=32).to(device)
        else:
            proto = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
                ckpt_path, spatial_modes=32, band_width=32, band_modes=32, device=device
            )
        proto.set_stage("stage_b")
        _apply_channels_last(proto, True, device)
        proto.set_horizon_steps(8)
        proto.set_truncated_dft(True)
        proto.set_bf16_carry(True)

        named_trainable = [(n, p) for n, p in proto.named_parameters() if p.requires_grad]
        param_names = [n for n, _ in named_trainable]
        proto_params = [p for _, p in named_trainable]

        def _eval_now(model):
            model.eval()
            with torch.inference_mode(), gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
                st = model.encode(vel_gpu, src_gpu)
                p_norm = model.pressure(st, slots)[0].float()
                b5_norm = ieee_product(p_norm[:, :4, :].flatten(1), engine.matrix.float())
                ev = _eval_single_shot_metrics(p_norm * engine.scale, p_ref18, b5_norm * engine.scale, b5_ref18, win4)
            model.train()
            return ev

        init_ev = _eval_now(proto)
        _log(f"[PART3 {mode_name}] step=000 full={init_ev['full']:.2f}% b5={init_ev['b5_full']:.2f}% late={init_ev['w250_400']:.2f}%/{init_ev['w250_400_cos']:.4f}")

        object.__setattr__(proto, "_compiled_training_operator", torch.compile(proto.operator, mode="default"))
        object.__setattr__(proto, "_compiled_band_step", torch.compile(proto.band_expert.step_block, mode="default"))
        object.__setattr__(proto, "_compiled_medium_encoder", torch.compile(proto.medium_encoder, mode="default"))
        object.__setattr__(proto, "_compiled_trunk_readout", torch.compile(proto._batched_trunk_readout, mode="default"))
        object.__setattr__(proto, "_compiled_band_readout", torch.compile(proto._batched_band_readout, mode="default"))
        object.__setattr__(proto, "_compiled_training_batch", 1)

        stages = (
            (0, 200, 2.5e-4, 1.5e-5, 5.0e-5, 12, 2.0),
            (200, 200, 1.0e-4, 5.0e-6, 1.0e-5, 15, 1.5),
        )
        history = [{"step": 0, **init_ev}]
        best_ev = dict(init_ev)
        best_step = 0

        proto.train()
        for step_off, n_steps, peak_lr, final_lr, warmup_lr, warmup_steps, grad_clip in stages:
            opt = torch.optim.AdamW(_make_bank_param_groups(param_names, proto_params, warmup_lr, 0.0), fused=True)
            for s_idx in range(1, n_steps + 1):
                lr = _lr_schedule(s_idx, n_steps, peak_lr, final_lr, warmup_lr, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = float(lr * float(pg["lr_multiplier"]))
                opt.zero_grad(set_to_none=True)
                with gpu_math(device, tf32=True):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=True):
                        st = _encode(proto, vel_gpu, src_gpu, False)
                    with torch.autocast(device.type, enabled=False):
                        pred = proto.pressure(st, slots)
                with gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
                    diff = pred.float() - targ_norm
                    num = diff.square().sum()
                    den = targ_norm.square().sum().clamp_min(1e-12)
                    loss = ((num / den) + 1e-8).sqrt() - 1e-4
                with gpu_math(device, tf32=True):
                    loss.backward()
                clip_grad_norm_(proto_params, float(grad_clip), error_if_nonfinite=True)
                opt.step()
                del st, pred, diff, loss

                g_step = step_off + s_idx
                if g_step % 50 == 0:
                    ev = _eval_now(proto)
                    history.append({"step": g_step, **ev})
                    if ev["full"] < best_ev["full"]:
                        best_ev = dict(ev)
                        best_step = g_step
                    _log(f"[PART3 {mode_name}] step={g_step:03d} full={ev['full']:.2f}% b5={ev['b5_full']:.2f}% late={ev['w250_400']:.2f}%/{ev['w250_400_cos']:.4f} ({time.time()-ts:.1f}s)")

        # Zero-source rest verification
        proto.eval()
        with torch.inference_mode(), gpu_math(device, tf32=False), torch.autocast(device.type, enabled=False):
            z_src = torch.zeros_like(src_gpu)
            zero_rest = float(proto(vel_gpu, z_src, [0, 1, 2, 100, 200, 400]).abs().max().item())

        del proto
        torch.cuda.empty_cache()
        return {
            "wall_seconds": round(time.time() - ts, 1),
            "zero_source_rest": zero_rest,
            "best_step": best_step,
            "best": best_ev,
            "final_step400": history[-1],
            "history": history,
        }

    receipt["shot19_ft_ablation"]["from_scratch_random"] = _run_shot19_400("from_scratch_random", None)
    receipt["shot19_ft_ablation"]["pretrained_60pass"] = _run_shot19_400("pretrained_60pass", work / "BEST_EMA.pt")

    (out_dir / "plan_a_ablation_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    _log(f"ALL PLAN-A ABLATIONS DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
