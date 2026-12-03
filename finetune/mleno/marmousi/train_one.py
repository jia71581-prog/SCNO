"""Fit one Marmousi source to all 401 native reference pressure frames."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


from multiband_w96_model import MultiBandMacroStepSCNOW96
from run_plan_a_ablations import _make_bank_param_groups, _lr_schedule

E600_SHA = "e74a1db4c93c7471841223357206d7722223f2669571fca6056aad382cf49141"
EVAL_FRAMES = [40, 80, 120, 160, 240, 320, 400]
SCHEDULE = [(0, 200, 2.5e-4, 1.5e-5, 5e-5, 12, 2.0),
            (200, 200, 1e-4, 5e-6, 1e-5, 15, 1.5),
            (400, 400, 5e-5, 5e-6, 5e-6, 15, 1.5)]


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_out(dest, data):
    temp = dest.with_suffix(dest.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, dest)


def save_pt(dest, data):
    temp = dest.with_suffix(".part")
    torch.save(data, temp)
    os.replace(temp, dest)


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def gpu_math(tf32):
    a, b = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = a
        torch.backends.cudnn.allow_tf32 = b


def rel(y, target):
    e = (y - target).double().square().sum()
    d = target.double().square().sum()
    return float(100 * (e / d).sqrt())


def score(y, d, obs, obs_ref):
    return dict(field_full_pct=rel(y, d), field_late_pct=rel(y[250:], d[250:]),
                receivers_full_pct=rel(obs, obs_ref), receivers_late_pct=rel(obs[250:], obs_ref[250:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    assets = args.assets
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    device = torch.device("cuda:0")
    manifest = json.loads((assets / "input_hashes.json").read_text(encoding="utf-8"))
    for name in ("shot_input.npz", "reference_pressure.npy", "reference_b5.npy", "b5_matrix.npy"):
        if file_sha(assets / name) != manifest[name]:
            raise ValueError(f"Asset SHA-256 mismatch: {name}")
    if manifest["e600.pt"] != E600_SHA or file_sha(args.checkpoint) != E600_SHA:
        raise ValueError("Use the registered E600 initializer for this run")
    with np.load(assets / "shot_input.npz", allow_pickle=False) as inp:
        v = torch.from_numpy(inp["velocity"])[None,None].float().to(device)
        src = torch.from_numpy(inp["source"])[None].float().to(device)
        scale = float(inp["scale"])
    ref_cpu = torch.from_numpy(np.load(assets / "reference_pressure.npy", allow_pickle=False))
    obs_ref_cpu = torch.from_numpy(np.load(assets / "reference_b5.npy", allow_pickle=False))
    assert tuple(ref_cpu.shape) == (401,201,201)
    assert tuple(obs_ref_cpu.shape) == (401,201) and abs(float(src[0,0])-975.67566) < .01
    target = ref_cpu[None].to(device) * (1.0 / scale)
    denom = target.float().square().sum().clamp_min(1e-12)
    b5_matrix = torch.from_numpy(np.load(assets / "b5_matrix.npy", allow_pickle=False)).float().to(device)
    slots = torch.arange(401, dtype=torch.long, device=device)
    model = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
        args.checkpoint, spatial_modes=32, band_width=32, band_modes=32, device=device)
    model.set_stage("stage_b")
    model.set_horizon_steps(8)
    model.set_truncated_dft(True)
    model.set_bf16_carry(True)
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last)
    object.__setattr__(model,"_use_channels_last",True)
    v = v.contiguous(memory_format=torch.channels_last)
    names, params = zip(*[(n,p) for n,p in model.named_parameters() if p.requires_grad])
    history = {}
    done = 0
    resumed = None
    if (out / "latest_train.pt").is_file():
        resumed=torch.load(out / "latest_train.pt",map_location="cpu",weights_only=False)
        assert resumed["initializer_sha256"] == E600_SHA and resumed["shot_zero_based"] == 18
        model.load_state_dict(resumed["state_dict"], strict=True)
        done=int(resumed["step"]);history=resumed["history"]

    @torch.inference_mode()
    def evaluate(step, archive=False):
        model.eval()
        with gpu_math(False), torch.autocast("cuda",enabled=False):
            state = model.encode(v,src)
            y = model.pressure(state,slots)[0].float() * scale
            obs = y[:,:4,:].flatten(1) @ b5_matrix
            y_cpu=y.cpu();o_cpu=obs.cpu()
            full=score(y_cpu,ref_cpu,o_cpu,obs_ref_cpu)
            if archive:
                trunk = (model.phi_full @ state.base_coeffs[0].flatten(1)).reshape_as(y)*scale
                trunk[:,0,:]=0
                tb=trunk[:,:4,:].flatten(1) @ b5_matrix
                t_cpu=trunk.cpu();tb_cpu=tb.cpu()
                ab=score(t_cpu,ref_cpu,tb_cpu,obs_ref_cpu)
                # Export energies so full-field and receiver scores can be independently reproduced.
                def energies(a,b):
                    return np.asarray([float((u.double()-w.double()).square().sum()) for u,w in zip(a,b)])
                name=f"record_{step:04d}.npz"
                dst=out / name;tmp=out / (name+".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, times_s=np.arange(401)*.005,receiver_x_m=np.arange(201)*10,
                        snap_frames=EVAL_FRAMES,reference_snapshots_pa=ref_cpu[EVAL_FRAMES].numpy(),
                        fitted_snapshots_pa=y_cpu[EVAL_FRAMES].numpy(),trunk_snapshots_pa=t_cpu[EVAL_FRAMES].numpy(),
                        reference_receivers_pa=obs_ref_cpu.numpy(),fitted_receivers_pa=o_cpu.numpy(),
                        trunk_receivers_pa=tb_cpu.numpy(),ref_energy=energies(ref_cpu,torch.zeros_like(ref_cpu)),
                        fitted_error_energy=energies(y_cpu,ref_cpu),trunk_error_energy=energies(t_cpu,ref_cpu))
                os.replace(tmp,dst)
                json_out(out / f"ablation_{step:04d}.json",dict(step=step,shot_one_based=19,full=full,
                      no_band_correction=ab,additional_optimization_updates=0,shared_fitted_state=True))
        model.train()
        return full

    config=dict(initializer_sha256=E600_SHA,shot_one_based=19,shot_batch=1,time_batch=401,
                full_field_shape=[1,401,201,201],spatial_points_per_frame=40401,supervised_pressure_values=target.numel(),
                pressure_scale_pa=scale,steps=800,schedule=SCHEDULE,recompute=args.recompute,
                train_precision="BF16 CUDA spatial compute, FP32 pressure and supervised loss",
                evaluation="IEEE FP32 field and B5 readout; scores accumulated in FP64",
                device=torch.cuda.get_device_name(0),runtime=str(torch.__version__),pid=os.getpid(),
                training_loss="sqrt(sum((p-ref)^2)/sum(ref^2)+1e-8)-1e-4, full shot",
                start=utc(),restart_step=done)
    json_out(out / "config.json",config)
    if not done:
        initial=evaluate(0,archive=True)
        assert abs(initial["field_full_pct"]-17.687) < .08, initial
        history["0"]=initial
        print(json.dumps({"step":0,"initial":initial}),flush=True)
    step_seconds=[]
    torch.cuda.reset_peak_memory_stats()
    for start,count,peak,floor,warm,warm_n,clip in SCHEDULE:
        if done>=start+count: continue
        opt=torch.optim.AdamW(_make_bank_param_groups(names,params,warm,0.),fused=True)
        if resumed is not None:
            if done>start and resumed["stage_start"]==start:opt.load_state_dict(resumed["optimizer"])
            resumed=None
        for step in range(max(start+1,done+1),start+count+1):
            if (out / "stop.request").exists(): raise InterruptedError("host requested training stop")
            mark=monotonic()
            lr=_lr_schedule(step-start,count,peak,floor,warm,warm_n)
            for g in opt.param_groups:g["lr"]=lr*g["lr_multiplier"]
            opt.zero_grad(set_to_none=True)
            with gpu_math(True):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    state=model.encode(v,src,activation_checkpointing=args.recompute)
                with torch.autocast("cuda",enabled=False):
                    pred=model.pressure(state,slots)
            assert tuple(pred.shape) == (1,401,201,201)
            with gpu_math(False),torch.autocast("cuda",enabled=False):
                delta=pred.float()-target
                loss=(delta.square().sum()/denom+1e-8).sqrt()-1e-4
            with gpu_math(True):loss.backward()
            norm=clip_grad_norm_(params,clip,error_if_nonfinite=True)
            opt.step()
            value=float(loss.detach())
            done=step
            del state,pred,delta,loss,norm
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            took=monotonic()-mark
            step_seconds.append(took)
            if step in (1,2,5) or not step%10:
                window=step_seconds[-25:]
                sec=float(np.median(window))
                progress=dict(step=step,completed_optimizer_updates=step,pid=os.getpid(),utc=utc(),
                              shot_batch=1,frame_batch=401,supervised_pressure_values=int(target.numel()),
                              loss=value,median_step_s=sec,eta_compute_seconds=round((800-step)*sec,1),
                              peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                              peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1),
                              recompute=args.recompute)
                json_out(out / "progress.json",progress)
                if step in (1,5) or step%50==0:print(json.dumps(progress),flush=True)
            if step%50==0:
                ev=evaluate(step,archive=step in (400,800))
                history[str(step)]=ev
                json_out(out / "metrics.json",history)
                state_dict={k:t.detach().cpu() for k,t in model.state_dict().items()}
                common=dict(shot_zero_based=18,step=step,initializer_sha256=E600_SHA,
                            state_dict=state_dict,horizon_steps=8,full_field_shape=[401,201,201])
                save_pt(out / "latest_train.pt",{**common,"optimizer":opt.state_dict(),"history":history,"stage_start":start})
                if step in (400,800):save_pt(out / f"shot18_step{step}.pt",{**common,"metrics":ev})
                print(json.dumps({"strict_eval":ev,"step":step}),flush=True)
                del state_dict,common
        del opt
        gc.collect()
        torch.cuda.empty_cache()
    json_out(out / "complete.json",{"completed":utc(),"steps":done,"pid":os.getpid(),"final":history["800"],
                              "supervision":config["full_field_shape"],"frame_batch":401,
                              "only_ablation":"drop all four frequency corrections at the same fitted weights"})


if __name__=="__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as e:
        print("FT800_GPU_OUT_OF_MEMORY",str(e),file=sys.stderr,flush=True)
        raise SystemExit(75)
