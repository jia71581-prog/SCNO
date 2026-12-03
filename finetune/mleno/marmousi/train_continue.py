"""Continue the original E600 supervision run from step 400 through step 600."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

E600 = "e74a1db4c93c7471841223357206d7722223f2669571fca6056aad382cf49141"
START = 400
END = 600
SHAPE = (1,401,201,201)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def atomic_weights(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data,temp)
    temp.replace(path)


def run(args):
    original, out = args.original, args.output
    from multiband_w96_model import MultiBandMacroStepSCNOW96
    from run_plan_a_ablations import _lr_schedule, _make_bank_param_groups

    torch.set_num_threads(2 if args.device == "cuda" else 6)
    torch.manual_seed(2026)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(2026)
        free, total = torch.cuda.mem_get_info(device)
        budget = min(int(free*.82), 2750*2**20)
        torch.cuda.set_per_process_memory_fraction(budget/total,device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        budget = None

    hashes = json.loads((original/"input_hashes.json").read_text(encoding="utf-8"))
    for name in ("shot_input.npz","reference_pressure.npy","e600.pt"):
        assert digest(original/name) == hashes[name],name
    assert hashes["e600.pt"] == E600
    seed = original/"shot18_step400.pt"
    source_sha = digest(seed)
    out.mkdir(exist_ok=True)
    resume = out/"latest_train.pt"
    resumed = resume.is_file()
    state = torch.load(resume if resumed else seed,map_location="cpu",weights_only=True)
    assert state["initializer_sha256"] == E600 and state["shot_zero_based"] == 18
    done = int(state["step"])
    assert START <= done < END
    if resumed:
        assert state["parent_sha256"] == source_sha
    else:
        assert done == START

    with np.load(original/"shot_input.npz",allow_pickle=False) as case:
        velocity = torch.from_numpy(case["velocity"])[None,None].float().to(device)
        source = torch.from_numpy(case["source"])[None].float().to(device)
        scale = float(case["scale"])
    ref = torch.from_numpy(np.load(original/"reference_pressure.npy",allow_pickle=False))[None].to(device) / scale
    assert tuple(ref.shape) == SHAPE and abs(float(source[0,0])-975.67566) < .01
    ref_energy = ref.square().sum().clamp_min(1e-12)
    frames = torch.arange(SHAPE[1],device=device,dtype=torch.long)

    model = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
        original/"e600.pt",spatial_modes=32,band_width=32,band_modes=32,device=device)
    model.set_stage("stage_b")
    model.set_horizon_steps(8)
    model.set_truncated_dft(True)
    model.set_bf16_carry(is_cuda)
    model.load_state_dict(state["state_dict"],strict=True)
    model.train()
    if is_cuda:
        for layer in model.modules():
            if isinstance(layer,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
                layer.weight.data = layer.weight.data.contiguous(memory_format=torch.channels_last)
        object.__setattr__(model,"_use_channels_last",True)
        velocity = velocity.contiguous(memory_format=torch.channels_last)
    names, params = zip(*((name,p) for name,p in model.named_parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(_make_bank_param_groups(names,params,5e-6,0.),fused=is_cuda)
    if resumed:
        optimizer.load_state_dict(state["optimizer"])
    del state

    atomic_json(out/"config.json", {
        "parent_checkpoint": str(seed), "parent_sha256": source_sha, "initializer_sha256": E600,
        "shot_one_based": 19, "start": START, "end": END, "device": args.device,
        "worker_pid": os.getpid(), "started_utc": now(),
        "gpu": torch.cuda.get_device_name(device) if is_cuda else None,
        "full_field_shape": list(SHAPE), "supervised_values_per_update": ref.numel(),
        "loss": "sqrt(sum((pred-ref)^2)/sum(ref^2)+1e-8)-1e-4",
        "lr_stage": "Steps 401–600 of the original 400-step stage after step 400",
        "cpu_offload": is_cuda, "allocator_budget_mib": None if budget is None else round(budget/2**20),
    })
    history = []
    for step in range(done+1,END+1):
        start = perf_counter()
        lr = _lr_schedule(step-START,400,5e-5,5e-6,5e-6,15)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_multiplier"]
        optimizer.zero_grad(set_to_none=True)
        storage = torch.autograd.graph.save_on_cpu(pin_memory=False) if is_cuda else nullcontext()
        autocast = torch.autocast("cuda",dtype=torch.bfloat16) if is_cuda else nullcontext()
        with storage:
            with autocast:
                encoded = model.encode(velocity,source,activation_checkpointing=False)
            prediction = model.pressure(encoded,frames)
            assert tuple(prediction.shape) == SHAPE
            loss = ((prediction.float()-ref).square().sum()/ref_energy+1e-8).sqrt()-1e-4
        loss.backward()
        clip_grad_norm_(params,1.5,error_if_nonfinite=True)
        optimizer.step()
        value = float(loss.detach().item())
        del encoded,prediction,loss
        if is_cuda:
            torch.cuda.synchronize(device)
        history.append(perf_counter()-start)
        med = median(history[-12:])
        progress = {"step": step, "completed_new_updates": step-START, "device": args.device,
                    "loss": value, "median_step_s": med, "remaining_seconds": (END-step)*med,
                    "worker_pid": os.getpid(), "utc": now()}
        atomic_json(out/"progress.json",progress)
        if step == done+1 or step%10 == 0:
            print(json.dumps(progress),flush=True)
        if step%25 == 0:
            common = {"step":step,"shot_zero_based":18,"initializer_sha256":E600,
                      "parent_sha256":source_sha,"full_field_shape":list(SHAPE[1:]),"horizon_steps":8,
                      "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}}
            atomic_weights(resume,{**common,"optimizer":optimizer.state_dict()})
            if step == END:
                atomic_weights(out/"shot18_step600.pt",common)
    atomic_json(out/"complete.json", {**progress, "checkpoint": str(out/"shot18_step600.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),required=True)
    args = parser.parse_args()
    try:
        run(args)
    except torch.cuda.OutOfMemoryError as error:
        print(f"CUDA memory unavailable: {error}",file=sys.stderr,flush=True)
        raise SystemExit(42) from error
