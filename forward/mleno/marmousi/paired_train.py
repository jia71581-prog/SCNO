"""Four-shot episodes for controlled conventional and adaptation-aware pretraining."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from medium_core import CTRL, CHANNELS, DT, DX, RIDGE, SEED, SIDE, instance_delta, resize
from time_sampling import training_frame_plan


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def atomic_checkpoint(path, data):
    path = Path(path)
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(path)


def parents(part, count=12):
    # Choose unseen parents for the four-shot pilot evaluation. Official panels are separate.
    by_parent = defaultdict(list)
    for medium, shots in part.train.items():
        if len(shots) != 4:
            raise ValueError("Expected exactly four recorded shots per ordinary episode")
        group = part.models[medium].get("parent_id") or medium
        by_parent[group].append(medium)
    groups = sorted(by_parent, key=lambda x: hashlib.sha256(f"{SEED}/{x}".encode()).hexdigest())
    return [sorted(by_parent[g])[0] for g in groups[4:4+count]], [sorted(by_parent[g])[0] for g in groups[:4]]


def roles(part, medium, fold):
    order = sorted(part.train[medium], key=lambda s: hashlib.sha256(f"{SEED}/{medium}/{s}".encode()).hexdigest())
    if fold % 2:
        order = order[2:] + order[:2]
    return order[:2], order[2:]


@dataclass
class Query:
    features: torch.Tensor
    columns: torch.Tensor
    base: torch.Tensor
    trace: torch.Tensor
    truth: torch.Tensor
    true_trace: torch.Tensor
    reference_energy: torch.Tensor
    weights: torch.Tensor
    target_window: torch.Tensor
    shot: int


@torch.no_grad()
def make_query(engine, medium, sid, plan):
    shot = engine.shot(medium,sid)
    ids = plan.pressure_slots.copy()
    blocks = [engine.block(shot,ids[i:i+16]) for i in range(0,len(ids),16)]
    base = torch.cat([v[0] for v in blocks])
    columns = torch.cat([v[1] for v in blocks])
    directory = engine.part.directory((medium,sid))
    p = np.load(directory/"pressure.npy",mmap_mode="r",allow_pickle=False)
    b = np.load(directory/"b5.npy",mmap_mode="r",allow_pickle=False)
    if p.shape != (801,SIDE,SIDE) or b.shape != (801,SIDE):
        raise ValueError("Wrong ordinary outer-query target")
    # Same full-record denominators for both arms and all stochastic frame draws.
    def norm(x):
        return np.einsum("i,i->",np.asarray(x).reshape(-1),np.asarray(x).reshape(-1),dtype=np.float64) / engine.scale**2
    denom = engine.tensor([norm(p),norm(p[150:250]),norm(b)]).clamp_min(1e-20)
    return Query(shot.features,columns,base,engine.observe(base),
                 engine.tensor(np.array(p[ids],copy=True))/engine.scale,
                 engine.tensor(np.array(b[ids],copy=True))/engine.scale,
                 denom,engine.tensor(plan.pressure_weights.copy()),engine.tensor((ids >=150)&(ids <250)),sid)


def batch_change(columns, control, boundary):
    # The actual differentiable training batch is the first dimension (media).
    coarse = (columns * resize(control,101)[:,None]).sum(dim=2)
    return resize(coarse,SIDE) * boundary


def stacked(records, key):
    return torch.stack([getattr(row,key) for row in records])


def pack_support(rows):
    # Per-source center schedules may differ. Pad only the time axis and gather each true stencil.
    largest = max(len(row.base) for row in rows)
    def times(key):
        blocks = []
        for row in rows:
            value = getattr(row,key)
            blocks.append(torch.cat([value,value[:1].expand(largest-len(value),*value.shape[1:])]) if len(value)<largest else value)
        return torch.stack(blocks)
    counts = [len(row.triples) for row in rows]
    largest_center = max(counts)
    def centers(key):
        blocks=[]
        for row,n in zip(rows,counts):
            value=getattr(row,key)
            blocks.append(torch.cat([value,value[-1:].expand(largest_center-n,*value.shape[1:])]) if n<largest_center else value)
        return torch.stack(blocks)
    dev=rows[0].base.device
    mask=torch.arange(largest_center,device=dev)[None,:]<torch.tensor(counts,device=dev)[:,None]
    return dict(features=torch.cat([r.shot.features for r in rows]),velocity=torch.stack([r.shot.velocity for r in rows]),
                base=times("base"),columns=times("columns"),index=centers("triples"),rhs=centers("rhs"),
                initial=stacked(rows,"initial"),wave_scale=centers("wave_scale"),init_scale=stacked(rows,"initial_scale"),
                mask=mask)


def batch_equation(data, ctrl, boundary):
    p = data["base"] + batch_change(data["columns"],ctrl,boundary)
    ix = data["index"]
    example = torch.arange(len(p),device=p.device)[:,None]
    pm,pc,pp = [p[example,ix[:,:,i]] for i in range(3)]
    c = pc[...,2:-2,2:-2]
    lap = (-pc[...,2:-2,:-4]+16*pc[...,2:-2,1:-3]-60*c+16*pc[...,2:-2,3:-1]-pc[...,2:-2,4:]
           -pc[...,:-4,2:-2]+16*pc[...,1:-3,2:-2]+16*pc[...,3:-1,2:-2]-pc[...,4:,2:-2])/12.
    defect = pm[...,2:-2,2:-2]-2*c+pp[...,2:-2,2:-2]-(DT/DX*data["velocity"][:,None,2:-2,2:-2]).square()*lap-data["rhs"][...,2:-2,2:-2]
    wave = F.avg_pool2d(defect,4,stride=3) / data["wave_scale"]
    scale=(data["mask"].sum(1)*wave.shape[-1]*wave.shape[-2]).sqrt()
    wave=wave*data["mask"][...,None,None]/scale[:,None,None,None]
    initial=(p[:,:2]-data["initial"])/data["init_scale"][:,None,None,None]/(2*SIDE*SIDE)**.5
    return torch.cat((wave.flatten(1),initial.flatten(1)),dim=1)


def solve_batch(engine, head, supports, steps, outer_grad):
    dev=engine.device
    with torch.enable_grad():
        settings=[head(d["features"]) for d in supports]
        def residual(a):
            return torch.cat([batch_equation(d,mu+instance_delta(scale,a),engine.boundary)
                              for d,(mu,scale) in zip(supports,settings)],dim=1)/2**.5
        a=torch.zeros(len(supports[0]["base"]),CHANNELS,CTRL,CTRL,device=dev,requires_grad=True)
        for _ in range(steps):
            if not outer_grad:
                a=a.detach().requires_grad_()
            r=residual(a)
            obj=.5*(r.square().sum(1)+RIDGE*a.square().mean((1,2,3))).sum()
            grad,=torch.autograd.grad(obj,a,create_graph=outer_grad)
            norm=grad.square().sum(1,keepdim=True).add(1e-24).sqrt()
            direction=-grad/(norm+.1*norm.mean((1,2,3),keepdim=True).clamp_min(1e-12))
            trial=a+direction
            trial=trial/trial.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
            direction=trial-a
            dr=residual(trial)-r
            dot=(r*dr).sum(1)+RIDGE*(a*direction).mean((1,2,3))
            norm2=dr.square().sum(1)+RIDGE*direction.square().mean((1,2,3))
            alpha=(-dot/norm2.clamp_min(1e-20)).clamp(0.,1.)
            a=a+engine.instance_damping*alpha[:,None,None,None]*direction
    return a if outer_grad else a.detach()


def prepare_supports(engine,media,fold):
    sides={m:roles(engine.part,m,fold) for m in media}
    packed=[pack_support([engine.support(m,sides[m][0][i]) for m in media]) for i in range(2)]
    return sides,packed


def query_loss(engine,head,queries,adapted):
    features=torch.cat([q.features for q in queries])
    mu,scale=head(features)
    controls=mu if adapted is None else mu+instance_delta(scale,adapted)
    correction=batch_change(stacked(queries,"columns"),controls,engine.boundary)
    error=stacked(queries,"base")+correction-stacked(queries,"truth")
    trace_delta=correction[:,:,:4].reshape(len(queries),correction.shape[1],4*SIDE)@engine.matrix.to(correction)
    trace_error=stacked(queries,"trace")+trace_delta-stacked(queries,"true_trace")
    weights=stacked(queries,"weights")
    energy=stacked(queries,"reference_energy")
    frame_sse=error.square().sum((-1,-2))*weights
    full=frame_sse.sum(1)/energy[:,0]
    mid=(frame_sse*stacked(queries,"target_window")).sum(1)/energy[:,1]
    receiver=(trace_error.square().sum(-1)*weights).sum(1)/energy[:,2]
    return full+.5*mid+.1*receiver, torch.stack((full,mid,receiver),dim=-1)


def direction_loss(engine,head,queries,adapted):
    """Train the change made by one support-only solve to point at the error of unseen sources."""
    features=torch.cat([q.features for q in queries])
    mu,scale=head(features)
    columns=stacked(queries,"columns")
    with torch.no_grad():
        target_change=stacked(queries,"truth")-stacked(queries,"base")-batch_change(columns,mu,engine.boundary)
    change=batch_change(columns,instance_delta(scale,adapted),engine.boundary)
    w=stacked(queries,"weights")
    e2=target_change.square().sum((-1,-2))
    d2=change.square().sum((-1,-2))
    dot=(target_change*change).sum((-1,-2))
    def cosine(weight):
        norm=(weight*e2).sum(1).clamp_min(1e-18)
        # Cap the gradient when a candidate makes a change below 0.5% of the remaining error.
        denominator=(norm*((weight*d2).sum(1)+.005**2*norm)).sqrt()
        return ((weight*dot).sum(1)/denominator).clamp(-1.,1.)
    return 1.-.5*(cosine(w)+cosine(w*stacked(queries,"target_window")))


def episode(engine, heads, optimizers, media, fold, step, *, update=True):
    plan=training_frame_plan(SEED,16200+step,"sparse64")
    sides,supports=prepare_supports(engine,media,fold)
    # Both candidates' coefficients are determined before either outer shot's later pressure is opened.
    adapted={}
    for arm,head in heads.items():
        if arm=="adaptation_ready" or not update:
            adapted[arm]=solve_batch(engine,head,supports,1,outer_grad=update)
    queries=[[make_query(engine,m,sides[m][1][i],plan) for m in media] for i in range(2)]
    results={}
    for arm,head in heads.items():
        losses=[]
        records=[]
        for batch in queries:
            zero,base_metrics=query_loss(engine,head,batch,None)
            objective=zero
            other=None
            if arm in adapted:
                after,after_metrics=query_loss(engine,head,batch,adapted[arm])
                objective=.5*(zero+after)
                if update and engine.basis_kind=="phase_relative":
                    objective=objective+.08*direction_loss(engine,head,batch,adapted[arm])
                other=after_metrics.detach().cpu().tolist()
            records.append(dict(shots=[q.shot for q in batch],before=base_metrics.detach().cpu().tolist(),after=other))
            losses.append(objective.mean())
        loss=torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm} has nonfinite loss")
        if update:
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        results[arm]=dict(loss=float(loss.detach()),two_query_shots=records)
    return dict(step=step,roles=sides,arms=results)
