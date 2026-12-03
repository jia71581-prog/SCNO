"""Native 10 m pressure continuation and a bounded equation-only update shared by two sources."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(os.environ.get("MLENO_TRAIN_DATA", "local_assets/marmousi_training"))
DT, DX, SIDE, CTRL, CHANNELS = .005, 10., 201, 21, 24
SEED = 20261126
CHECKPOINT = ROOT / "runs/scno_endpoint_formal_13614_to_16200_v1/training/recovery_16200.pt"
RIDGE = .005


class CorrectionHead(nn.Module):
    def __init__(self, phase_aware=False):
        super().__init__()
        self.phase_aware=phase_aware
        self.learn = nn.Sequential(nn.Conv2d(28, 32, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(32, 48, 1))
        nn.init.zeros_(self.learn[-1].weight)
        nn.init.zeros_(self.learn[-1].bias)
        if phase_aware:
            self.phase=nn.Conv2d(32,12,1)
            nn.init.zeros_(self.phase.weight)
            nn.init.zeros_(self.phase.bias)

    def forward(self, features):
        hidden=self.learn[1](self.learn[0](features))
        mean, raw_scale=self.learn[2](hidden).chunk(2,dim=1)
        scale=.5+.5*raw_scale.sigmoid()
        if self.phase_aware:
            scale=torch.cat((scale,torch.pi*self.phase(hidden).tanh()),dim=1)
        return .25*mean.tanh(),scale


def instance_delta(scales, coefficients):
    scaled=scales[:,:CHANNELS]*coefficients
    if scales.shape[1]==CHANNELS:
        return scaled
    angles=scales[:,CHANNELS:]
    if angles.shape[1]!=12:
        raise ValueError("Expected one source-conditioned rotation per packet")
    pieces=[]
    for offset,n,first in ((0,8,0),(16,4,8)):
        x,y=scaled[:,offset:offset+n],scaled[:,offset+n:offset+2*n]
        phase=angles[:,first:first+n]
        c,s=phase.cos(),phase.sin()
        pieces.extend((c*x-s*y,s*x+c*y))
    return torch.cat(pieces,dim=1)


def resize(field, side):
    return F.interpolate(field, (side, side), mode="bilinear", align_corners=True)


def phase_relative(columns, state):
    """Shared fractional gain and quadrature rotation, expressed in each source's own phase."""
    original=torch.cat((state.arrival_weights,state.coda_weights),dim=1)[0]
    unit=original/original.square().sum(0,keepdim=True).sqrt().clamp_min(1e-20)
    pairs=[]
    for offset,n in ((0,8),(16,4)):
        real,imag=unit[offset:offset+n],unit[offset+n:offset+2*n]
        even,odd=columns[:,offset:offset+n],columns[:,offset+n:offset+2*n]
        pairs.extend((even*real+odd*imag,odd*real-even*imag))
    return torch.cat(pairs,dim=1)


def basis(state, slots, kind="absolute"):
    # The formal LocalSourcePhase decoder uses eight even/odd pulses and four cosine/sine pairs.
    t = (slots * DT).to(state.arrival_centers)[..., None, None, None]
    phase = (t - state.arrival_centers[0]) * state.arrival_rates[0]
    square = phase.square()
    envelope = (-square).exp()
    lag = t - state.coda_centers[0]
    angle = lag * state.coda_rates[0]
    coda = (lag / .06).sigmoid() * (-F.softplus(lag / .08) * .08 / state.coda_lifetimes[0]).exp()
    columns = torch.cat(((1 - 2*square)*envelope, (2*square-3)*phase*envelope,
                         coda*angle.cos(), coda*angle.sin()), dim=1)
    weights = torch.cat((state.arrival_weights, state.coda_weights), dim=1)
    columns=columns * torch.linalg.vector_norm(weights, dim=1, keepdim=True) * (slots != 0)[:, None, None, None]
    if kind=="phase_relative":
        return phase_relative(columns,state)
    if kind!="absolute":
        raise ValueError(f"Unknown wave basis {kind}")
    return columns


def make_features(state, velocity):
    weights = torch.cat((state.arrival_weights, state.coda_weights), dim=1)
    amplitude = torch.linalg.vector_norm(weights, dim=1, keepdim=True)
    floor = amplitude.mean().clamp_min(1e-12) * .01
    normalized = weights / (amplitude + floor)
    return resize(torch.cat((normalized, resize(velocity[None,None], 101) / 3000. - 1.,
                             state.arrival_centers[:, :2] / 4., torch.log1p(amplitude)), dim=1), CTRL)


def pressure_change(columns, controls, boundary):
    coarse = (columns * resize(controls, 101)).sum(1, keepdim=True)
    return resize(coarse, SIDE)[:, 0] * boundary


def forcing(velocity, source, slots, pressure_scale):
    sx, sz, freq, delay, amplitude = source
    x, z = float(sx) / DX, float(sz) / DX
    ix, iz = int(x), int(z)
    footprint = torch.zeros_like(velocity)
    for j, wz in ((iz, 1. - z + iz), (iz + 1, z - iz)):
        for i, wx in ((ix, 1. - x + ix), (ix + 1, x - ix)):
            if 0 <= j < SIDE and 0 <= i < SIDE:
                footprint[j, i] += wx * wz
    tau2 = (torch.pi * freq * (slots * DT - delay)).square()
    pulse = (1. - 2. * tau2) * (-tau2).exp()
    return pulse[:,None,None] * (DT*velocity).square() * footprint * (1.554e-8 * (5./DX)**2 * amplitude / pressure_scale)


def wave_rows(p, indices, velocity, rhs):
    # A defect at query times, never an explicit propagation step. Exclude the outer boundary stencil.
    pm, pc, pp = (p[indices[:, i]] for i in range(3))
    center = pc[:,2:-2,2:-2]
    lap = (-pc[:,2:-2,:-4] + 16*pc[:,2:-2,1:-3] - 60*center
           + 16*pc[:,2:-2,3:-1] - pc[:,2:-2,4:] - pc[:,:-4,2:-2]
           + 16*pc[:,1:-3,2:-2] + 16*pc[:,3:-1,2:-2] - pc[:,4:,2:-2]) / 12.
    defect = (pm[:,2:-2,2:-2] - 2*center + pp[:,2:-2,2:-2]
              - (DT/DX*velocity[2:-2,2:-2]).square()*lap - rhs[:,2:-2,2:-2])
    # Overlapping four-cell averages reduce the point-source fine/coarse mismatch.
    return F.avg_pool2d(defect[:, None], 4, stride=3)[:,0]


def read_initial(part, medium, shot):
    path = part.directory((medium, int(shot))) / "pressure.npy"
    archive = np.load(path, mmap_mode="r", allow_pickle=False)
    if archive.shape != (801, SIDE, SIDE):
        raise ValueError(f"Invalid initial-snapshot archive: {path}")
    return np.array(archive[:2], copy=True)


@dataclass
class Shot:
    medium: str
    shot: int
    velocity: torch.Tensor
    source: torch.Tensor
    context: object
    features: torch.Tensor


@dataclass
class Support:
    shot: Shot
    columns: torch.Tensor
    base: torch.Tensor
    triples: torch.Tensor
    rhs: torch.Tensor
    initial: torch.Tensor
    wave_scale: torch.Tensor
    initial_scale: torch.Tensor


class Engine:
    def __init__(self, device, basis_kind="absolute"):
        from experiment_setup import Experiment
        from fast_e200_readout import FastE200Readout
        from two_model_partition import TwoModelPartition
        start = perf_counter()
        self.device = torch.device(device)
        self.basis_kind=basis_kind
        self.instance_damping=1.
        self.part = TwoModelPartition(ROOT / "manifests/two_model_validation_20261123_v1.json")
        state = json.loads(CHECKPOINT.with_name("status.json").read_bytes())
        if state["step"] != 16200 or state["state"] != "COMPLETE" or Path(state["checkpoint"]) != CHECKPOINT:
            raise ValueError("Incorrect Tianhe formal checkpoint")
        exp = Experiment(ROOT.parent.parent, ROOT, validation_partition=self.part)
        self.frozen = FastE200Readout(exp, CHECKPOINT, ROOT / "manifests/evaluation_panels.json", self.device)
        if self.frozen.step != 16200 or self.frozen.pressure_time_context_mode != "source_phase_v1":
            raise ValueError("Incorrect 16200 pressure architecture")
        self.scale = float(self.frozen.scale)
        self.matrix = self.frozen.observation.matrix.detach().to(self.device)
        if tuple(self.matrix.shape) != (4*SIDE, SIDE):
            raise ValueError("Incorrect receiver map")
        x = torch.arange(SIDE, device=self.device, dtype=torch.float32)
        taper = (torch.minimum(x, SIDE-1-x)/3).clamp(0, 1)
        self.boundary = taper[:,None] * taper[None,:]
        self.checkpoint = str(CHECKPOINT)
        self.sync()
        self.load_seconds = perf_counter() - start

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def zero(self):
        return torch.zeros(1, CHANNELS, CTRL, CTRL, device=self.device)

    def observe(self, pressure):
        return pressure[:, :4].reshape(len(pressure), 4*SIDE) @ self.matrix.to(pressure)

    @torch.no_grad()
    def shot(self, medium, shot):
        row = self.part.models[medium]
        velocity = self.tensor(np.load(self.part.root / row["velocity_path"], allow_pickle=False))
        if velocity.shape != (SIDE,SIDE):
            raise ValueError("Expected the native 10 m velocity")
        source = self.tensor(self.part.source_table[int(shot)])
        context = self.frozen.encode(velocity, source[None])
        return Shot(medium, int(shot), velocity, source, context, make_features(context.coefficients.local, velocity))

    @torch.no_grad()
    def block(self, shot, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        full, archived_trace = self.frozen.decode_full(shot.context, ids)
        columns = basis(shot.context.coefficients.local, ids,self.basis_kind)
        return full[0].detach(), columns.detach(), archived_trace[0].detach()

    @torch.no_grad()
    def support(self, medium, sid):
        shot = self.shot(medium, sid)
        # The known source adds three collocation times around its maximum.
        f, delay = self.part.source_table[sid, 2:4]
        centers = sorted(set([12,37,69,99,122,148,158,174,193,209,228,245,273,320,
                              365,401,478,590,712,794]+[int(np.clip(round((delay+i/f)/DT),1,799)) for i in (-.5,0,.5)]))
        triples = np.array(centers)[:,None] + np.arange(-1,2)
        ids = np.unique(np.r_[0,1,triples.ravel()])
        sub = [self.block(shot, ids[i:i+16]) for i in range(0,len(ids),16)]
        base = torch.cat([s[0] for s in sub])
        columns = torch.cat([s[1] for s in sub])
        idx = torch.as_tensor(np.searchsorted(ids,triples),device=self.device)
        source = forcing(shot.velocity, shot.source, self.tensor(centers), self.scale)
        r = wave_rows(base,idx,shot.velocity,source)
        rms = r.square().mean((1,2),keepdim=True).sqrt()
        norm = rms.clamp_min(.08*rms.max().clamp_min(1e-8))
        initial = self.tensor(read_initial(self.part,medium,sid)) / self.scale
        initial_scale = base.square().mean().sqrt().clamp_min(1e-6)
        return Support(shot,columns,base,idx,source,initial,norm,initial_scale)

    def equation(self, support, mean, scales, a):
        p = support.base + pressure_change(support.columns, mean + instance_delta(scales,a), self.boundary)
        wave = wave_rows(p,support.triples,support.shot.velocity,support.rhs) / support.wave_scale
        initial = (p[:2] - support.initial) / support.initial_scale
        return torch.cat((wave.flatten() / wave.numel()**.5, initial.flatten() / initial.numel()**.5))

    def solve(self, head, supports, steps, *, outer_grad=False):
        if len(supports) != 2 or supports[0].shot.medium != supports[1].shot.medium or supports[0].shot.shot == supports[1].shot.shot:
            raise ValueError("Adaptation needs two distinct shots from one medium")
        with torch.enable_grad():
            parameters = [head(s.shot.features) for s in supports]
            def residual(a):
                rows = [self.equation(s,mu,scale,a) for s,(mu,scale) in zip(supports,parameters)]
                return torch.cat(rows) / 2**.5
            a = self.zero().requires_grad_()
            for _ in range(steps):
                if not outer_grad:
                    a = a.detach().requires_grad_()
                r = residual(a)
                loss = .5*(r.square().sum() + RIDGE*a.square().mean())
                grad, = torch.autograd.grad(loss, a, create_graph=outer_grad)
                # Nodewise normalization is a positive preconditioner. Bound the trial to a unit ball.
                norm = grad.square().sum(1,keepdim=True).add(1e-24).sqrt()
                direction = -grad / (norm + .1*norm.mean().clamp_min(1e-12))
                trial = a + direction
                trial = trial / trial.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
                direction = trial - a
                # Exact minimizer along this bounded segment for the sampled linear equation objective.
                dr = residual(trial) - r
                alpha = (-(r @ dr + RIDGE*(a*direction).mean()) /
                         (dr @ dr + RIDGE*direction.square().mean()).clamp_min(1e-20)).clamp(0.,1.)
                a = a + self.instance_damping*alpha*direction
        return a if outer_grad else a.detach()

    def adapt(self, head, medium, support_shots, steps):
        with torch.inference_mode(False):
            if steps == 0:
                return self.zero()
            return self.solve(head, [self.support(medium,int(i)) for i in support_shots], steps)

    @torch.no_grad()
    def predict(self, head, medium, shot, coefficients):
        data = self.shot(medium,shot)
        mean, scale = head(data.features)
        controls = mean + instance_delta(scale,coefficients)
        for lo in range(0,801,32):
            hi = min(801,lo+32)
            base, columns, _ = self.block(data,torch.arange(lo,hi,device=self.device))
            pressure = base + pressure_change(columns, controls, self.boundary)
            yield lo,hi,pressure*self.scale,self.observe(pressure)*self.scale
