"""W64 spatial-FiLM readout for the E38 MacroStepSCNO checkpoint."""

from __future__ import annotations

from hashlib import sha256
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


E38_MANIFEST_SHA256 = "4898c6520a60a7ea4e4eac0f1104f34e11f9642da687329a18b69f1766bf98a3"
E38_DEFAULT_DIR = Path(os.environ.get("MLENO_E38_CHECKPOINT", "checkpoints/EPOCH_0038"))

from checkpoint_bundle import materialize
from macro_step_scno import DT, MacroStepSCNO, MacroStepState, ieee_product
from train_macro_step_scno import RECIPE_WEIGHTS, training_loss


def save_pt_lustre_safe(obj, path: Path) -> None:
    """Serialize through memory and atomically replace the destination path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time_ns()}")
    try:
        temporary.write_bytes(buffer.getvalue())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class SpatialFiLMReadoutHead(nn.Module):
    """Zero-at-rest spatial residual readout conditioned on medium features."""

    def __init__(self, width=64, time_modes=20, macro_steps=16):
        super().__init__()
        self.fuse = nn.Conv2d(2 * width, width, kernel_size=3, padding=1, bias=False)
        self.film = nn.Conv2d(width, width, kernel_size=1, bias=True)
        self.step_gain = nn.Parameter(torch.zeros(macro_steps, width, 1, 1))
        self.proj = nn.Conv2d(width, time_modes, kernel_size=3, padding=1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h_curr, h_prev, med_features, step_index: int, precomputed_scale=None):
        scale = (1.0 + 0.5 * torch.tanh(self.film(med_features))) if precomputed_scale is None else precomputed_scale
        x = self.fuse(torch.cat((h_curr, h_prev), dim=1))
        x = F.gelu(x * (scale + self.step_gain[step_index]))
        return self.proj(x)


def latent_projection_loss(hidden, frames, weights, target):
    """Train the spatial span against sparse native labels before time-mode tying."""
    macro = np.minimum(np.asarray(frames) // 50, 15)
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
            ridge = (.10 * diagonal.mean(dim=-1, keepdim=True)).clamp_min(1.e-4)
            diagonal.add_(ridge)
            fit = torch.linalg.solve_ex(gram, fields @ label.transpose(-1, -2)).result.transpose(-1, -2)
            energy += (label.square().sum(dim=-1) @ time_weight).sum()
        sse += ((fit @ fields - label).square().sum(dim=-1) @ time_weight).sum()
    return sse / energy.clamp_min(1.e-12)


class MacroStepSCNOW64FiLM(MacroStepSCNO):
    """E38-compatible W64 model with a zero-initialized spatial FiLM residual."""

    def __init__(self):
        super().__init__(
            macro_steps=16,
            frames_per_step=50,
            time_modes=20,
            width=64,
            spatial_modes=28,
            spectral_groups=8,
            memory_channels=16,
            source_channels=8,
            feedback_channels=8,
            activation_checkpointing=False,
            basis_version=3,
            fft_padding=False,
            architecture_version=4,
            prev_step_readout=False,
        )
        self.film_readout = SpatialFiLMReadoutHead(width=64, time_modes=20, macro_steps=16)

    def encode(self, velocity, source, *, detach_interval=None, activation_checkpointing=None, feedback=None):
        """Encode native pressure exactly as the parent, with the FiLM readout added."""
        if velocity.ndim == 3:
            velocity = velocity[:, None]
        if (velocity.ndim != 4 or velocity.shape[1] != 1 or source.shape != (len(velocity), 5)
                or min(velocity.shape[-2:]) < 2 * self.spatial_modes):
            raise ValueError("Expected velocity grids [B,201,201] or [B,1,201,201] and sources [B,5]")
        if detach_interval is not None and detach_interval < 1:
            raise ValueError("The truncated gradient interval must be positive")
        batch, _, height, width = velocity.shape
        if feedback is not None and feedback.shape != (batch, self.macro_steps, self.feedback_channels, height, width):
            raise ValueError("Expected one native PDE-feedback map per macro step")
        source = source.to(velocity)
        medium, film = self._medium(velocity)
        if getattr(self, "_use_channels_last", False) and medium.is_cuda:
            medium = medium.contiguous(memory_format=torch.channels_last)
            film = film.contiguous(memory_format=torch.channels_last)
        features = self.medium_encoder(medium)
        scales = self.operator.medium_scales(torch.cat((features, film), dim=1))
        injection, source_projection = self._source_maps(source, (height, width))
        recompute = self.activation_checkpointing if activation_checkpointing is None else activation_checkpointing
        return self._encode_latent(features, scales, injection, source_projection, feedback,
                                   detach_interval, recompute)

    @staticmethod
    def _should_recompute(recompute, index: int) -> bool:
        if not recompute:
            return False
        if recompute is True:
            return True
        if recompute == "even":
            return index % 2 == 0
        if recompute == "every4":
            return index % 4 == 0
        if recompute == "3of4":
            return index % 4 != 3
        return True

    def _encode_latent(self, features, scales, injection, projection, feedback, detach_interval, recompute):
        from torch.utils.checkpoint import checkpoint

        hidden = torch.zeros_like(features)
        decay = self.operator.step_decay.sigmoid().to(features)
        anchor = features.new_zeros((len(features), 2, *features.shape[-2:]))
        coefficients, anchors = [], []
        operator = (getattr(self, "_compiled_training_operator", None)
                    if self.training and torch.is_grad_enabled()
                    and len(features) == getattr(self, "_compiled_training_batch", None) else None)
        if operator is None:
            operator = self.operator
        film_scale = 1.0 + 0.5 * torch.tanh(self.film_readout.film(features))
        capture_hidden = getattr(self, "_capture_hidden_list", None)
        film_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.film_readout.parameters())
        op_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.operator.parameters())
        for index in range(self.macro_steps):
            if index and detach_interval is not None and index % detach_interval == 0:
                hidden, anchor = hidden.detach(), anchor.detach()
            prev_hidden = hidden
            forcing = None
            if index * DT * self.frames_per_step < .5:
                forcing = (injection[:, :, None] * projection[:, index, None, :, None, None]).flatten(1, 2)
                forcing = forcing.to(features)
            defect = None if feedback is None else feedback[:, index].to(features)
            args = (hidden, forcing, defect, decay, scales)
            if self._should_recompute(recompute, index) and op_grad:
                amplitude, hidden = checkpoint(operator, *args, use_reentrant=False)
            else:
                amplitude, hidden = operator(*args)
            if capture_hidden is not None:
                capture_hidden.append(hidden)
            amplitude = amplitude + F.conv2d(hidden, self.macro_readout_delta[index, :, :, None, None])
            if film_grad and (bool(recompute) or features.is_cuda):
                amplitude = amplitude + checkpoint(
                    self.film_readout, hidden, prev_hidden, features, index, film_scale, use_reentrant=False)
            else:
                amplitude = amplitude + self.film_readout(hidden, prev_hidden, features, index, film_scale)
            amplitude = F.pad(amplitude[:, :, 1:], (0, 0, 1, 0))
            anchors.append(anchor)
            coefficients.append(amplitude)
            anchor = amplitude[:, :2]
        return MacroStepState(tuple(coefficients), tuple(anchors), anchor[:, 0], 4. * anchor[:, 1])

    @classmethod
    def from_e38_checkpoint(cls, checkpoint_dir=E38_DEFAULT_DIR, device="cpu"):
        checkpoint_dir = Path(checkpoint_dir)
        manifest_path = checkpoint_dir / "MANIFEST.json"
        actual_sha256 = sha256(manifest_path.read_bytes()).hexdigest()
        if actual_sha256 != E38_MANIFEST_SHA256:
            raise ValueError(f"Unexpected E38 MANIFEST.json SHA256: {actual_sha256}")
        with TemporaryDirectory(prefix="scno-e38-weights-") as scratch:
            materialize(checkpoint_dir, Path(scratch), members=("weights.zip",))
            state = torch.load(Path(scratch) / "weights.zip", map_location="cpu", weights_only=True)
        model = cls()
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(state) != 68 or any(not name.startswith("film_readout.") for name in missing) or unexpected:
            raise ValueError(f"Unexpected E38 state-dict coverage: missing={missing}, unexpected={unexpected}")
        if set(state) - set(model.state_dict()):
            raise ValueError("E38 checkpoint contains keys absent from the W64 FiLM model")
        if model.film_readout.proj.weight.count_nonzero().item() != 0:
            raise ValueError("The spatial projection must remain exactly zero after loading E38")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if parameter_count > 11_200_000:
            raise ValueError(f"W64 FiLM model exceeds the parameter budget: {parameter_count}")
        destination = torch.device(device)
        model.to(device=destination,
                 memory_format=torch.channels_last if destination.type == "cuda" else torch.contiguous_format)
        return model

    def set_stage(self, stage: str):
        """Select the readout-only or fully unfrozen optimization stage."""
        if stage not in ("stage_a", "stage_b"):
            raise ValueError("Expected stage_a or stage_b")
        for parameter in self.parameters():
            parameter.requires_grad_(stage == "stage_b")
        if stage == "stage_a":
            for parameter in self.film_readout.parameters():
                parameter.requires_grad_(True)
            self.macro_readout_delta.requires_grad_(True)

    def make_param_groups(self, stage: str, base_lr: float, weight_decay: float = 1e-4):
        """Return AdamW groups restricted to parameters trainable in ``stage``."""
        self.set_stage(stage)
        multipliers = {"readout": 1.0, "propagation": 0.5, "recurrent_gain": 0.2}
        groups = {}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if (name.startswith("film_readout.") or name in ("macro_readout_delta", "macro_prev_readout_delta")
                    or name.startswith(("operator.coefficients.", "operator.src_in.", "operator.fb_in."))
                    or name == "operator.src_gain"):
                group = "readout"
            elif name == "operator.step_decay" or name.endswith(".mix.weight"):
                group = "recurrent_gain"
            else:
                group = "propagation"
            groups.setdefault(group, []).append(parameter)
        return [
            {"params": groups[group], "name": group, "lr_multiplier": multipliers[group],
             "lr": base_lr * multipliers[group], "weight_decay": weight_decay}
            for group in ("readout", "propagation", "recurrent_gain") if group in groups
        ]


def _window_relative(prediction, target, ids, weights, lo, hi):
    mask = ((ids >= lo) & (ids < hi)).to(torch.float32)
    if not bool(mask.any()):
        return prediction.new_zeros(())
    sse = (prediction.float() - target.float()).square().sum(dim=(-1, -2))
    energy = target.float().square().sum(dim=(-1, -2))
    full_energy = (energy * weights).sum(dim=1).clamp_min(1.e-12)
    numerator = (sse * mask * weights).sum(dim=1)
    denominator = (energy * mask * weights).sum(dim=1)
    return (numerator / denominator.maximum(.01 * full_energy).clamp_min(1.e-12)).mean()


def _surface_receiver_loss(prediction, measured, matrix, ids, weights):
    mask = ((ids >= 150) & (ids < 400)).to(torch.float32)
    if not bool(mask.any()):
        return prediction.new_zeros(()), prediction.new_zeros(())
    traces = ieee_product(prediction[:, :, :4].flatten(2).float(), matrix.float())
    measured = measured.to(device=traces.device, dtype=traces.dtype)
    if measured.ndim == 2:
        measured = measured.unsqueeze(0).expand(traces.shape[0], -1, -1)
    error = (traces - measured).square().sum(dim=-1)
    energy = measured.square().sum(dim=-1)
    full_energy = (energy * weights).sum(dim=1).clamp_min(1.e-12)
    l2 = ((error * mask * weights).sum(dim=1)
          / (energy * mask * weights).sum(dim=1).maximum(.01 * full_energy).clamp_min(1.e-12)).mean()
    dot = (traces * measured).sum(dim=-1)
    prediction_energy = traces.square().sum(dim=-1)
    dot_sum = (dot * mask * weights).sum(dim=1)
    prediction_sum = (prediction_energy * mask * weights).sum(dim=1)
    measured_sum = (energy * mask * weights).sum(dim=1)
    correlation = dot_sum / (prediction_sum.clamp_min(1.e-12) * measured_sum.clamp_min(1.e-12)).sqrt()
    return l2, (1. - correlation).mean()


def w64_film_loss(prediction, target, slots, weights, matrix, measured, *, epoch, recipe_weights,
                  source_supervision, hidden=None, spatial_projection_weight=0.10):
    """Native pressure loss plus spatial-projection and multipath receiver terms."""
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
        tail_override=0.0,
        v5w_formal=True,
    )
    ids = torch.as_tensor(slots, device=prediction.device)
    frame_weights = torch.as_tensor(weights, device=prediction.device, dtype=torch.float32)[None]

    if hidden is not None and spatial_projection_weight > 0:
        spatial = latent_projection_loss(
            hidden,
            slots.detach().cpu().numpy() if torch.is_tensor(slots) else np.asarray(slots),
            weights.detach().cpu().numpy() if torch.is_tensor(weights) else np.asarray(weights),
            target,
        )
        total_loss = total_loss + spatial_projection_weight * spatial
        terms["spatial_projection"] = spatial

    multipath = []
    for lo, hi in ((150, 250), (250, 400)):
        value = _window_relative(prediction, target, ids, frame_weights, lo, hi)
        terms[f"multipath_{lo}_{hi}"] = value
        multipath.append(value)
    multipath_mean = torch.stack(multipath).mean()
    terms["multipath_150_400"] = multipath_mean
    total_loss = total_loss + .25 * multipath_mean

    surface_l2, surface_correlation = _surface_receiver_loss(prediction, measured, matrix, ids, frame_weights)
    terms["surface_receiver_multipath_l2"] = surface_l2
    terms["surface_receiver_multipath_correlation"] = surface_correlation
    total_loss = total_loss + .15 * (surface_l2 + surface_correlation)
    return total_loss, terms
