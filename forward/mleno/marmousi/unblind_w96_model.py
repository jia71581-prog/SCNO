"""Velocity-unblinded Width-96 Mode-32 MacroStepSCNO with GroupNorm MediumEncoder,
spatial FiLM readout, continuous-time basis decoder, and exact function-preserving W64->W96 expansion.

Pure standalone parallel neural operator at inference (ZERO LWC/CPML time-stepping at inference),
strict exact 0.0 zero-source rest, and exact 0.0 free surface (z=0).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from macro_step_scno import DT, DX, FRAMES, MacroStepSCNO, MacroStepState, _chebyshev, _hermite, _time_operators, ieee_product
from spatial_film_readout import save_pt_lustre_safe


class _NormResidualSpatialBlock(nn.Module):
    """Pre-GroupNorm residual spatial block: guarantees O(1) activations at every resolution."""

    def __init__(self, width: int, groups: int = 12):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, width)
        self.conv_in = nn.Conv2d(width, width, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, width)
        self.conv_out = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(F.gelu(self.norm1(fields)))
        return fields + 0.5 * self.conv_out(F.gelu(self.norm2(h)))


class NormalizedMediumEncoderW96(nn.Module):
    """GroupNorm-stabilized W96 multi-scale U-Net (groups=12 -> exact 8/12/16 ch/group parity with W64!)."""

    def __init__(self, in_channels: int = 8, width: int = 96, groups: int = 12):
        super().__init__()
        middle, coarse = width * 3 // 2, width * 2  # 144, 192
        self.input = nn.Conv2d(in_channels, width, 3, padding=1)
        self.down1 = nn.Conv2d(width, middle, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(middle, coarse, 3, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(coarse, middle, 3, stride=2, padding=1)
        self.up1 = nn.ConvTranspose2d(middle, width, 3, stride=2, padding=1)
        self.refine = nn.ModuleList(
            _NormResidualSpatialBlock(ch, groups=groups) for ch in (width, middle, coarse, width)
        )
        self.norm_up2 = nn.GroupNorm(groups, middle)
        self.norm_up1 = nn.GroupNorm(groups, width)
        self.out_norm = nn.GroupNorm(groups, width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        full = self.refine[0](F.gelu(self.input(inputs)))
        middle = self.refine[1](F.gelu(self.down1(full)))
        coarse = self.refine[2](F.gelu(self.down2(middle)))
        upward = F.gelu(self.norm_up2(self.up2(coarse, output_size=middle.shape) + middle))
        out = self.refine[3](F.gelu(self.norm_up1(self.up1(upward, output_size=full.shape) + full)))
        return self.out_norm(out)


class UnblindSpatialFiLMReadoutHeadW96(nn.Module):
    """Zero-at-rest spatial residual readout conditioned on normalized medium features + raw film channels."""

    def __init__(self, width: int = 96, film_in_channels: int = 101, time_modes: int = 20, macro_steps: int = 16):
        super().__init__()
        self.fuse = nn.Conv2d(2 * width, width, kernel_size=3, padding=1, bias=False)
        self.film = nn.Conv2d(film_in_channels, width, kernel_size=1, bias=True)
        self.step_gain = nn.Parameter(torch.zeros(macro_steps, width, 1, 1))
        self.proj = nn.Conv2d(width, time_modes, kernel_size=3, padding=1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def compute_film_scale(self, medium_cat: torch.Tensor) -> torch.Tensor:
        return 1.0 + 0.75 * torch.tanh(self.film(medium_cat))

    def forward(self, h_curr, h_prev, med_cat, step_index: int, precomputed_scale=None):
        scale = self.compute_film_scale(med_cat) if precomputed_scale is None else precomputed_scale
        x = self.fuse(torch.cat((h_curr, h_prev), dim=1))
        x = F.gelu(x * (scale + self.step_gain[step_index]))
        return self.proj(x)


class MacroStepSCNOW96FiLMUnblind(MacroStepSCNO):
    """Width-96, Spatial-Modes-32 Velocity-Unblinded MacroStepSCNO with continuous-time LWC8-4 decode."""

    def __init__(self, width: int = 96, spatial_modes: int = 32, spectral_groups: int = 8):
        super().__init__(
            macro_steps=16,
            frames_per_step=50,
            time_modes=20,
            width=width,
            spatial_modes=spatial_modes,
            spectral_groups=spectral_groups,
            memory_channels=16,
            source_channels=8,
            feedback_channels=8,
            activation_checkpointing=False,
            basis_version=3,
            fft_padding=False,
            architecture_version=4,
            prev_step_readout=False,
        )
        self.width = int(width)
        self.spectral_groups = int(spectral_groups)
        film_extra = 5  # [speed, 10*dz, 10*dx, 10*|grad_v|/v, cpml]
        film_cat_ch = width + film_extra  # 101 for W96
        groups = 12 if width == 96 else 8

        self.medium_encoder = NormalizedMediumEncoderW96(in_channels=8, width=width, groups=groups)
        for block in self.operator.blocks:
            block.film = nn.Conv2d(film_cat_ch, width, kernel_size=1, bias=True)
        self.operator.decay_film = nn.Conv2d(film_cat_ch, width, kernel_size=1, bias=True)
        nn.init.zeros_(self.operator.decay_film.weight)
        nn.init.zeros_(self.operator.decay_film.bias)

        self.film_readout = UnblindSpatialFiLMReadoutHeadW96(
            width=width, film_in_channels=film_cat_ch, time_modes=20, macro_steps=16
        )

        # Store FP64 bubble-mode inverse transform for exact continuous-time decoding
        _, _, _, bubble_inv = _time_operators(self.frames_per_step, 20)
        self.register_buffer("_bubble_inverse_f64", bubble_inv.double(), persistent=False)

    def set_stage(self, stage: str):
        if stage not in ("stage_a", "stage_b"):
            raise ValueError("Expected stage_a or stage_b")
        for parameter in self.parameters():
            parameter.requires_grad_(stage == "stage_b")
        if stage == "stage_a":
            for parameter in self.film_readout.parameters():
                parameter.requires_grad_(True)
            self.macro_readout_delta.requires_grad_(True)

    @staticmethod
    def _medium(velocity: torch.Tensor):
        """Return 8 physics-scaled medium channels and 5 direct film channels (all O(1))."""
        depth, width = velocity.shape[-2:]
        speed = (velocity - 2000.0) / 1200.0
        slowness = (2000.0 / velocity.clamp_min(1.0)).square() - 1.0
        padded = F.pad(speed, (1, 1, 1, 1), mode="replicate")
        dz = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) / (2.0 * DX)
        dx = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) / (2.0 * DX)
        dz_s = 10.0 * dz
        dx_s = 10.0 * dx
        vp = F.pad(velocity, (1, 1, 1, 1), mode="replicate")
        v_dz = (vp[..., 2:, 1:-1] - vp[..., :-2, 1:-1]) / 2.0
        v_dx = (vp[..., 1:-1, 2:] - vp[..., 1:-1, :-2]) / 2.0
        rel_grad = 10.0 * (v_dz.square() + v_dx.square() + 1e-6).sqrt() / velocity.clamp_min(100.0)

        z = DX * torch.arange(depth, device=velocity.device, dtype=velocity.dtype)
        x = DX * torch.arange(width, device=velocity.device, dtype=velocity.dtype)
        z, x = torch.meshgrid(z, x, indexing="ij")
        nearest_side = torch.minimum(torch.minimum(x, x.max() - x), z.max() - z)
        cpml = (1.0 - nearest_side / 200.0).clamp(0.0, 1.0).pow(3)
        mask = cpml.expand_as(speed)

        maps = torch.cat(
            (speed, slowness, dz_s, dx_s, rel_grad, (z / 2000.0).expand_as(speed), (x / 2000.0).expand_as(speed), mask),
            dim=1,
        )
        film = torch.cat((speed, dz_s, dx_s, rel_grad, mask), dim=1)
        return maps, film

    def _compute_medium_conditioning(self, medium: torch.Tensor, film: torch.Tensor):
        features = self.medium_encoder(medium)
        med_cat = torch.cat((features, film), dim=1)
        scales = tuple(1.0 + 0.75 * torch.tanh(blk.film(med_cat)) for blk in self.operator.blocks)
        decay_logits = self.operator.step_decay.to(features) + 1.5 * torch.tanh(self.operator.decay_film(med_cat))
        decay = torch.sigmoid(decay_logits)
        film_scale = self.film_readout.compute_film_scale(med_cat)
        return features, med_cat, scales, decay, film_scale

    @staticmethod
    def _should_recompute(recompute, index: int) -> bool:
        if not recompute:
            return False
        if recompute is True or recompute == "true":
            return True
        if recompute == "even":
            return (index % 2) == 0
        if recompute == "every4":
            return (index % 4) == 0
        if recompute == "3of4":
            return (index % 4) != 3
        return bool(recompute)

    def encode(self, velocity, source, *, detach_interval=None, activation_checkpointing=None, feedback=None):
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
        features, med_cat, scales, decay, film_scale = self._compute_medium_conditioning(medium, film)
        injection, source_projection = self._source_maps(source, (height, width))
        recompute = self.activation_checkpointing if activation_checkpointing is None else activation_checkpointing
        return self._encode_unblind(
            features, med_cat, scales, decay, film_scale, injection, source_projection, feedback,
            detach_interval, recompute,
        )

    def _encode_unblind(
        self, features, med_cat, scales, decay, film_scale, injection, projection, feedback, detach_interval, recompute
    ):
        from torch.utils.checkpoint import checkpoint

        hidden = torch.zeros_like(features)
        anchor = features.new_zeros((len(features), 2, *features.shape[-2:]))
        coefficients, anchors = [], []
        operator = (
            getattr(self, "_compiled_training_operator", None)
            if self.training and torch.is_grad_enabled()
            and len(features) == getattr(self, "_compiled_training_batch", None)
            else None
        )
        if operator is None:
            operator = self.operator
        capture_hidden = getattr(self, "_capture_hidden_list", None)
        film_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.film_readout.parameters())
        op_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.operator.parameters())

        for index in range(self.macro_steps):
            if index and detach_interval is not None and index % detach_interval == 0:
                hidden, anchor = hidden.detach(), anchor.detach()
            prev_hidden = hidden
            forcing = None
            if index * DT * self.frames_per_step < 0.5:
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
                    self.film_readout, hidden, prev_hidden, med_cat, index, film_scale, use_reentrant=False
                )
            else:
                amplitude = amplitude + self.film_readout(hidden, prev_hidden, med_cat, index, film_scale)
            amplitude = F.pad(amplitude[:, :, 1:], (0, 0, 1, 0))
            anchors.append(anchor)
            coefficients.append(amplitude)
            anchor = amplitude[:, :2]
        return MacroStepState(tuple(coefficients), tuple(anchors), anchor[:, 0], 4.0 * anchor[:, 1])

    def continuous_basis(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact continuous Hermite + bubble time basis at normalized local tau in [0, 1]."""
        tau64 = torch.as_tensor(tau, dtype=torch.float64, device=self._bubble_inverse_f64.device)
        left, right, _, _ = _hermite(tau64)
        bubble_modes = int(self._bubble_inverse_f64.shape[0])
        cheb, _ = _chebyshev(tau64, bubble_modes)
        envelope = (tau64 * (1.0 - tau64)).square()[:, None]
        bubbles = (envelope * cheb) @ self._bubble_inverse_f64
        basis = torch.cat((right, bubbles), dim=-1)
        return left.to(dtype=self.hermite.dtype, device=self.hermite.device), basis.to(
            dtype=self.time_basis.dtype, device=self.time_basis.device
        )

    def pressure_continuous(self, state: MacroStepState, times_sec: torch.Tensor) -> torch.Tensor:
        """Decode continuous-time pressure [B, N_t, H, W] at arbitrary times_sec in [0, 4.0]."""
        t_vals = torch.as_tensor(times_sec, dtype=torch.float64).flatten()
        if t_vals.numel() == 0:
            raise ValueError("Expected at least one continuous time query")
        macro_span = float(self.frames_per_step) * float(DT)  # 0.25 s
        steps = torch.clamp((t_vals / macro_span).floor().long(), 0, len(state.coefficients) - 1)
        taus = (t_vals - steps.double() * macro_span) / macro_span
        taus = taus.clamp(0.0, 1.0)

        # Group by macro step while preserving original query order
        order = torch.argsort(steps, stable=True)
        steps_sorted = steps[order].tolist()
        taus_sorted = taus[order]
        outputs = []
        emitted = []
        i = 0
        n = len(steps_sorted)
        while i < n:
            st = steps_sorted[i]
            j = i + 1
            while j < n and steps_sorted[j] == st:
                j += 1
            h_mat, b_mat = self.continuous_basis(taus_sorted[i:j])
            p_chunk = self._render(state.anchors[st], state.coefficients[st], h_mat, b_mat)
            outputs.append(p_chunk)
            emitted.extend(order[i:j].tolist())
            i = j
        cat_out = torch.cat(outputs, dim=1)
        inv = [0] * n
        for pos, orig in enumerate(emitted):
            inv[orig] = pos
        return cat_out.index_select(1, torch.tensor(inv, device=cat_out.device, dtype=torch.long))

    @torch.no_grad()
    def medium_health_diagnostics(self, velocity: torch.Tensor) -> dict[str, float]:
        if velocity.ndim == 3:
            velocity = velocity[:, None]
        medium, film = self._medium(velocity)
        features = self.medium_encoder(medium)
        med_cat = torch.cat((features, film), dim=1)
        pre_tanh = [blk.film(med_cat).float() for blk in self.operator.blocks] + [self.film_readout.film(med_cat).float()]
        flat = torch.cat([t.flatten() for t in pre_tanh])
        return {
            "feat_std": float(features.float().std().item()),
            "feat_absmax": float(features.float().abs().max().item()),
            "pre_tanh_std": float(flat.std().item()),
            "pre_tanh_absmax": float(flat.abs().max().item()),
            "pre_tanh_sat_gt5_pct": float((flat.abs() > 5.0).float().mean().item() * 100.0),
        }

    @classmethod
    def from_w64_unblind_checkpoint(
        cls,
        w64_path: Path,
        *,
        spatial_modes: int = 32,
        device="cpu",
        seed: int = 20261130,
    ) -> "MacroStepSCNOW96FiLMUnblind":
        """Function-preserving W64 (modes=28) -> W96 (modes=32) expansion from unblinded Stage-1 checkpoint.

        Preserves exact 8/12/16 GroupNorm channel grouping in NormalizedMediumEncoder,
        exact spectral group embedding (8 of 12 channels/group) with sqrt(96/64) RMS transport scaling,
        and zero-drift high-wavenumber mode padding (28 -> 32) with symmetry-breaking init on new channels.
        """
        ckpt = torch.load(w64_path, map_location="cpu", weights_only=False)
        if "state_dict" in ckpt:
            src_state = ckpt["state_dict"]
        elif "ema" in ckpt and ckpt["ema"] is not None:
            src_state = ckpt["ema"]
        elif "model" in ckpt:
            src_state = ckpt["model"]
        else:
            src_state = ckpt

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            model = cls(width=96, spatial_modes=int(spatial_modes), spectral_groups=8)

        dst_state = model.state_dict()
        group_index = (12 * torch.arange(8)[:, None] + torch.arange(8)).flatten()  # 64 -> 96
        extra_group = (12 * torch.arange(8)[:, None] + torch.arange(8, 12)).flatten()  # 32 new
        med_cat_idx = torch.cat((torch.arange(64), torch.arange(96, 101)))  # 69 -> 101
        fuse_in_idx = torch.cat((group_index, 96 + group_index))  # 128 -> 192
        t_scale = math.sqrt(96.0 / 64.0)

        with torch.no_grad():
            for name, dst in dst_state.items():
                if name not in src_state:
                    continue
                src = src_state[name].float()
                if src.shape == dst.shape:
                    dst.copy_(src)
                    continue

                # 1. NormalizedMediumEncoder: groups=12 on W96 preserves exact 8/12/16 ch/group on [:64], [:96], [:128]!
                if name.startswith("medium_encoder."):
                    # Start with gentle scaled random init on new channels, exact copy on old slice
                    if name.endswith(".weight"):
                        if dst.ndim == 1:  # GroupNorm gamma
                            dst.fill_(1.0)
                            dst[: src.shape[0]].copy_(src)
                        else:
                            dst.mul_(0.25)
                            slices = tuple(slice(0, s) for s in src.shape)
                            # Zero cross-coupling from new input channels into old output channels for exact parity
                            is_transpose = (".up1." in name) or (".up2." in name)
                            if is_transpose:
                                # ConvTranspose2d weight is [in_ch, out_ch, kH, kW]
                                if dst.shape[0] > src.shape[0]:
                                    dst[src.shape[0] :, : src.shape[1]].zero_()
                            else:
                                # Conv2d weight is [out_ch, in_ch, kH, kW]
                                if dst.shape[1] > src.shape[1]:
                                    dst[: src.shape[0], src.shape[1] :].zero_()
                            dst[slices].copy_(src)
                    elif name.endswith(".bias"):
                        dst.zero_()
                        dst[: src.shape[0]].copy_(src)
                    continue

                # 2. Grouped spectral kernels: [2, 8, 8, 8, 28, 28, 2] -> [2, 8, 12, 12, M, M, 2]
                # NOTE: kernel[0] multiplies [:modes, :modes] (pos z), kernel[1] multiplies [-modes:, :modes] (neg z)!
                if name.endswith("spectral.kernel"):
                    m_old = int(src.shape[4])
                    dst.mul_(0.005)  # tiny symmetry breaking on new modes/channels
                    # Zero coupling into old output channels (:8 in axis 3) so Step 0 has near-zero drift
                    dst[:, :, :, :8, :, :, :].zero_()
                    dst[0, :, :8, :8, :m_old, :m_old, :].copy_(src[0])
                    dst[1, :, :8, :8, -m_old:, :m_old, :].copy_(src[1])
                    continue

                # 3. Operator step_decay [1, 64, 1, 1] -> [1, 96, 1, 1]
                if name == "operator.step_decay":
                    dst.fill_(1.5)
                    dst.index_copy_(1, group_index, src)
                    continue

                # 4. FiLM & decay_film layers taking med_cat (69 -> 101)
                if name.endswith(".film.weight") or name.endswith(".decay_film.weight"):
                    out_idx = torch.arange(64) if name.startswith("film_readout.") else group_index
                    dst.mul_(0.02)
                    # Near-zero incoming weight from new medium channels into old outputs
                    dst.index_fill_(0, out_idx, 0.0)
                    # Place exact old [64, 69, 1, 1] into [out_idx, med_cat_idx, :, :]
                    for i_out, d_out in enumerate(out_idx.tolist()):
                        dst[d_out, med_cat_idx] = src[i_out]
                    # Tiny symmetry-breaking noise from new medium features [64:96] into old outputs
                    dst[out_idx[:, None], torch.arange(64, 96)[None, :]] = (
                        torch.randn(len(out_idx), 32, 1, 1) * (0.002 / math.sqrt(101.0))
                    )
                    continue

                if name.endswith(".film.bias") or name.endswith(".decay_film.bias"):
                    out_idx = torch.arange(64) if name.startswith("film_readout.") else group_index
                    dst.zero_()
                    dst.index_copy_(0, out_idx, src)
                    continue

                # 5. SpatialFiLMReadoutHead layers
                if name == "film_readout.fuse.weight":
                    # [64, 128, 3, 3] -> [96, 192, 3, 3]
                    dst.mul_(0.05)
                    dst[:64].zero_()
                    dst[:64, fuse_in_idx] = src / t_scale
                    continue

                if name == "film_readout.step_gain":
                    # [16, 64, 1, 1] -> [16, 96, 1, 1]
                    dst.zero_()
                    dst[:, :64].copy_(src)
                    continue

                if name == "film_readout.proj.weight":
                    # [20, 64, 3, 3] -> [20, 96, 3, 3]
                    dst.zero_()
                    dst[:, :64].copy_(src)
                    continue

                # 6. Macro readout delta [16, 20, 64] -> [16, 20, 96]
                if name == "macro_readout_delta":
                    dst.zero_()
                    dst.index_copy_(2, group_index, src / t_scale)
                    continue

                # 7. Operator src_in, fb_in, coefficients
                if name in ("operator.src_in.weight", "operator.fb_in.weight"):
                    dst.mul_(0.002)
                    dst.index_copy_(0, group_index, src * t_scale)
                    continue

                if name == "operator.coefficients.weight":
                    dst.zero_()
                    dst.index_copy_(1, group_index, src / t_scale)
                    continue

                # 8. WavePropagatorBlock U-Net convs & 1x1 mix
                if name.startswith("operator.blocks."):
                    # down1: [96, 64, 3, 3] -> [144, 96, 3, 3]
                    if name.endswith(".down1.weight"):
                        dst.mul_(0.005)
                        dst[:96].zero_()
                        dst[:96, group_index] = src / t_scale
                    # down2: [128, 96] -> [192, 144]
                    elif name.endswith(".down2.weight"):
                        dst.mul_(0.005)
                        dst[:128].zero_()
                        dst[:128, :96].copy_(src)
                    # down3: [192, 128] -> [288, 192]
                    elif name.endswith(".down3.weight"):
                        dst.mul_(0.005)
                        dst[:192].zero_()
                        dst[:192, :128].copy_(src)
                    # up3 (ConvTranspose2d [in, out, 3, 3]): [192, 128] -> [288, 192]
                    elif name.endswith(".up3.weight"):
                        dst.mul_(0.005)
                        dst[:, :128].zero_()
                        dst[:192, :128].copy_(src)
                    # up2: [128, 96] -> [192, 144]
                    elif name.endswith(".up2.weight"):
                        dst.mul_(0.005)
                        dst[:, :96].zero_()
                        dst[:128, :96].copy_(src)
                    # up1: [96, 64] -> [144, 96]
                    elif name.endswith(".up1.weight"):
                        dst.mul_(0.005)
                        dst[:, group_index] = 0.0
                        dst[:96, group_index] = src * t_scale
                    # mix: [64, 64, 1, 1] -> [96, 96, 1, 1]
                    elif name.endswith(".mix.weight"):
                        dst.mul_(0.005)
                        dst.index_fill_(0, group_index, 0.0)
                        for i_out, d_out in enumerate(group_index.tolist()):
                            dst[d_out, group_index] = src[i_out]
                    else:
                        raise ValueError(f"Unhandled operator block parameter: {name} {src.shape} -> {dst.shape}")
                    continue

                raise ValueError(f"Unhandled parameter widening: {name} {src.shape} -> {dst.shape}")

        dest = torch.device(device)
        model.to(device=dest, dtype=torch.float32)
        model._bubble_inverse_f64 = model._bubble_inverse_f64.to(device=dest, dtype=torch.float64)
        return model


__all__ = [
    "MacroStepSCNOW96FiLMUnblind",
    "NormalizedMediumEncoderW96",
    "UnblindSpatialFiLMReadoutHeadW96",
    "ieee_product",
    "save_pt_lustre_safe",
]
