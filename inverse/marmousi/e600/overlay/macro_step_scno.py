"""Shared neural macro steps with a continuous, native-grid pressure readout."""

from contextlib import contextmanager
from itertools import groupby
from math import sqrt
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


DX = 10.
DT = .005
FRAMES = 801


@contextmanager
def _precise_time_matmul(device):
    """Keep small time-basis products in IEEE FP32 even in a TF32 training run."""
    with torch.autocast(device_type=device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        matmul, convolution = torch.backends.cuda.matmul, torch.backends.cudnn
        previous = matmul.allow_tf32, convolution.allow_tf32
        try:
            matmul.allow_tf32 = False
            convolution.allow_tf32 = False
            yield
        finally:
            matmul.allow_tf32, convolution.allow_tf32 = previous


class _IEEEProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right):
        ctx.save_for_backward(left, right)
        with _precise_time_matmul(left.device):
            return left @ right

    @staticmethod
    def backward(ctx, result_grad):
        left, right = ctx.saved_tensors
        with _precise_time_matmul(left.device):
            a = (result_grad @ right.transpose(-2, -1)).sum_to_size(left.shape) if ctx.needs_input_grad[0] else None
            b = (left.transpose(-2, -1) @ result_grad).sum_to_size(right.shape) if ctx.needs_input_grad[1] else None
        return a, b


def ieee_product(left, right):
    """Use IEEE arithmetic in both passes of temporal projections and loss products."""
    if left.device.type != "cuda" or not torch.is_grad_enabled() or not (left.requires_grad or right.requires_grad):
        with _precise_time_matmul(left.device):
            return left @ right
    vector_left, vector_right = left.ndim == 1, right.ndim == 1
    result = _IEEEProduct.apply(left.unsqueeze(0) if vector_left else left,
                                right.unsqueeze(-1) if vector_right else right)
    if vector_right:
        result = result.squeeze(-1)
    return result.squeeze(-1 if vector_right else -2) if vector_left else result


class _IEEESpectralMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, modes, kernel):
        ctx.save_for_backward(modes, kernel)
        with _precise_time_matmul(modes.device):
            return torch.einsum("bgihw,giohw->bgohw", modes, kernel)

    @staticmethod
    def backward(ctx, gradient):
        modes, kernel = ctx.saved_tensors
        with _precise_time_matmul(modes.device):
            a = torch.einsum("bgohw,giohw->bgihw", gradient, kernel.conj()) if ctx.needs_input_grad[0] else None
            b = torch.einsum("bgihw,bgohw->giohw", modes.conj(), gradient) if ctx.needs_input_grad[1] else None
        return a, b


def _chebyshev(tau, modes):
    """Return T_j(2 tau - 1) and its derivative in the local time coordinate."""
    argument = 2. * tau - 1.
    values = [torch.ones_like(tau)]
    derivatives = [torch.zeros_like(tau)]
    if modes > 1:
        values.append(argument)
        derivatives.append(torch.full_like(tau, 2.))
    for _ in range(2, modes):
        values.append(2. * argument * values[-1] - values[-2])
        derivatives.append(4. * values[-2] + 2. * argument * derivatives[-1] - derivatives[-2])
    return torch.stack(values, dim=-1), torch.stack(derivatives, dim=-1)


def _bubble(tau, modes):
    values, derivatives = _chebyshev(tau, modes)
    t = tau[..., None]
    envelope = t.square() * (1. - t).square()
    envelope_slope = 2. * t * (1. - t) * (1. - 2. * t)
    return envelope * values, envelope_slope * values + envelope * derivatives


def _hermite(tau):
    remaining = 1. - tau
    left = torch.stack((remaining.square() * (1. + 2. * tau), 4. * tau * remaining.square()), dim=-1)
    right = torch.stack((tau.square() * (3. - 2. * tau), 4. * tau.square() * (tau - 1.)), dim=-1)
    left_slopes = torch.stack((-6. * tau * remaining, 4. * remaining * (1. - 3. * tau)), dim=-1)
    right_slopes = torch.stack((6. * tau * remaining, 4. * tau * (3. * tau - 2.)), dim=-1)
    return left, right, left_slopes, right_slopes


def _time_operators(frames_per_step, time_modes):
    if frames_per_step < 4 or not 3 <= time_modes <= frames_per_step + 1:
        raise ValueError("Expected two endpoint fields and at most one bubble mode per interior tau node")
    tau = torch.arange(frames_per_step + 1, dtype=torch.float64) / frames_per_step
    bubble_modes = time_modes - 2
    basis, slopes = _bubble(tau, bubble_modes)
    _, triangular = torch.linalg.qr(basis, mode="reduced")
    # Fix the signs and use one analytic transform both on and away from the tabulated grid.
    signs = triangular.diagonal().sign()
    triangular = signs[:, None] * triangular
    inverse = torch.linalg.solve_triangular(triangular, torch.eye(bubble_modes, dtype=tau.dtype), upper=True)
    left, right, _, right_slopes = _hermite(tau)
    return torch.cat((right, basis @ inverse), dim=-1), torch.cat((right_slopes[-1], slopes[-1] @ inverse)), left, inverse


def build_macro_time_basis(frames_per_step=50, time_modes=20):
    """Return right-end Hermite/bubble modes, their tau=1 derivative, and left-end modes."""
    return _time_operators(frames_per_step, time_modes)[:3]


class _ResidualSpatialBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_in = nn.Conv2d(width, width, 3, padding=1)
        self.conv_out = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, fields):
        return fields + .5 * self.conv_out(F.gelu(self.conv_in(fields)))


class MediumEncoder(nn.Module):
    """Encode seven known medium and boundary channels once per shot."""

    def __init__(self, width=64):
        super().__init__()
        middle, coarse = width * 3 // 2, width * 2
        self.input = nn.Conv2d(7, width, 3, padding=1)
        self.down1 = nn.Conv2d(width, middle, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(middle, coarse, 3, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(coarse, middle, 3, stride=2, padding=1)
        self.up1 = nn.ConvTranspose2d(middle, width, 3, stride=2, padding=1)
        self.refine = nn.ModuleList(_ResidualSpatialBlock(channels) for channels in (width, middle, coarse, width))

    def forward(self, inputs):
        full = self.refine[0](F.gelu(self.input(inputs)))
        middle = self.refine[1](F.gelu(self.down1(full)))
        coarse = self.refine[2](F.gelu(self.down2(middle)))
        upward = F.gelu(self.up2(coarse, output_size=middle.shape) + middle)
        return self.refine[3](F.gelu(self.up1(upward, output_size=full.shape) + full))


class _GroupedSpectral(nn.Module):
    def __init__(self, width, modes, groups):
        super().__init__()
        self.groups, self.modes = groups, modes
        self.pad_native = False
        group_width = width // groups
        shape = (2, groups, group_width, group_width, modes, modes, 2)
        self.kernel = nn.Parameter(torch.randn(shape) / sqrt(group_width))

    @torch.compiler.disable
    def forward(self, fields):
        # The IEEE backend guard must remain eager when the surrounding operator is compiled.
        batch, width, height, length = fields.shape
        fft_shape = (216, 216) if self.pad_native and (height, length) == (201, 201) else (height, length)
        # Explicit size in rfft2 adds zeros on the bottom/right. The spatial
        # band is kept on the chosen FFT lattice without resampling its weights.
        strict_backward = (fields.is_cuda and torch.is_grad_enabled() and torch.backends.cuda.matmul.allow_tf32)
        with _precise_time_matmul(fields.device):
            fft_input = fields.float() if fields.dtype in (torch.float16, torch.bfloat16) else fields
            spectrum = torch.fft.rfft2(fft_input, s=fft_shape, norm="ortho")
            grouped = spectrum.reshape(batch, self.groups, width // self.groups, *spectrum.shape[-2:])
            filtered = torch.zeros_like(grouped)
            kernel = torch.view_as_complex(self.kernel.to(fft_input.dtype).contiguous())
            modes = self.modes
            slices = (grouped[..., :modes, :modes], grouped[..., -modes:, :modes])
            mix = _IEEESpectralMix.apply if strict_backward else lambda a, b: torch.einsum("bgihw,giohw->bgohw", a, b)
            filtered[..., :modes, :modes] = mix(slices[0], kernel[0])
            filtered[..., -modes:, :modes] = mix(slices[1], kernel[1])
            decoded = torch.fft.irfft2(filtered.reshape_as(spectrum), s=fft_shape, norm="ortho")
        return decoded[..., :height, :length].to(fields)


class WavePropagatorBlock(nn.Module):
    """Mix the spatial spectral band with a nonperiodic three-scale spatial path."""

    def __init__(self, width=64, modes=28, groups=8):
        super().__init__()
        half, quarter, eighth = 3 * width // 2, 2 * width, 3 * width
        self.groups = groups
        self.spectral = _GroupedSpectral(width, modes, groups)
        self.down1 = nn.Conv2d(width, half, 3, stride=2, padding=1, bias=False)
        self.down2 = nn.Conv2d(half, quarter, 3, stride=2, padding=1, bias=False)
        self.down3 = nn.Conv2d(quarter, eighth, 3, stride=2, padding=1, bias=False)
        self.up3 = nn.ConvTranspose2d(eighth, quarter, 3, stride=2, padding=1, bias=False)
        self.up2 = nn.ConvTranspose2d(quarter, half, 3, stride=2, padding=1, bias=False)
        self.up1 = nn.ConvTranspose2d(half, width, 3, stride=2, padding=1, bias=False)
        self.film = nn.Conv2d(width + 4, width, 1, bias=False)
        self.mix = nn.Conv2d(width, width, 1, bias=False)

    def medium_scale(self, medium):
        return 1. + .5 * self.film(medium).tanh()

    def forward(self, carry, scale):
        grouped = carry.unflatten(1, (self.groups, -1))
        energy = grouped.float() if grouped.dtype in (torch.float16, torch.bfloat16) else grouped
        # Never amplify a small signal or introduce a nonzero offset at rest.
        gain = torch.rsqrt(1. + energy.square().mean(dim=(2, 3, 4), keepdim=True))
        fields = (grouped * gain.to(grouped)).flatten(1, 2)
        return carry + .5 * F.gelu(self.spatial_update(fields) * scale)

    def spatial_update(self, fields):
        half = F.gelu(self.down1(fields))
        quarter = F.gelu(self.down2(half))
        eighth = F.gelu(self.down3(quarter))
        upward = F.gelu(self.up3(eighth, output_size=quarter.shape) + quarter)
        upward = F.gelu(self.up2(upward, output_size=half.shape) + half)
        local = self.up1(upward, output_size=fields.shape)
        return self.mix(self.spectral(fields) + local)


class ScaleEquivariantWaveBlock(WavePropagatorBlock):
    def __init__(self, width, modes, groups):
        super().__init__(width, modes, groups)
        with torch.no_grad():
            self.spectral.kernel.mul_(.15)
            self.mix.weight.mul_(.20)

    @staticmethod
    def _normalized_fields(carry, dtype):
        signal = carry.float()
        rms = (signal.square().mean((1, 2, 3), keepdim=True) + 1.e-6).sqrt()
        return (signal / rms).to(dtype), rms

    @staticmethod
    def _limited_update(carry, rms, spatial, scale, dtype):
        signal = carry.float()
        update = spatial * scale
        candidate = signal + update.float() * rms
        candidate_rms = (candidate.square().mean((1, 2, 3), keepdim=True) + 1.e-6).sqrt()
        relative_gain = (1.08 * rms / candidate_rms).clamp_max(1.)
        return (candidate * relative_gain).to(dtype)

    def forward(self, carry, scale, remat_pointwise=False):
        dtype = carry.dtype
        if remat_pointwise:
            fields, rms = checkpoint(self._normalized_fields, carry, dtype,
                                     use_reentrant=False, preserve_rng_state=False)
            spatial = self.spatial_update(fields)
            return checkpoint(self._limited_update, carry, rms, spatial, scale, dtype,
                              use_reentrant=False, preserve_rng_state=False)
        signal = carry.float()
        fields, rms = self._normalized_fields(signal, dtype)
        return self._limited_update(signal, rms, self.spatial_update(fields), scale, dtype)


class MacroStepOperator(nn.Module):
    """One learned macro update, shared across all physical time blocks."""

    def __init__(self, width=64, modes=28, groups=8, time_modes=20, memory_channels=16, source_channels=8,
                 feedback_channels=8):
        super().__init__()
        channels = 5 + memory_channels + 3 * source_channels + feedback_channels
        self.input = nn.Conv2d(channels, width, 1, bias=False)
        self.blocks = nn.ModuleList(WavePropagatorBlock(width, modes, groups) for _ in range(4))
        self.coefficients = nn.Conv2d(width, time_modes, 1, bias=False)
        self.memory = nn.Conv2d(width, 2 * memory_channels, 1, bias=False)
        # Keep the initial recurrent pressure and scaled slope near rest.
        with torch.no_grad():
            self.coefficients.weight.mul_(.5)

    def medium_scales(self, medium):
        return tuple(block.medium_scale(medium) for block in self.blocks)

    def forward(self, tail, slope, memory, forcing, physics_feedback, scales):
        hidden = F.gelu(self.input(torch.cat((tail, slope, memory, forcing, physics_feedback), dim=1)))
        for block, scale in zip(self.blocks, scales, strict=True):
            hidden = block(hidden, scale)
        rate, candidate = self.memory(hidden).chunk(2, dim=1)
        rate, candidate = rate.to(memory), candidate.to(memory)
        return self.coefficients(hidden), torch.lerp(memory, candidate.tanh(), rate.sigmoid())


class LatentResidualMacroStepOperator(nn.Module):
    """Carry the complete spatial latent between macro steps."""

    def __init__(self, width, modes, groups, time_modes, source_channels, feedback_channels):
        super().__init__()
        self.step_decay = nn.Parameter(torch.full((1, width, 1, 1), 1.5))
        self.src_gain = nn.Parameter(torch.tensor(8.))
        self.src_in = nn.Conv2d(3 * source_channels, width, 1, bias=False)
        self.fb_in = nn.Conv2d(feedback_channels, width, 1, bias=False)
        self.blocks = nn.ModuleList(ScaleEquivariantWaveBlock(width, modes, groups) for _ in range(4))
        self.coefficients = nn.Conv2d(width, time_modes, 1, bias=False)

    def medium_scales(self, medium):
        return tuple(block.medium_scale(medium) for block in self.blocks)

    def forward(self, hidden, forcing, physics_feedback, decay, scales, remat_pointwise=False):
        hidden = hidden * decay
        if forcing is not None:
            injection = self.src_in(forcing)
            hidden = hidden + self.src_gain.to(injection) * injection
        if physics_feedback is not None:
            hidden = hidden + self.fb_in(physics_feedback)
        for block, scale in zip(self.blocks, scales, strict=True):
            hidden = block(hidden, scale, remat_pointwise=remat_pointwise)
        return self.coefficients(hidden), hidden


class MacroStepState(NamedTuple):
    coefficients: tuple[torch.Tensor, ...]
    anchors: tuple[torch.Tensor, ...]
    final_pressure: torch.Tensor
    final_slope: torch.Tensor


class MacroStepSCNO(nn.Module):
    """Predict 801 native pressure frames with 16 shared neural macro steps."""

    def __init__(self, macro_steps=16, frames_per_step=50, time_modes=20, width=64, spatial_modes=28,
                 spectral_groups=8, memory_channels=16, source_channels=8, feedback_channels=8,
                 activation_checkpointing=False, basis_version=3, fft_padding=False, architecture_version=4,
                 prev_step_readout=False):
        super().__init__()
        if (macro_steps * frames_per_step != FRAMES - 1
                or min(width, spatial_modes, spectral_groups, memory_channels, source_channels, feedback_channels) < 1
                or width % spectral_groups
                or source_channels > time_modes or basis_version != 3 or architecture_version not in (3, 4)
                or (prev_step_readout and architecture_version != 4)):
            raise ValueError("Expected a 4 s macro schedule and compatible grouped spectral and source widths")
        self.macro_steps = macro_steps
        self.frames_per_step = frames_per_step
        self.spatial_modes = spatial_modes
        self.memory_channels = memory_channels
        self.source_channels = source_channels
        self.feedback_channels = feedback_channels
        self.activation_checkpointing = activation_checkpointing
        self.architecture_version = architecture_version
        self.prev_step_readout = bool(prev_step_readout)
        self._config = dict(macro_steps=macro_steps, frames_per_step=frames_per_step, time_modes=time_modes,
                            width=width, spatial_modes=spatial_modes, spectral_groups=spectral_groups,
                            memory_channels=memory_channels, source_channels=source_channels,
                            feedback_channels=feedback_channels, basis_version=basis_version,
                            architecture_version=architecture_version, prev_step_readout=self.prev_step_readout)
        time_basis, end_slope, hermite, inverse = _time_operators(frames_per_step, time_modes)
        self.register_buffer("time_basis", time_basis, persistent=False)
        self.register_buffer("time_basis_end_slope", end_slope, persistent=False)
        self.register_buffer("hermite", hermite, persistent=False)
        self.register_buffer("time_basis_transform", inverse, persistent=False)
        source_projection, source_r = torch.linalg.qr(time_basis[:, :source_channels], mode="reduced")
        self.register_buffer("source_basis", source_projection * source_r.diagonal().sign(), persistent=False)
        self.medium_encoder = MediumEncoder(width)
        if architecture_version == 4:
            self.operator = LatentResidualMacroStepOperator(width, spatial_modes, spectral_groups, time_modes,
                                                           source_channels, feedback_channels)
            self.macro_readout_delta = nn.Parameter(torch.zeros(macro_steps, time_modes, width))
            if self.prev_step_readout:
                self.macro_prev_readout_delta = nn.Parameter(torch.zeros(macro_steps, time_modes, width))
        else:
            self.operator = MacroStepOperator(width, spatial_modes, spectral_groups, time_modes, memory_channels,
                                              source_channels, feedback_channels)
        self.set_fft_padding(fft_padding)

    def set_fft_padding(self, enabled):
        """Select the experimental 216-point spatial FFT for native 201-point maps."""
        self.fft_padding = bool(enabled)
        for block in self.operator.blocks:
            block.spectral.pad_native = self.fft_padding

    def architecture_config(self):
        return {**self._config, "activation_checkpointing": self.activation_checkpointing,
                **({"fft_padding": True} if self.fft_padding else {})}

    def continuous_basis(self, tau, *, derivative=False):
        """Evaluate the same Hermite lift and QR basis at arbitrary local tau."""
        tau = torch.as_tensor(tau, device=self.time_basis.device, dtype=self.time_basis_transform.dtype)
        values, slopes = _bubble(tau, self.time_basis_transform.shape[0])
        left, right, left_slopes, right_slopes = _hermite(tau)
        if derivative:
            return left_slopes, torch.cat((right_slopes, slopes @ self.time_basis_transform), dim=-1)
        return left, torch.cat((right, values @ self.time_basis_transform), dim=-1)

    @staticmethod
    def _medium(velocity):
        depth, width = velocity.shape[-2:]
        speed = (velocity - 2000.) / 1200.
        slowness = (2000. / velocity.clamp_min(1.)).square() - 1.
        padded = F.pad(speed, (1, 1, 1, 1), mode="replicate")
        dz = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) / (2. * DX)
        dx = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) / (2. * DX)
        z = DX * torch.arange(depth, device=velocity.device, dtype=velocity.dtype)
        x = DX * torch.arange(width, device=velocity.device, dtype=velocity.dtype)
        z, x = torch.meshgrid(z, x, indexing="ij")
        nearest_side = torch.minimum(torch.minimum(x, x.max() - x), z.max() - z)
        cpml = (1. - nearest_side / 200.).clamp(0., 1.).pow(3)
        mask = cpml.expand_as(speed)
        maps = torch.cat((speed, slowness, dz, dx, (z / 2000.).expand_as(speed),
                          (x / 2000.).expand_as(speed), mask), dim=1)
        return maps, torch.cat((speed, dz, dx, mask), dim=1)

    def _source_maps(self, source, shape):
        height, width = shape
        x = DX * torch.arange(width, device=source.device, dtype=torch.float32)
        z = DX * torch.arange(height, device=source.device, dtype=torch.float32)
        sx, sz = source[:, :2].float().unbind(dim=1)
        radius_squared = (x[None, None, :] - sx[:, None, None]).square()
        radius_squared = radius_squared + (z[None, :, None] - sz[:, None, None]).square()
        sigmas = radius_squared.new_tensor([15., 50., 150.])
        injection = (-.5 * radius_squared[:, None] / sigmas[None, :, None, None].square()).exp()
        injection = injection * z[None, None, :, None].ne(0.)
        time = DT * torch.arange(self.frames_per_step + 1, device=source.device, dtype=torch.float32)
        starts = (DT * self.frames_per_step) * torch.arange(self.macro_steps, device=source.device)
        times = starts[:, None] + time[None]
        frequency, delay, strength = source[:, 2:].float().unbind(dim=1)
        argument = (torch.pi * frequency[:, None, None] * (times - delay[:, None, None])).square()
        ricker = strength[:, None, None] * (1. - 2. * argument) * (-argument).exp()
        active = (starts < .5)[None, :, None] & (times <= .5)[None]
        ricker = torch.where(active, ricker, 0.)
        projection = ieee_product(ricker, self.source_basis.to(ricker))
        return injection, projection

    @staticmethod
    def _render(anchors, coefficients, hermite, basis):
        batch, _, height, width = coefficients.shape
        dtype = torch.float64 if anchors.dtype == torch.float64 or coefficients.dtype == torch.float64 else torch.float32
        anchor_pressure = ieee_product(hermite.to(anchors.device, dtype=dtype), anchors.to(dtype).flatten(2))
        oscillatory_pressure = ieee_product(basis.to(coefficients.device, dtype=dtype), coefficients.to(dtype).flatten(2))
        return (anchor_pressure + oscillatory_pressure).reshape(batch, len(basis), height, width)

    def encode(self, velocity, source, *, detach_interval=None, activation_checkpointing=None, feedback=None):
        """Generate pressure coefficients, rendering only four states within each macro step."""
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
        features = self.medium_encoder(medium)
        scales = self.operator.medium_scales(torch.cat((features, film), dim=1))
        injection, source_projection = self._source_maps(source, (height, width))
        recompute = self.activation_checkpointing if activation_checkpointing is None else activation_checkpointing
        if self.architecture_version == 4:
            return self._encode_latent(features, scales, injection, source_projection, feedback,
                                       detach_interval, recompute)
        tail = velocity.new_zeros((batch, 4, height, width))
        pressure = tail[:, :1]
        slope = tail[:, :1]
        memory = velocity.new_zeros((batch, self.memory_channels, height, width))
        no_feedback = velocity.new_zeros((batch, self.feedback_channels, height, width))
        coefficients, anchors = [], []
        for index in range(self.macro_steps):
            if index and detach_interval is not None and index % detach_interval == 0:
                tail, pressure, slope, memory = tail.detach(), pressure.detach(), slope.detach(), memory.detach()
            lift = torch.cat((pressure, slope), dim=1)
            forcing = (injection[:, :, None] * source_projection[:, index, None, :, None, None]).flatten(1, 2)
            forcing = forcing.to(features)
            defect = no_feedback if feedback is None else feedback[:, index].to(features)
            inputs = (tail, slope, memory, forcing, defect, scales)
            if recompute and (recompute != "even" or index % 2 == 0) and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                amplitude, memory = checkpoint(self.operator, *inputs, use_reentrant=False)
            else:
                amplitude, memory = self.operator(*inputs)
            amplitude = torch.cat((torch.zeros_like(amplitude[:, :, :1]), amplitude[:, :, 1:]), dim=2)
            pressure, slope = amplitude[:, :1], amplitude[:, 1:2]
            tail_inner = self._render(lift, amplitude, self.hermite[-4:-1], self.time_basis[-4:-1])
            tail = torch.cat((tail_inner, pressure), dim=1)
            anchors.append(lift)
            coefficients.append(amplitude)
        return MacroStepState(tuple(coefficients), tuple(anchors), pressure[:, 0], 4. * slope[:, 0])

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
            if recompute and (recompute != "even" or index % 2 == 0) and torch.is_grad_enabled():
                amplitude, hidden = checkpoint(operator, *args, use_reentrant=False)
            else:
                amplitude, hidden = operator(*args)
            amplitude = amplitude + F.conv2d(hidden, self.macro_readout_delta[index, :, :, None, None])
            if self.prev_step_readout and index:
                amplitude = amplitude + F.conv2d(prev_hidden, self.macro_prev_readout_delta[index, :, :, None, None])
            amplitude = F.pad(amplitude[:, :, 1:], (0, 0, 1, 0))
            anchors.append(anchor)
            coefficients.append(amplitude)
            anchor = amplitude[:, :2]
        return MacroStepState(tuple(coefficients), tuple(anchors), anchor[:, 0], 4. * anchor[:, 1])

    def pressure(self, state, frame_ids):
        """Decode queried native frames, preserving their original order and duplicates."""
        if frame_ids is None:
            slots = list(range(FRAMES))
        else:
            ids = torch.as_tensor(frame_ids)
            if ids.ndim != 1 or ids.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint8):
                raise ValueError("Expected a one-dimensional integer frame selection")
            slots = ids.detach().cpu().tolist()
        if not slots or min(slots) < 0 or max(slots) >= FRAMES:
            raise ValueError("Query at least one frame in 0..800")
        output, emitted = [], []
        span = self.frames_per_step
        node = lambda index: min(slots[index] // span, self.macro_steps - 1)
        for step, indices in groupby(sorted(range(len(slots)), key=node), key=node):
            indices = list(indices)
            local = [slots[index] - step * span for index in indices]
            first_step_fix = [step == 0 and j == 1 for j in local]
            rows = torch.tensor([2 if fix else j for j, fix in zip(local, first_step_fix, strict=True)],
                                dtype=torch.long, device=self.time_basis.device)
            amplitude = state.coefficients[step]
            pressure = self._render(state.anchors[step], amplitude, self.hermite.index_select(0, rows),
                                    self.time_basis.index_select(0, rows))
            if any(first_step_fix):
                scale = pressure.new_tensor([.25 if fix else 1. for fix in first_step_fix])
                pressure = pressure * scale[None, :, None, None]
            output.append(pressure)
            emitted.extend(indices)
        result = torch.cat(output, dim=1)
        if any(i != index for i, index in enumerate(emitted)):
            inverse = [0] * len(emitted)
            for i, index in enumerate(emitted):
                inverse[index] = i
            result = result.index_select(1, torch.tensor(inverse, device=result.device))
        return result

    def forward(self, velocity, source, frame_ids=None):
        return self.pressure(self.encode(velocity, source), frame_ids)
