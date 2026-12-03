"""GPU-resident Revolve for first-order velocity gradients of frozen E600."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


@lru_cache(maxsize=None)
def schedule(steps, slots):
    from pyrevolve.schedulers import Action, CRevolve

    if not 1 <= slots <= steps:
        raise ValueError(f"Revolve requires 1 to {steps} checkpoint slots")
    actions = CRevolve(slots, steps).oplist
    turning_point = next(i for i, action in enumerate(actions) if action.type == Action.LASTFW)

    # Release each checkpoint on its last restore before the slot is reused.
    last_restore = set()
    unused_save = set()
    live = set()
    for i in range(len(actions) - 1, -1, -1):
        action = actions[i]
        if action.type == Action.RESTORE:
            if action.ckp not in live:
                last_restore.add(i)
            live.add(action.ckp)
        elif action.type == Action.TAKESHOT:
            if action.ckp not in live:
                unused_save.add(i)
            live.discard(action.ckp)
    return actions, turning_point, last_restore, unused_save


class Rollout:
    def __init__(self, net, rows, halo, remat):
        self.net = net
        self.steps = net.active_macro_steps
        self.rows = rows
        self.read_depth = rows + halo
        self.remat = remat

    def trunk(self, previous, conditioning, index, read):
        med_cat, logits, _, _, _, film_scale, injection, projection, *scales = conditioning
        net = self.net
        dtype = previous.dtype
        forcing = net._rollout_forcing(injection, projection, index, dtype)
        decay = torch.sigmoid(logits + net.trunk_step_decay_delta[index:index + 1].to(logits)).to(dtype)
        args = (previous, forcing, None, decay, tuple(scales))
        remat = self.remat if torch.is_grad_enabled() else "none"
        if remat == "operator":
            amplitude, hidden = checkpoint(net.operator, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            amplitude, hidden = net.operator(*args, remat_pointwise=remat == "pointwise")
        base = None
        if read:
            base = net._trunk_step_readout(amplitude, hidden, previous, med_cat, film_scale, index,
                                          self.rows, self.read_depth, False)
        return hidden, base

    def bands(self, previous, hidden, conditioning, index, read):
        _, _, logits, prop, read_scale, *_ = conditioning
        net = self.net
        decay = net.band_expert.decay_for_step(logits, index).to(previous.dtype)
        operator = net.band_expert.step_block
        remat = self.remat if torch.is_grad_enabled() else "none"
        if remat == "operator":
            band = checkpoint(operator, previous, hidden, decay, prop, use_reentrant=False, preserve_rng_state=False)
        else:
            band = operator(previous, hidden, decay, prop, remat_pointwise=remat == "pointwise")
        delta = net._band_step_readout(band, read_scale, index, self.rows, self.read_depth, False) if read else None
        return band, delta

    def step(self, state, conditioning, index, read):
        hidden, base = self.trunk(state[0], conditioning, index, read)
        band, delta = self.bands(state[1], hidden, conditioning, index, read)
        return (hidden, band), (base, delta)

    def coefficients(self, state, conditioning):
        base_steps, band_steps = [], []
        for index in range(self.steps):
            state, (base, delta) = self.step(state, conditioning, index, read=True)
            base_steps.append(base)
            band_steps.append(delta)
        return torch.cat(base_steps, dim=1), torch.cat(band_steps, dim=2)

    @torch.enable_grad()
    def record_bands(self, previous, hidden, conditioning, index):
        previous = previous.detach().requires_grad_()
        hidden = hidden.detach().requires_grad_()
        band, delta = self.bands(previous, hidden, conditioning, index, read=True)
        return (previous, hidden), band, delta

    @torch.enable_grad()
    def trunk_vjp(self, previous, conditioning, active, index, hidden_grad, base_grad):
        previous = previous.detach().requires_grad_()
        hidden, base = self.trunk(previous, conditioning, index, read=True)
        return torch.autograd.grad((hidden, base), (previous, *active), (hidden_grad, base_grad), allow_unused=True)


def band_vjp(tape, active, state_grad, coefficient_grad):
    inputs, band, delta = tape
    outputs, cotangents = (delta,), (coefficient_grad,)
    if state_grad is not None:
        outputs, cotangents = (band, delta), (state_grad, coefficient_grad)
    return torch.autograd.grad(outputs, inputs + active, cotangents, allow_unused=True)


def accumulate(totals, updates):
    for index, grad in enumerate(updates):
        if grad is None:
            continue
        if totals[index] is None:
            totals[index] = grad.clone()
        else:
            totals[index].add_(grad)


class RevolveCoefficients(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, rollout, slots, hidden, band, *conditioning):
        from pyrevolve.schedulers import Action

        actions, turn, _, unused_save = schedule(rollout.steps, slots)
        work_inputs = tuple(t.detach().requires_grad_(need)
                            for t, need in zip(conditioning, ctx.needs_input_grad[4:], strict=True))
        checkpoints = {}
        state = (hidden, band)
        base_steps, band_steps = [], []
        for i, action in enumerate(actions[:turn + 1]):
            if action.type == Action.TAKESHOT:
                if i not in unused_save:
                    checkpoints[action.ckp] = state
                continue
            end = rollout.steps if action.type == Action.LASTFW else action.capo
            for index in range(action.old_capo, end):
                if index == rollout.steps - 1:
                    last_hidden, base = rollout.trunk(state[0], conditioning, index, read=True)
                    inputs, _, delta = rollout.record_bands(state[1], last_hidden, work_inputs, index)
                    last_tape = inputs, None, delta
                else:
                    state, (base, delta) = rollout.step(state, conditioning, index, read=True)
                base_steps.append(base)
                band_steps.append(delta)
        ctx.rollout = rollout
        ctx.slots = slots
        ctx.checkpoints = checkpoints
        ctx.last_tape = last_tape
        ctx.last_input = state
        ctx.last_hidden = last_hidden
        ctx.save_for_backward(*work_inputs)
        return torch.cat(base_steps, dim=1), torch.cat(band_steps, dim=2)

    @staticmethod
    @once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, base_grad, band_grad):
        from pyrevolve.schedulers import Action

        rollout = ctx.rollout
        actions, turn, last_restore, unused_save = schedule(rollout.steps, ctx.slots)
        conditioning = ctx.saved_tensors
        active = tuple(t for t in conditioning if t.requires_grad)
        totals = [None for _ in active]
        hidden_grad = band_grad_next = None
        tail = ctx.last_tape
        if tail is None:
            raise RuntimeError("Revolve consumes the forward trajectory in one backward pass")
        state = ctx.last_input
        next_hidden = ctx.last_hidden
        checkpoints = ctx.checkpoints
        ctx.last_tape = ctx.last_input = ctx.last_hidden = ctx.checkpoints = None
        modes = rollout.net.time_modes
        for i in range(turn + 1, len(actions)):
            action = actions[i]
            if action.type == Action.REVSTART or action.type == Action.REVERSE:
                coeffs = slice(action.capo * modes, (action.capo + 1) * modes)
                # Descending order supplies h[i+1] from the preceding reverse action.
                tape = tail if action.type == Action.REVSTART else rollout.record_bands(
                    state[1], next_hidden, conditioning, action.capo
                )
                band_grad_next, from_band, *params = band_vjp(tape, active, band_grad_next, band_grad[:, :, coeffs])
                accumulate(totals, params)
                del tape
                tail = None
                if hidden_grad is not None:
                    from_band = from_band + hidden_grad
                next_hidden = state[0]
                hidden_grad, *params = rollout.trunk_vjp(
                    state[0], conditioning, active, action.capo, from_band, base_grad[:, coeffs]
                )
                accumulate(totals, params)
            elif action.type == Action.RESTORE:
                state = checkpoints.pop(action.ckp) if i in last_restore else checkpoints[action.ckp]
            elif action.type == Action.TAKESHOT:
                if i not in unused_save:
                    checkpoints[action.ckp] = state
            elif action.type == Action.ADVANCE:
                for index in range(action.old_capo, action.capo):
                    state, _ = rollout.step(state, conditioning, index, read=False)
        grads = iter(totals)
        return None, None, None, None, *(next(grads) if t.requires_grad else None for t in conditioning)


def direct_b5_geometry(net, matrix, width):
    rows, remainder = divmod(matrix.shape[0], width)
    if remainder or rows < 1:
        raise ValueError("B5 support must span an integral number of full-width rows")
    paths = ((net.film_readout.fuse, net.film_readout.proj), (net.band_expert.read_conv, net.band_expert.proj))
    for path in paths:
        for conv in path:
            if conv.kernel_size != tuple(2 * k + 1 for k in conv.padding) or conv.dilation != conv.stride or conv.stride != (1, 1):
                raise ValueError("Direct B5 requires centered stride-one readout convolutions")
    return rows, max(sum(conv.padding[0] for conv in path) for path in paths)


def b5_waveform(net, base, delta, matrix):
    from multiband_w96_model import _precise_time_matmul

    matrix = matrix.float()
    with _precise_time_matmul(matrix.device):
        base_traces = base.float().flatten(-2) @ matrix
        band_traces = base_traces[:, None] + delta.float().flatten(-2) @ matrix
        return torch.einsum("ktm,bkmr->bktr", net.phi_bands.float(), band_traces).sum(dim=1)


def predict_b5(net, velocity_mps, sources, matrix, slots, *, bf16=False, remat="none"):
    """Advance one shared medium for the given shots and form the native B5 gathers."""
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Revolve B5 expects a frozen E600 in eval mode")
    rows, halo = direct_b5_geometry(net, matrix, velocity_mps.shape[-1])
    rollout = Rollout(net, rows, halo, remat)
    velocity = velocity_mps[None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        medium, film = net._medium(velocity)
        if getattr(net, "_use_channels_last", False) and velocity.is_cuda:
            medium = medium.contiguous(memory_format=torch.channels_last)
            film = film.contiguous(memory_format=torch.channels_last)
        features, med_cat, scales, _, film_scale = net._compute_medium_conditioning(medium, film)
        trunk_logits = net.operator.step_decay.to(features) + 1.5 * torch.tanh(net.operator.decay_film(med_cat))
        band_logits, band_prop, band_read = net.band_expert.compute_medium_conditioning(med_cat)
        injection, projection = net._source_maps(sources.to(velocity), tuple(velocity.shape[-2:]))
        dtype = torch.bfloat16 if bf16 else features.dtype
        state = (
            features.new_zeros((len(sources), features.shape[1], *velocity.shape[-2:]), dtype=dtype),
            features.new_zeros((len(sources), net.num_bands * net.band_width, *velocity.shape[-2:]), dtype=dtype),
        )
        if getattr(net, "_use_channels_last", False) and velocity.is_cuda:
            state = tuple(t.contiguous(memory_format=torch.channels_last) for t in state)
        conditioning = (med_cat, trunk_logits, band_logits, band_prop.to(dtype), band_read.to(dtype),
                        film_scale.to(dtype), injection, projection, *(s.to(dtype) for s in scales))
        if torch.is_grad_enabled() and any(t.requires_grad for t in conditioning):
            base, delta = RevolveCoefficients.apply(rollout, slots, *state, *conditioning)
        else:
            base, delta = rollout.coefficients(state, conditioning)
    return b5_waveform(net, base, delta, matrix)
