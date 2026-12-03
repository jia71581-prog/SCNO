"""Existing frozen E600 spectral forward maps and their input VJPs."""

import torch
import torch.nn.functional as F


def spectral_map(fields, kernel, groups, group_chunk):
    batch, channels, height, width = fields.shape
    modes = kernel.shape[-1]
    per_group = channels // groups
    output = torch.empty_like(fields, memory_format=torch.contiguous_format)
    with torch.autocast(device_type=fields.device.type, enabled=False):
        for first in range(0, groups, group_chunk):
            stop = min(groups, first + group_chunk)
            n = stop - first
            span = slice(first * per_group, stop * per_group)
            x = fields[:, span].float().contiguous()
            x = torch.fft.rfft(x, dim=-1, norm="ortho")[..., :modes].contiguous()
            spectrum = torch.fft.fft(x, dim=-2, norm="ortho")
            grouped = spectrum.reshape(batch, n, per_group, height, modes)
            filtered = torch.zeros_like(grouped)
            for panel, z_span in enumerate((slice(modes), slice(-modes, None))):
                filtered[..., z_span, :] = torch.einsum(
                    "bgihw,giohw->bgohw", grouped[..., z_span, :], kernel[panel, first:stop],
                )
            x = torch.fft.ifft(filtered.reshape(batch, n * per_group, height, modes), dim=-2, norm="ortho")
            output[:, span].copy_(torch.fft.irfft(x, n=width, dim=-1, norm="ortho"))
    return output


class FrozenSpectral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fields, kernel, adjoint, groups, group_chunk):
        ctx.adjoint = adjoint
        ctx.groups = groups
        ctx.group_chunk = group_chunk
        return spectral_map(fields, kernel, groups, group_chunk)

    @staticmethod
    def backward(ctx, grad_output):
        gradient = spectral_map(grad_output, ctx.adjoint, ctx.groups, ctx.group_chunk)
        return gradient, None, None, None, None


def tensorcore_tables(module):
    fx, gx, cz, ct = (getattr(module, name).to(torch.bfloat16)
                      for name in ("_dft_fx", "_dft_gx", "_dft_cz", "_dft_cz_t"))
    width, height, z_modes = len(fx), cz.shape[1], len(cz)
    pad_x, pad_z, pad_modes = (-width) % 8, (-height) % 8, (-z_modes) % 8
    return (F.pad(fx, (0, 0, 0, pad_x)), F.pad(gx, (0, pad_x)),
            F.pad(cz, (0, pad_z, 0, pad_modes)), F.pad(ct, (0, pad_modes, 0, pad_z)),
            pad_x, pad_z, pad_modes)


def tensorcore_kernel(source):
    packed = torch.cat((source[0], source[1]), dim=3).permute(0, 3, 4, 1, 2, 5)
    real, imag = packed.unbind(dim=-1)
    upper = torch.cat((real, imag), dim=-1)
    lower = torch.cat((-imag, real), dim=-1)
    return torch.cat((upper, lower), dim=-2).to(torch.bfloat16).contiguous()


def tensorcore_map(fields, weight, tables, group_chunk):
    batch, channels, height, width = fields.shape
    groups, _, modes = weight.shape[:3]
    per_group = channels // groups
    fx, gx, cz, ct, pad_x, pad_z, pad_modes = tables
    result = torch.empty_like(fields, memory_format=torch.contiguous_format)
    with torch.autocast(device_type=fields.device.type, enabled=False):
        for first in range(0, groups, group_chunk):
            last = min(groups, first + group_chunk)
            span = slice(first * per_group, last * per_group)
            n = last - first
            field = F.pad(fields[:, span].to(torch.bfloat16), (0, pad_x)).contiguous()
            x = torch.matmul(field, fx)
            z = torch.matmul(cz, F.pad(x, (0, 0, 0, pad_z)))[..., :2 * modes + 1, :]
            cr, ci = z[..., :modes + 1, :modes], z[..., :modes + 1, modes:]
            sr_s, si_s = z[..., modes + 1:, :modes], z[..., modes + 1:, modes:]
            rp = torch.cat((cr[..., :1, :], cr[..., 1:modes, :] - si_s[..., :modes - 1, :]), dim=-2)
            ip = torch.cat((ci[..., :1, :], ci[..., 1:modes, :] + sr_s[..., :modes - 1, :]), dim=-2)
            rn = torch.flip(cr[..., 1:, :] + si_s, (-2,))
            i_n = torch.flip(ci[..., 1:, :] - sr_s, (-2,))
            fr = torch.cat((rp, rn), dim=-2).reshape(batch, n, per_group, 2 * modes, modes)
            fi = torch.cat((ip, i_n), dim=-2).reshape_as(fr)
            values = torch.cat((fr, fi), dim=2).permute(1, 3, 4, 0, 2)
            values = values.reshape(-1, batch, 2 * per_group)
            mix = torch.bmm(values, weight[first:last].flatten(0, 2))
            mix = mix.reshape(n, 2 * modes, modes, batch, 2 * per_group).permute(3, 0, 4, 1, 2)
            yr, yi = (part.reshape(batch, n * per_group, 2 * modes, modes) for part in mix.chunk(2, 2))
            rp, ip = yr[..., :modes, :], yi[..., :modes, :]
            rn, i_n = torch.flip(yr[..., modes:, :], (-2,)), torch.flip(yi[..., modes:, :], (-2,))
            ccr = torch.cat((rp[..., :1, :], rp[..., 1:, :] + rn[..., :modes - 1, :], rn[..., -1:, :]), dim=-2)
            cci = torch.cat((ip[..., :1, :], ip[..., 1:, :] + i_n[..., :modes - 1, :], i_n[..., -1:, :]), dim=-2)
            csr = torch.cat((ip[..., 1:, :] - i_n[..., :modes - 1, :], -i_n[..., -1:, :]), dim=-2)
            csi = torch.cat((rn[..., :modes - 1, :] - rp[..., 1:, :], rn[..., -1:, :]), dim=-2)
            inv = torch.cat((torch.cat((ccr, csr), dim=-2), torch.cat((cci, csi), dim=-2)), dim=-1)
            inverse_z = torch.matmul(ct, F.pad(inv, (0, 0, 0, pad_modes)))
            result[:, span].copy_(torch.matmul(inverse_z, gx)[..., :height, :width])
    return result


class TensorCoreSpectral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fields, weight, adjoint, tables, chunk):
        ctx.adjoint, ctx.tables, ctx.chunk = adjoint, tables, chunk
        return tensorcore_map(fields, weight, tables, chunk)

    @staticmethod
    def backward(ctx, grad):
        return tensorcore_map(grad, ctx.adjoint, ctx.tables, ctx.chunk), None, None, None, None


def spectral_layers(net):
    return [module for module in net.modules()
            if type(module).__name__ in ("_ContiguousGroupedSpectral", "_FusedGroupedBandSpectral")]


def set_frozen_spectral(module, implementation, chunk):
    if implementation == "tensorcore":
        packed = tensorcore_kernel(module.kernel.detach())
        adjoint = packed.transpose(-2, -1).contiguous()
        tables = tensorcore_tables(module)

        def forward(fields):
            return TensorCoreSpectral.apply(fields, packed, adjoint, tables, chunk)

    elif implementation == "rfft":
        kernel = torch.view_as_complex(module.kernel.detach().float().contiguous())
        adjoint = kernel.transpose(2, 3).conj().resolve_conj().contiguous()
        groups = module.groups if hasattr(module, "groups") else module.spectral_groups

        def forward(fields):
            return FrozenSpectral.apply(fields, kernel, adjoint, groups, chunk)

    else:
        raise ValueError(f"Unknown spectral implementation {implementation}")
    module.forward = forward


def use_spectral(net, implementation):
    layers = spectral_layers(net)
    if not layers:
        raise ValueError("The frozen E600 spectral layers could not be located")
    chunk = 8 if implementation == "tensorcore" else 2
    for layer in layers:
        set_frozen_spectral(layer, implementation, chunk)
