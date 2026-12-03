"""The trained MLENO single-shot forward path for the matched Marmousi timing."""

import hashlib
from pathlib import Path
import sys

import numpy as np


CHECKPOINT_FILENAME = Path("train_bf16_2s_4term_s2_e101_600") / "BEST_EMA.pt"
CHECKPOINT_SHA256 = "e74a1db4c93c7471841223357206d7722223f2669571fca6056aad382cf49141"
PRESSURE_SHAPE = (401, 201, 201)
SOURCE_KEYS = ("source_x_m", "source_z_m", "frequency_hz", "delay_s", "amplitude")


def build_runner(input_file, code_dir, device, options):
    """Load the validated checkpoint and return a warmable host-to-host callable."""
    import torch

    code_dir = Path(code_dir).resolve(strict=True)
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from multiband_w96_model import MultiBandMacroStepSCNOW96

    with np.load(input_file, allow_pickle=False) as data:
        velocity_key = "velocity_zx_mps" if "velocity_zx_mps" in data else "velocity"
        velocity = np.asarray(data[velocity_key], dtype=np.float32, order="C")
        if all(name in data for name in SOURCE_KEYS):
            source = np.array([data[name].item() for name in SOURCE_KEYS], dtype=np.float32)
        else:
            source = np.asarray(data["source"], dtype=np.float32, order="C")
        if "pressure_scale_pa" in options:
            pressure_scale = float(options["pressure_scale_pa"])
        else:
            scale_key = "pressure_scale_pa" if "pressure_scale_pa" in data else "scale"
            pressure_scale = float(data[scale_key].item())
    if velocity.shape != PRESSURE_SHAPE[1:] or not np.isfinite(velocity).all() or velocity.min() <= 0:
        raise ValueError("MLENO expects an unnormalized 201-by-201 [z,x] velocity in m/s")
    if source.shape != (5,) or not np.isfinite(source).all() or source[2] <= 0:
        raise ValueError("MLENO expects a physical source vector [x_m,z_m,f0_Hz,delay_s,amplitude]")
    if not np.isfinite(pressure_scale) or pressure_scale <= 0:
        raise ValueError("The training pressure normalization must be positive and finite")

    checkpoint = Path(options.get("checkpoint", code_dir.parent / CHECKPOINT_FILENAME)).resolve(strict=True)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    actual_hash = digest.hexdigest()
    expected_hash = options.get("checkpoint_sha256", CHECKPOINT_SHA256)
    if actual_hash != expected_hash:
        raise ValueError(f"MLENO checkpoint SHA256 mismatch for {checkpoint}: {actual_hash}")

    device = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MultiBandMacroStepSCNOW96.from_pretrained_checkpoint(
        checkpoint, spatial_modes=32, band_width=32, band_modes=32, device=device
    )
    model.set_horizon_steps(8)
    model.set_truncated_dft(True)
    model.set_bf16_carry(False)
    model.eval()

    velocity_host = torch.from_numpy(velocity).unsqueeze(0)
    source_host = torch.from_numpy(source).unsqueeze(0)

    @torch.inference_mode()
    def predict():
        with torch.autocast(device_type=device.type, enabled=False):
            state = model.encode(velocity_host.to(device), source_host.to(device))
            pressure = (model.pressure(state)[0].float() * pressure_scale).cpu()
        if pressure.shape != PRESSURE_SHAPE:
            raise RuntimeError(f"Unexpected MLENO output: {tuple(pressure.shape)}")
        return pressure.numpy()

    metadata = {
        "method": "MLENO",
        "framework": "PyTorch",
        "torch_version": torch.__version__,
        "checkpoint_sha256": actual_hash,
        "checkpoint": str(checkpoint),
        "dtype": "IEEE FP32",
        "truncated_dft": True,
        "macrosteps": 8,
        "spatial_output_spacing_m": 10.0,
        "output_interval_s": 0.005,
        "output_shape_tzx": list(PRESSURE_SHAPE),
        "pressure_units": "Pa",
        "pressure_scale_pa": pressure_scale,
        "source": dict(zip(SOURCE_KEYS, source.tolist(), strict=True)),
        "boundary": "Host velocity/source through synchronized CPU pressure; model loading excluded",
    }
    return predict, metadata
