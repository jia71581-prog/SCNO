"""Registered pressure data and linear B5 observation without the legacy SCNO."""

import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(os.environ.get("MLENO_TRAIN_DATA", "local_assets/marmousi_training"))
SIDE = 201


class MacroStepData:
    def __init__(self, device, *, root=ROOT):
        from tianhe_observations import CommittedMarmousi
        from two_model_partition import TwoModelPartition

        self.device = torch.device(device)
        self.part = TwoModelPartition(Path(root) / "manifests/two_model_validation_20261123_v1.json")
        release = CommittedMarmousi(self.part.root)
        if not np.array_equal(release.sources, self.part.source_table):
            raise ValueError("Registered source coordinates and acquisition manifest differ")
        self.scale = float(release.rms)
        self.matrix = release.observe.matrix.detach().to(self.device)
        if self.matrix.shape != (4 * SIDE, SIDE) or not torch.isfinite(self.matrix).all():
            raise ValueError("Expected the registered four-row B5 observation matrix")

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def observe(self, pressure):
        if pressure.shape[-2:] != (SIDE, SIDE):
            raise ValueError("B5 takes pressure on the native 201 by 201 grid")
        return pressure[..., :4, :].flatten(-2) @ self.matrix.to(pressure)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
