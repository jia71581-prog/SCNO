"""Fast single-open 64-frame pinned training I/O (v2) for Tianhe Lustre /fs1.

Key improvements over FastMacroStepTrainIO (100% mathematically identical data):
  1. Opens each shot's pressure.npy ONCE per batch (instead of 4x per DECODE_BLOCK chunk),
     cutting Lustre open/stat/mmap metadata RPCs by 4x!
  2. Returns a single contiguous pinned [B, 64, 201, 201] tensor slab (zero chunk concat overhead).
  3. Supports prefetch_depth=3 with workers=8 (matching Slurm 8-CPU allocation) so GPU never stalls.
  4. Optional load_b5=False skips loading 3,992 b5.npy files when loss_mode=='clean4' does not use b5.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from macro_step_sampling import FRAME_BUDGET, FRAMES

SIDE = 201


class _HostArchive:
    def __init__(self, part, scale):
        self.part, self.scale, self.device = part, scale, torch.device("cpu")

    @staticmethod
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32)

    @staticmethod
    def sync():
        return None


@dataclass
class PreparedBatchV2:
    frames: np.ndarray
    weights: np.ndarray
    velocity: torch.Tensor
    source: torch.Tensor
    pressure: tuple[torch.Tensor, ...]
    receivers: torch.Tensor | None


@dataclass
class _PendingV2:
    cases: tuple
    rng_before: dict
    rng_after: dict
    future: object


def _read_all_64_frames_once(args):
    """Single-open sequential read of all 64 sorted frames for one shot directly into pinned slab."""
    path, slots, out_shot = args
    # Use direct binary seek/read on .npy to avoid mmap page-fault TLB overhead on Lustre!
    # numpy.lib.format.read_array_header handles v1/v2/v3 safely in ~0.01 ms.
    import numpy.lib.format as npfmt

    with open(path, "rb", buffering=0) as fh:
        version = npfmt.read_magic(fh)
        if version == (1, 0):
            shape, fortran_order, dtype = npfmt.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran_order, dtype = npfmt.read_array_header_2_0(fh)
        else:
            shape, fortran_order, dtype = npfmt._read_array_header(fh, version)
        if shape != (FRAMES, SIDE, SIDE) or dtype != np.float32 or fortran_order:
            raise ValueError(f"Expected registered float32 C-order native pressure: {path} got {shape} {dtype}")
        data_offset = fh.tell()
        frame_bytes = SIDE * SIDE * 4
        # Read directly into 1D byte view of pinned output slab (zero intermediate copies)
        for row, slot in enumerate(slots):
            fh.seek(data_offset + int(slot) * frame_bytes)
            buf = out_shot[row].reshape(-1).view(np.uint8)
            nread = fh.readinto(buf)
            if nread != frame_bytes:
                raise IOError(f"Short read on {path} slot {slot}: {nread} != {frame_bytes}")


class FastMacroStepTrainIOV2:
    """Single-open 64-frame multi-batch pipelined I/O with reusable pinned ring buffers."""

    def __init__(
        self,
        engine,
        registered,
        *,
        workers: int = 8,
        pin_memory: bool = True,
        prefetch_depth: int = 3,
        load_b5: bool = True,
    ):
        self.host = _HostArchive(engine.part, engine.scale)
        self.workers = max(1, int(workers))
        self.pin_memory = bool(pin_memory)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.load_b5 = bool(load_b5)
        ordered = sorted(map(tuple, registered))
        media = sorted({medium for medium, _ in ordered})
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=min(max(self.workers, 8), 16)) as pool:
            self.velocity = dict(zip(media, pool.map(self._load_velocity, media), strict=True))
            if self.load_b5:
                self.b5 = dict(zip(ordered, pool.map(self._load_receivers, ordered), strict=True))
            else:
                self.b5 = {}
        self._paths = {case: Path(self.host.part.directory(case)) / "pressure.npy" for case in ordered}
        self.receipt = {
            "io_implementation": "FastMacroStepTrainIOV2_single_open_seek",
            "workers": self.workers,
            "prefetch_depth": self.prefetch_depth,
            "load_b5": self.load_b5,
            "registered_velocity_models_cached": len(self.velocity),
            "registered_b5_traces_cached": len(self.b5),
            "velocity_bytes": sum(array.nbytes for array in self.velocity.values()),
            "b5_bytes": sum(array.nbytes for array in self.b5.values()),
            "cache_seconds": perf_counter() - start,
            "pressure_label_frames_per_sample": FRAME_BUDGET,
            "pin_training_batches": self.pin_memory,
        }
        self._io_pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="fast-shot-io-v2")
        self._batch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-batch-q-v2")
        self._queue: deque[_PendingV2] = deque()
        self._pin_rings: dict[tuple[int, int], tuple[list[torch.Tensor], int]] = {}

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _trace):
        self.discard(wait=True)
        self._batch_pool.shutdown(wait=True, cancel_futures=True)
        self._io_pool.shutdown(wait=True, cancel_futures=True)

    def _load_velocity(self, medium):
        part = self.host.part
        path = part.root / part.models[medium]["velocity_path"]
        data = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if data.shape != (SIDE, SIDE):
            raise ValueError(f"Expected registered native velocity for {medium}")
        return data

    def _load_receivers(self, case):
        path = Path(self.host.part.directory(case)) / "b5.npy"
        data = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if data.shape != (FRAMES, SIDE):
            raise ValueError(f"Expected registered B5 record for {case}")
        return data

    def _pin(self, value: torch.Tensor) -> torch.Tensor:
        value = value.contiguous()
        return value.pin_memory() if self.pin_memory and not value.is_pinned() else value

    def _alloc_pressure_slab(self, batch_size: int, n_frames: int) -> torch.Tensor:
        key = (int(batch_size), int(n_frames))
        ring_len = self.prefetch_depth + 2
        if key not in self._pin_rings:
            slabs = []
            for _ in range(ring_len):
                buf = torch.empty((batch_size, n_frames, SIDE, SIDE), dtype=torch.float32)
                if self.pin_memory:
                    buf = buf.pin_memory()
                slabs.append(buf)
            self._pin_rings[key] = (slabs, 0)
        slabs, cursor = self._pin_rings[key]
        slab = slabs[cursor]
        self._pin_rings[key] = (slabs, (cursor + 1) % len(slabs))
        return slab

    def _read(self, cases, frames, weights, block):
        indices = np.asarray(frames, dtype=np.int64)
        if indices.shape != (FRAME_BUDGET,) or np.any(indices[1:] <= indices[:-1]):
            raise ValueError("Expected 64 ordered native frames")
        paths = [self._paths[c] for c in cases]
        inv_scale = float(1.0 / self.host.scale)
        # Single pinned slab for ALL 64 frames, opened ONCE per shot!
        slab = self._alloc_pressure_slab(len(cases), len(indices))
        np_slab = slab.numpy()
        tasks = [(paths[i], indices, np_slab[i]) for i in range(len(cases))]
        list(self._io_pool.map(_read_all_64_frames_once, tasks))
        slab.mul_(inv_scale)

        velocity = self.host.tensor(np.stack([self.velocity[medium] for medium, _ in cases]))
        sources = self.host.tensor(np.stack([self.host.part.source_table[shot] for _, shot in cases]))
        if self.load_b5:
            receivers = self._pin(self.host.tensor(np.stack([self.b5[case][indices] for case in cases])) * inv_scale)
        else:
            receivers = None
        return PreparedBatchV2(frames, weights, self._pin(velocity), self._pin(sources), (slab,), receivers)

    def _queue_one(self, sampler, cases, *, block):
        cases = tuple(map(tuple, cases))
        saved_live = deepcopy(sampler.rng.bit_generator.state)
        try:
            if self._queue:
                sampler.rng.bit_generator.state = deepcopy(self._queue[-1].rng_after)
            before = deepcopy(sampler.rng.bit_generator.state)
            frames, weights = sampler.sample(cases)
            after = deepcopy(sampler.rng.bit_generator.state)
        finally:
            sampler.rng.bit_generator.state = saved_live
        future = self._batch_pool.submit(self._read, cases, frames, weights, block)
        self._queue.append(_PendingV2(cases, before, after, future))

    def prefetch(self, sampler, cases, *, block):
        self._queue_one(sampler, cases, block=block)

    def prefetch_ahead(self, sampler, order, start_offset: int, batch_size: int, *, block: int):
        cursor = int(start_offset)
        if self._queue:
            cursor += sum(len(item.cases) for item in self._queue)
        total = len(order)
        while len(self._queue) < self.prefetch_depth and cursor < total:
            nxt = order[cursor : cursor + batch_size]
            if not nxt:
                break
            self._queue_one(sampler, nxt, block=block)
            cursor += len(nxt)

    def consume(self, sampler, cases):
        if not self._queue:
            raise ValueError("No prefetched native batch is queued")
        pending = self._queue.popleft()
        if tuple(map(tuple, cases)) != pending.cases:
            raise ValueError("Prefetched native labels do not match the training order")
        if sampler.rng.bit_generator.state != pending.rng_before:
            raise ValueError("The adaptive sampler advanced before consuming prefetched labels")
        result = pending.future.result()
        sampler.rng.bit_generator.state = pending.rng_after
        return result

    def discard(self, *, wait=False):
        while self._queue:
            pending = self._queue.popleft()
            if not pending.future.cancel() and wait:
                try:
                    pending.future.result()
                except Exception:
                    pass


__all__ = ["FastMacroStepTrainIOV2", "PreparedBatchV2"]
