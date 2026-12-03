"""Persistent multi-batch pipelined I/O and 1/4 Sobol full-model traversal."""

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
RECIPE_ORDER = ("A", "B", "C", "D", "E", "F")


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
class PreparedBatch:
    frames: np.ndarray
    weights: np.ndarray
    velocity: torch.Tensor
    source: torch.Tensor
    pressure: tuple[torch.Tensor, ...]
    receivers: torch.Tensor


@dataclass
class _Pending:
    cases: tuple
    rng_before: dict
    rng_after: dict
    future: object


def _read_shot_frames(args):
    path, slots, out_row = args
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (FRAMES, SIDE, SIDE) or arr.dtype != np.float32:
        raise ValueError(f"Expected registered float32 native pressure: {path}")
    for row, slot in enumerate(slots):
        np.copyto(out_row[row], arr[int(slot)], casting="no")


class FastMacroStepTrainIO:
    """Persistent thread pool + multi-batch prefetch queue + reusable pinned buffers."""

    def __init__(self, engine, registered, *, workers=24, pin_memory=True, prefetch_depth=1):
        self.host = _HostArchive(engine.part, engine.scale)
        self.workers = max(1, int(workers))
        self.pin_memory = bool(pin_memory)
        self.prefetch_depth = max(1, int(prefetch_depth))
        ordered = sorted(map(tuple, registered))
        media = sorted({medium for medium, _ in ordered})
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=min(self.workers, 16)) as pool:
            self.velocity = dict(zip(media, pool.map(self._load_velocity, media), strict=True))
            self.b5 = dict(zip(ordered, pool.map(self._load_receivers, ordered), strict=True))
        self._paths = {case: Path(self.host.part.directory(case)) / "pressure.npy" for case in ordered}
        self.receipt = {
            "io_implementation": "FastMacroStepTrainIO",
            "workers": self.workers,
            "prefetch_depth": self.prefetch_depth,
            "registered_velocity_models_cached": len(self.velocity),
            "registered_b5_traces_cached": len(self.b5),
            "velocity_bytes": sum(array.nbytes for array in self.velocity.values()),
            "b5_bytes": sum(array.nbytes for array in self.b5.values()),
            "cache_seconds": perf_counter() - start,
            "pressure_label_frames_per_sample": FRAME_BUDGET,
            "pin_training_batches": self.pin_memory,
        }
        self._io_pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="fast-shot-io")
        self._batch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-batch-q")
        self._queue: deque[_Pending] = deque()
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
        chunks = []
        inv_scale = float(1.0 / self.host.scale)
        for first in range(0, len(indices), block):
            sub_idx = indices[first:first + block]
            slab = self._alloc_pressure_slab(len(cases), len(sub_idx))
            np_slab = slab.numpy()
            tasks = [(paths[i], sub_idx, np_slab[i]) for i in range(len(cases))]
            list(self._io_pool.map(_read_shot_frames, tasks))
            slab.mul_(inv_scale)
            chunks.append(slab)
        velocity = self.host.tensor(np.stack([self.velocity[medium] for medium, _ in cases]))
        sources = self.host.tensor(np.stack([self.host.part.source_table[shot] for _, shot in cases]))
        receivers = self.host.tensor(np.stack([self.b5[case][indices] for case in cases])) * inv_scale
        return PreparedBatch(frames, weights, self._pin(velocity), self._pin(sources), tuple(chunks), self._pin(receivers))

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
        self._queue.append(_Pending(cases, before, after, future))

    def prefetch(self, sampler, cases, *, block):
        """Queue one batch (backward-compatible with MacroStepTrainIO)."""
        self._queue_one(sampler, cases, block=block)

    def prefetch_ahead(self, sampler, order, start_offset: int, batch_size: int, *, block: int):
        """Keep up to self.prefetch_depth consecutive batches prefetched ahead."""
        cursor = int(start_offset)
        if self._queue:
            # Advance cursor past already-queued batches starting from start_offset
            cursor += sum(len(item.cases) for item in self._queue)
        total = len(order)
        while len(self._queue) < self.prefetch_depth and cursor < total:
            nxt = order[cursor:cursor + batch_size]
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


def sobol_quarter_epoch_order(part, groups, seed: int, epoch: int):
    """Low-discrepancy 1/4 Sobol full-model coverage order over all 3,992 shots.

    Each of the 4 disjoint 998-shot quarters covers ALL 998 unique velocity models
    (1 shot per model) with recipe-stratified scrambled Sobol ordering so every
    consecutive slice has balanced A/B/C/D/E/F recipe and velocity coverage.
    All 4 quarters together form an exact permutation of all 3,992 shots.
    """
    n_models = len(groups)
    if any(len(g) != 4 for g in groups) or n_models * 4 != 3992:
        raise ValueError("Expected 998 velocity-model groups of 4 shots each (3,992 total)")

    # Sort models deterministically by (recipe, medium_name) so recipe strata stay contiguous
    sorted_groups = sorted(
        groups,
        key=lambda g: (RECIPE_ORDER.index(part.models[g[0][0]]["recipe"])
                       if part.models[g[0][0]]["recipe"] in RECIPE_ORDER else 99,
                       g[0][0]),
    )
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 104729]))

    # Permute the 4 shots within each velocity model independently
    per_model_shots = [[tuple(g[i]) for i in rng.permutation(4)] for g in sorted_groups]

    # Generate 4 scrambled 1D Sobol sequences (one per quarter) to map models into [0,1)
    # Using Sobol on index space distributes all 6 contiguous recipe strata uniformly across every batch!
    order = []
    for quarter in range(4):
        sobol_seed = int((int(seed) * 1009 + int(epoch) * 9176 + quarter * 65537) & 0x7FFFFFFF)
        engine = torch.quasirandom.SobolEngine(dimension=1, scramble=True, seed=sobol_seed)
        keys = engine.draw(n_models).squeeze(-1).numpy()
        # Rank models by scrambled Sobol keys (stratified low-discrepancy over sorted recipe blocks)
        # Assign each model i -> position key = sobol_value[i], then sort by position key so adjacent
        # indices (same recipe) scatter uniformly across the entire 998-shot quarter!
        inv = np.empty(n_models, dtype=np.int64)
        inv[np.argsort(keys, kind="mergesort")] = np.arange(n_models, dtype=np.int64)
        for idx in inv:
            order.append(per_model_shots[int(idx)][quarter])

    if len(order) != 3992 or len(set(order)) != 3992:
        raise ValueError("Sobol quarter order must cover all 3,992 registered shots exactly once")
    return order
