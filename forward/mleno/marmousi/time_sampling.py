"""SCNO stage 2: native-time sampling, mmap reads, and explicit loss statistics.

This module has no model dependency.  It preserves the native [t,z,x] grid and
never decodes or reads a dense array only to discard frames afterwards.
All temporal intervals are half-open, with frame 800 denoting 4.000 s.

Loss convention: time is SUMMED.  A frame's spatial error can be SUM or MEAN,
but its cached reference energy MUST use the identical convention.  Dividing
by the selected-frame count, estimated reference energy, or temporal block
length changes the objective and is intentionally not provided here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

TIME_PLAN_VERSION = "scno-native-time-v1-pcg64"
ENERGY_CACHE_VERSION = "scno-full-window-energy-v1"
NATIVE_SHAPE = (801, 201, 201)
DT_SECONDS = 0.005
MODES = ("dense801", "sparse150", "late198", "sparse64")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _readonly(values: Any, dtype: Any) -> np.ndarray:
    a = np.asarray(values, dtype=dtype).copy()
    a.flags.writeable = False
    return a


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return int(value)


def _slots(values: Any, *, allow_empty: bool = False, nframes: int = 801) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError("frame indices must be a one-dimensional integer array")
    if not allow_empty and not len(a):
        raise ValueError("frame indices must not be empty")
    if len(a) and (np.any(np.diff(a.astype(np.int64)) <= 0) or a[0] < 0 or a[-1] >= nframes):
        raise ValueError("frame indices must be sorted, unique and within the native record")
    return a.astype(np.int64, copy=False)


def pressure_boxes(mode: str = "sparse150") -> tuple[np.ndarray, ...]:
    """Disjoint boxes partition all 801 frames; one frame is selected per box."""
    if mode not in MODES:
        raise ValueError(f"unknown time mode {mode!r}; expected {MODES}")
    if mode == "dense801":
        return tuple(_readonly([i], np.int64) for i in range(801))
    if mode == "sparse64":
        # Keep the initial pair and 4 s endpoint. Strata also respect the full
        # pressure, source-difference and terminal-loss window boundaries.
        boxes = [np.array([i], dtype=np.int64) for i in (0, 1)]
        for lo, hi, count in ((2, 70, 12), (70, 100, 3), (100, 150, 5),
                              (150, 251, 16), (251, 400, 8), (400, 700, 10),
                              (700, 780, 4), (780, 800, 3)):
            boxes.extend(np.array_split(np.arange(lo, hi, dtype=np.int64), count))
        boxes.append(np.array([800], dtype=np.int64))
        return tuple(_readonly(box, np.int64) for box in boxes)
    boxes = [np.array([0], dtype=np.int64)]
    for lo, hi, count in ((1, 100, 16), (100, 400, 40), (400, 700, 40),
                          (700, 780, 80 if mode == "late198" else 32)):
        boxes.extend(np.array_split(np.arange(lo, hi, dtype=np.int64), count))
    boxes.extend(np.array([i], dtype=np.int64) for i in range(780, 801))
    return tuple(_readonly(box, np.int64) for box in boxes)


@dataclass(frozen=True)
class FramePlan:
    seed: int
    global_step: int
    mode: str
    pressure_slots: np.ndarray
    pressure_weights: np.ndarray
    physics_centers: np.ndarray
    physics_neighbors: np.ndarray  # [six centers, (-1,0,+1)]
    physics_slots: np.ndarray
    query_slots: np.ndarray
    version: str = TIME_PLAN_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "numpy_version": np.__version__,
                "rng": "numpy.random.Generator(PCG64(SeedSequence))",
                "seed": self.seed, "global_step": self.global_step, "mode": self.mode,
                "pressure_slots": self.pressure_slots.tolist(),
                "pressure_weights": self.pressure_weights.tolist(),
                "physics_centers": self.physics_centers.tolist(),
                "physics_neighbors": self.physics_neighbors.tolist(),
                "query_slots": self.query_slots.tolist()}

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    @property
    def times_seconds(self) -> np.ndarray:
        return self.query_slots.astype(np.float64) * DT_SECONDS

    def weights_for(self, slots: Any) -> np.ndarray:
        """Zero for P-only frames, inverse inclusion probability for frames in S."""
        requested = np.asarray(slots)
        if requested.dtype.kind not in "iu":
            raise ValueError("requested slots must be integers")
        if requested.size and (np.min(requested) < 0 or np.max(requested) > 800):
            raise ValueError("requested slot outside [0,800]")
        dense = np.zeros(801, dtype=np.float32)
        dense[self.pressure_slots] = self.pressure_weights
        return dense[requested]


def training_frame_plan(seed: int, global_step: int,
                        mode: str = "sparse150") -> FramePlan:
    """A pure function of seed, updates-completed index, mode and code/NumPy version.

    global_step = updates_completed BEFORE this update, not a prefetch position.
    Thus recovery_13614 uses global_step=13614 for its next (13615th) update.
    All 64 shots receive the same instance of this plan.  The physical RNG is
    independent of the time-density mode, enabling paired dense/sparse tests.
    """
    seed = _nonnegative_int(seed, "seed")
    step = _nonnegative_int(global_step, "global_step")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 617, step])))
    boxes = pressure_boxes(mode)
    selected = [int(box[0] if len(box) == 1 else rng.choice(box)) for box in boxes]
    weights = [float(len(box)) for box in boxes]
    physics_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, 491, step])))
    centers = np.concatenate([
        physics_rng.choice(np.arange(max(1, lo), min(800, hi)), 2, replace=False)
        for lo, hi in ((0, 100), (100, 400), (400, 801))
    ])
    neighbors = centers[:, None] + np.arange(-1, 2, dtype=np.int64)[None, :]
    physical = np.unique(neighbors)
    query = np.union1d(selected, physical)
    result = FramePlan(seed, step, mode,
                       _readonly(selected, np.int64), _readonly(weights, np.float32),
                       _readonly(centers, np.int64), _readonly(neighbors, np.int64),
                       _readonly(physical, np.int64), _readonly(query, np.int64))
    validate_frame_plan(result)
    return result


def validate_frame_plan(plan: FramePlan) -> None:
    expected = {"dense801": 801, "sparse150": 150, "late198": 198, "sparse64": 64}
    if plan.version != TIME_PLAN_VERSION or plan.mode not in expected:
        raise ValueError("unsupported time-plan version or mode")
    s = _slots(plan.pressure_slots)
    q = _slots(plan.query_slots)
    p = _slots(plan.physics_slots)
    if len(s) != expected[plan.mode] or len(plan.pressure_weights) != len(s):
        raise ValueError("incorrect pressure sample count")
    if not np.isfinite(plan.pressure_weights).all() or np.any(plan.pressure_weights <= 0):
        raise ValueError("invalid pressure weights")
    if float(plan.pressure_weights.sum(dtype=np.float64)) != 801.0:
        raise ValueError("time weights do not recover the 801-frame record")
    for i, box in enumerate(pressure_boxes(plan.mode)):
        if s[i] not in box or plan.pressure_weights[i] != len(box):
            raise ValueError("a sample/weight does not match its time box")
    if plan.physics_centers.shape != (6,) or plan.physics_neighbors.shape != (6, 3):
        raise ValueError("six physical centers and six native three-frame stencils required")
    if not np.array_equal(plan.physics_neighbors,
                          plan.physics_centers[:, None] + np.arange(-1, 2)[None, :]):
        raise ValueError("physical neighbors are not native consecutive frames")
    for i, (lo, hi) in enumerate(((1, 100), (100, 400), (400, 800))):
        c = plan.physics_centers[2*i:2*i+2]
        if np.any(c < lo) or np.any(c >= hi) or len(np.unique(c)) != 2:
            raise ValueError("physical centers do not follow the three source windows")
    if not np.array_equal(p, np.unique(plan.physics_neighbors)):
        raise ValueError("physical frame set mismatch")
    if not np.array_equal(q, np.union1d(s, p)):
        raise ValueError("query frames must be exactly S union P")


def index_positions(sorted_reference: Any, requested: Any) -> np.ndarray:
    """Map arbitrary-shaped native indices to positions, preserving requested order."""
    reference = _slots(sorted_reference)
    request = np.asarray(requested)
    if request.dtype.kind not in "iu":
        raise ValueError("requested indices must be integers")
    positions = np.searchsorted(reference, request)
    if np.any(positions >= len(reference)):
        raise KeyError("requested native frame is missing")
    if not np.array_equal(reference[positions], request):
        raise KeyError("requested native frame is missing")
    return positions


@dataclass(frozen=True)
class DecodeBlock:
    slots: np.ndarray
    pressure_weights: np.ndarray
    physics_positions: np.ndarray | None  # [6,3], present only on the P block

    @property
    def times_seconds(self) -> np.ndarray:
        return self.slots.astype(np.float64) * DT_SECONDS


def decode_blocks(plan: FramePlan, max_frames: int = 120) -> tuple[DecodeBlock, ...]:
    """Each query frame occurs once; S intersect P is supervised in the P block.

    All physical stencils stay in one independent block (at most 18 frames).
    No temporal convolution may treat consecutive rows of this block as native
    neighboring times: use physics_positions and original native times instead.
    """
    max_frames = _nonnegative_int(max_frames, "max_frames")
    if max_frames < len(plan.physics_slots):
        raise ValueError("max_frames must accommodate the complete physical block")
    blocks = [DecodeBlock(plan.physics_slots,
                          _readonly(plan.weights_for(plan.physics_slots), np.float32),
                          _readonly(index_positions(plan.physics_slots,
                                                    plan.physics_neighbors), np.int64))]
    remainder = np.setdiff1d(plan.pressure_slots, plan.physics_slots, assume_unique=True)
    for start in range(0, len(remainder), max_frames):
        slots = _readonly(remainder[start:start+max_frames], np.int64)
        blocks.append(DecodeBlock(slots, _readonly(plan.weights_for(slots), np.float32), None))
    return tuple(blocks)


@dataclass(frozen=True)
class ReadStats:
    logical_bytes: int
    frame_count: int
    contiguous_runs: int


def open_pressure(path: str | os.PathLike[str],
                  expected_shape: tuple[int, int, int] = NATIVE_SHAPE) -> np.memmap:
    """Open only as a read-only .npy mmap; reject layouts with hidden copy costs."""
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(a, np.memmap):
        raise TypeError("pressure reference must be an uncompressed .npy memmap")
    if a.shape != expected_shape or a.dtype != np.dtype(np.float32):
        raise ValueError(f"expected float32 {expected_shape}, got {a.dtype} {a.shape}")
    if not a.flags.c_contiguous or a.flags.writeable:
        raise ValueError("pressure reference must be C-contiguous and read-only")
    return a


def copy_selected_frames(pressure_mmap: np.ndarray, sorted_slots: Any,
                         out: np.ndarray) -> ReadStats:
    """Copy only selected contiguous runs directly into caller-owned host memory.

    out may be a NumPy view of a CPU pinned-memory Torch tensor.  Keeping the
    tensor owner alive through the H2D completion event is the caller's job.
    logical_bytes counts requested payload, NOT filesystem reads or cache hits.
    """
    if pressure_mmap.ndim != 3 or pressure_mmap.dtype != np.dtype(np.float32):
        raise ValueError("pressure source must have float32 [t,z,x] layout")
    if not pressure_mmap.flags.c_contiguous or pressure_mmap.flags.writeable:
        raise ValueError("pressure source must be C-contiguous and read-only")
    slots = _slots(sorted_slots, nframes=pressure_mmap.shape[0])
    if out.shape != (len(slots), *pressure_mmap.shape[1:]):
        raise ValueError("output shape differs from requested frames")
    if out.dtype != pressure_mmap.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError("output must be writable C-contiguous float32")
    if np.may_share_memory(out, pressure_mmap):
        raise ValueError("output must not overlap the read-only pressure reference")
    stops = np.r_[np.flatnonzero(np.diff(slots) > 1) + 1, len(slots)]
    start = 0
    for stop in stops:
        lo, hi = int(slots[start]), int(slots[stop - 1]) + 1
        np.copyto(out[start:stop], pressure_mmap[lo:hi], casting="no")
        start = int(stop)
    return ReadStats(int(out.nbytes), len(slots), len(stops))


def pack_pressure_mmaps(pressure_mmaps: Sequence[np.ndarray], sorted_slots: Any,
                        out: np.ndarray) -> ReadStats:
    """Pack [shot, selected-native-time, z, x] without a dense intermediate."""
    if not pressure_mmaps:
        raise ValueError("at least one pressure mmap is required")
    slots = _slots(sorted_slots, nframes=pressure_mmaps[0].shape[0])
    expected = (len(pressure_mmaps), len(slots), *pressure_mmaps[0].shape[1:])
    if out.shape != expected:
        raise ValueError(f"packed output must have shape {expected}")
    stats = [copy_selected_frames(source, slots, out[j])
             for j, source in enumerate(pressure_mmaps)]
    return ReadStats(sum(s.logical_bytes for s in stats),
                     sum(s.frame_count for s in stats),
                     sum(s.contiguous_runs for s in stats))


def missing_probe_slots(main_slots: Any, probe_slots: Any) -> np.ndarray:
    """Only the probe's own four shots need these supplementary target frames."""
    available = _slots(main_slots)
    wanted = np.asarray(probe_slots)
    if wanted.dtype.kind not in "iu" or np.any(wanted < 0) or np.any(wanted >= 801):
        raise ValueError("invalid probe native-time indices")
    return np.setdiff1d(np.unique(wanted), available, assume_unique=True)


@dataclass(frozen=True)
class EnergyWindow:
    name: str
    lo: int
    hi: int
    zlo: int = 0
    zhi: int | None = None
    xlo: int = 0
    xhi: int | None = None

    def validate(self, shape: tuple[int, int, int]) -> None:
        nt, nz, nx = shape
        if not self.name or not (0 <= self.lo < self.hi <= nt):
            raise ValueError("invalid energy window name or temporal bounds")
        if not (0 <= self.zlo < (nz if self.zhi is None else self.zhi) <= nz):
            raise ValueError("invalid depth window")
        if not (0 <= self.xlo < (nx if self.xhi is None else self.xhi) <= nx):
            raise ValueError("invalid lateral window")

    @property
    def length(self) -> int:
        return self.hi - self.lo

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "lo": self.lo, "hi": self.hi,
                "zlo": self.zlo, "zhi": self.zhi,
                "xlo": self.xlo, "xhi": self.xhi}


PRESSURE_WINDOWS = (
    EnergyWindow("full", 0, 801),
    EnergyWindow("deep", 100, 400, 60, 180),
    EnergyWindow("tail700", 700, 801),
    EnergyWindow("tail780", 780, 801),
    EnergyWindow("end800", 800, 801),
)
PAIR_WINDOW = EnergyWindow("pair100_400", 100, 400)


def _space_reduce(squared: np.ndarray, reduction: str) -> np.ndarray:
    if reduction == "sum":
        return squared.sum(axis=(-2, -1), dtype=np.float64)
    if reduction == "mean":
        return squared.mean(axis=(-2, -1), dtype=np.float64)
    raise ValueError("space_reduction must be 'sum' or 'mean'")


def weighted_window_numerator(prediction: np.ndarray, reference: np.ndarray,
                               slots: Any, weights: Any, window: EnergyWindow,
                               *, space_reduction: str) -> np.ndarray:
    """Return one float64 weighted error sum per shot for an arbitrary block.

    Inputs [shot,k,z,x] are in the same pressure units as the cached energies.
    weights are aligned with slots and may be zero on P-only frames.  The output
    is additive across disjoint temporal blocks; do not take a square root here.
    """
    pred, ref = np.asarray(prediction), np.asarray(reference)
    if pred.ndim != 4 or pred.shape != ref.shape:
        raise ValueError("prediction and reference must have equal [shot,k,z,x] shape")
    frame_ids = _slots(slots, nframes=801)
    w = np.asarray(weights, dtype=np.float64)
    if pred.shape[1] != len(frame_ids) or w.shape != frame_ids.shape:
        raise ValueError("slots, weights and block time dimension must agree")
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be finite and nonnegative")
    window.validate((801, *pred.shape[-2:]))
    mask = (frame_ids >= window.lo) & (frame_ids < window.hi) & (w > 0)
    if not np.any(mask):
        return np.zeros(pred.shape[0], dtype=np.float64)
    error = (pred[:, mask, window.zlo:window.zhi, window.xlo:window.xhi].astype(np.float64)
             - ref[:, mask, window.zlo:window.zhi, window.xlo:window.xhi].astype(np.float64))
    per_frame = _space_reduce(np.square(error), space_reduction)
    return np.sum(per_frame * w[mask][None, :], axis=1, dtype=np.float64)


def weighted_pair_numerators(prediction: np.ndarray, reference: np.ndarray,
                              slots: Any, weights: Any,
                              global_pairs: Sequence[tuple[int, int]], *,
                              shot_offset: int = 0,
                              window: EnergyWindow = PAIR_WINDOW,
                              space_reduction: str) -> tuple[np.ndarray, np.ndarray]:
    """Pair loss on global batch rows; refuse a pair split across microbatches.

    Returns (indices_in_global_pairs, per_pair_numerator). Pairs wholly outside
    this microbatch are skipped; encountering exactly one endpoint is an error.
    Preserve the original pair ordering and normalization in the trainer.
    """
    pred, ref = np.asarray(prediction), np.asarray(reference)
    if pred.ndim != 4 or pred.shape != ref.shape:
        raise ValueError("prediction and reference must have equal [shot,k,z,x] shape")
    begin = _nonnegative_int(shot_offset, "shot_offset")
    end = begin + pred.shape[0]
    ids, local_pairs = [], []
    for i, pair in enumerate(global_pairs):
        if len(pair) != 2 or pair[0] == pair[1] or min(pair) < 0:
            raise ValueError("pair must contain two different nonnegative global row indices")
        inside = [begin <= int(p) < end for p in pair]
        if any(inside) and not all(inside):
            raise ValueError("a source pair crosses this microbatch boundary")
        if all(inside):
            ids.append(i)
            local_pairs.append((int(pair[0]) - begin, int(pair[1]) - begin))
    if not ids:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    left, right = np.asarray(local_pairs, dtype=np.int64).T
    # Cast before differencing, so the float64 audit is not rounded twice.
    pd = pred[left].astype(np.float64) - pred[right].astype(np.float64)
    rd = ref[left].astype(np.float64) - ref[right].astype(np.float64)
    return (np.asarray(ids, dtype=np.int64),
            weighted_window_numerator(pd, rd, slots, weights, window,
                                      space_reduction=space_reduction))


def full_window_energies(pressure: np.ndarray,
                         windows: Sequence[EnergyWindow] = PRESSURE_WINDOWS, *,
                         space_reduction: str,
                         chunk_frames: int = 32) -> dict[str, float]:
    """One-time full-window label scan, accumulated in float64, without a full copy.

    The pressure array must already be in the same units/transform as the loss.
    This function is for preprocessing, not for a sparse training update.
    """
    if pressure.ndim != 3 or pressure.dtype.kind != "f":
        raise ValueError("pressure must have floating [t,z,x] layout")
    if chunk_frames < 1 or space_reduction not in ("sum", "mean"):
        raise ValueError("invalid chunk size or spatial reduction")
    if len({w.name for w in windows}) != len(windows):
        raise ValueError("energy window names must be unique")
    totals = {w.name: 0.0 for w in windows}
    for window in windows:
        window.validate(pressure.shape)
    for start in range(0, pressure.shape[0], chunk_frames):
        stop = min(start + chunk_frames, pressure.shape[0])
        block = pressure[start:stop]
        for window in windows:
            lo, hi = max(start, window.lo), min(stop, window.hi)
            if lo >= hi:
                continue
            values = block[lo-start:hi-start, window.zlo:window.zhi,
                           window.xlo:window.xhi].astype(np.float64)
            totals[window.name] += float(_space_reduce(np.square(values),
                                                       space_reduction).sum(dtype=np.float64))
    if not all(math.isfinite(x) and x >= 0 for x in totals.values()):
        raise ValueError("reference energies contain NaN/Inf or invalid values")
    return totals


def full_pair_energy(left: np.ndarray, right: np.ndarray, *,
                      window: EnergyWindow = PAIR_WINDOW,
                      space_reduction: str,
                      chunk_frames: int = 32) -> float:
    """Energy of the reference shot difference, never a sum of individual energies."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("paired pressure records must have equal [t,z,x] shapes")
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    window.validate(left.shape)
    total = 0.0
    for start in range(window.lo, window.hi, chunk_frames):
        stop = min(start + chunk_frames, window.hi)
        a = left[start:stop, window.zlo:window.zhi, window.xlo:window.xhi].astype(np.float64)
        b = right[start:stop, window.zlo:window.zhi, window.xlo:window.xhi].astype(np.float64)
        total += float(_space_reduce(np.square(a-b), space_reduction).sum(dtype=np.float64))
    if not math.isfinite(total) or total < 0:
        raise ValueError("reference pair energy is invalid")
    return total


def complete_window_denominator(energy: Any, *, window_frames: int,
                                 floor_per_frame: Any) -> np.ndarray:
    """max(full energy, N_window * existing floor_per_frame).

    Supply the trainer's existing per-frame floor in its current spatial/pressure
    convention.  It may differ by shot or window.  No new epsilon is chosen.
    If the old code stores a full-window floor, convert it to this convention
    before calling.  A zero energy AND zero floor is rejected rather than hidden.
    """
    if not isinstance(window_frames, (int, np.integer)) or window_frames < 1:
        raise ValueError("window_frames must be a positive integer")
    e = np.asarray(energy, dtype=np.float64)
    f = np.asarray(floor_per_frame, dtype=np.float64)
    if not np.isfinite(e).all() or not np.isfinite(f).all() or np.any(e < 0) or np.any(f < 0):
        raise ValueError("energies and floors must be finite and nonnegative")
    denom = np.maximum(e, f * int(window_frames))
    if np.any(denom <= 0):
        raise ValueError("zero reference energy requires the existing positive floor")
    return denom


def source_identity(path: str | os.PathLike[str], *,
                     label_version: str, content_identity: str) -> dict[str, Any]:
    """Bind a cache to an immutable label manifest identity plus file metadata.

    content_identity must come from the reference-label manifest/audit.  It is
    not computed from sampled frames. Size/mtime alone are not content hashes.
    """
    if not label_version or not content_identity:
        raise ValueError("label_version and audited content_identity are required")
    p = Path(path).resolve(strict=True)
    st = p.stat()
    return {"path": str(p), "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
            "label_version": label_version, "content_identity": content_identity}


def energy_cache_key(*, source_identities: Sequence[Mapping[str, Any]],
                     medium_id: str, shot_ids: Sequence[str | int],
                     units: str, transform_version: str,
                     grid: Mapping[str, Any], windows: Sequence[EnergyWindow],
                     space_reduction: str) -> dict[str, Any]:
    """Explicit metadata for shot or pair caches; includes transform and all windows."""
    if len(source_identities) not in (1, 2) or len(source_identities) != len(shot_ids):
        raise ValueError("supply one source for a shot or two for an ordered shot pair")
    if not medium_id or not units or not transform_version or not grid:
        raise ValueError("medium, pressure units, transform version and grid are required")
    if space_reduction not in ("sum", "mean"):
        raise ValueError("invalid spatial reduction")
    for source in source_identities:
        if not source.get("label_version") or not source.get("content_identity"):
            raise ValueError("each source needs a versioned, audited content identity")
    if len({w.name for w in windows}) != len(windows):
        raise ValueError("cache windows must have distinct names")
    return {"cache_version": ENERGY_CACHE_VERSION, "sources": list(source_identities),
            "medium_id": medium_id, "shot_ids": list(shot_ids), "units": units,
            "transform_version": transform_version, "grid": dict(grid),
            "axis_order": "t,z,x", "time_reduction": "sum",
            "space_reduction": space_reduction, "accumulator_dtype": "float64",
            "windows": [w.to_dict() for w in windows]}


class EnergyCache:
    """Atomic JSON cache of full-window statistics. This never chooses loss floors."""

    def __init__(self, directory: str | os.PathLike[str]):
        self.directory = Path(directory)

    def _path(self, key: Mapping[str, Any]) -> Path:
        return self.directory / f"{_digest(dict(key))}.json"

    def load(self, key: Mapping[str, Any]) -> dict[str, float] | None:
        path = self._path(key)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if _canonical(payload.get("key")) != _canonical(dict(key)):
            raise ValueError(f"energy-cache identity mismatch: {path}")
        values = self._validate_values(key, payload.get("energies"))
        if payload.get("payload_digest") != _digest({"key": dict(key), "energies": values}):
            raise ValueError(f"energy-cache payload digest mismatch: {path}")
        return values

    @staticmethod
    def _validate_values(key: Mapping[str, Any], energies: Any) -> dict[str, float]:
        if not isinstance(energies, dict):
            raise ValueError("cache energies must be a named mapping")
        expected = {w["name"] for w in key["windows"]}
        if set(energies) != expected:
            raise ValueError("cache energy windows differ from the required windows")
        values = {str(name): float(value) for name, value in energies.items()}
        if not all(math.isfinite(x) and x >= 0 for x in values.values()):
            raise ValueError("cache contains invalid energy values")
        return values

    def store(self, key: Mapping[str, Any], energies: Mapping[str, float]) -> Path:
        values = self._validate_values(key, dict(energies))
        payload = {"key": dict(key), "energies": values}
        payload["payload_digest"] = _digest(payload)
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self._path(key)
        fd, temporary = tempfile.mkstemp(prefix=".energy-", suffix=".json", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(_canonical(payload) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except BaseException:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise
        return destination


def structural_bytes(frame_count: int, shots: int = 64,
                     spatial_shape: tuple[int, int] = (201, 201)) -> int:
    """Requested float32 pressure payload; excludes B5, energies and I/O amplification."""
    return int(shots) * int(frame_count) * math.prod(spatial_shape) * np.dtype(np.float32).itemsize


__all__ = ["TIME_PLAN_VERSION", "NATIVE_SHAPE", "DT_SECONDS", "MODES", "FramePlan",
           "DecodeBlock", "ReadStats", "training_frame_plan", "validate_frame_plan",
           "pressure_boxes", "decode_blocks", "index_positions", "open_pressure",
           "copy_selected_frames", "pack_pressure_mmaps", "missing_probe_slots",
           "EnergyWindow", "PRESSURE_WINDOWS", "PAIR_WINDOW", "weighted_window_numerator",
           "weighted_pair_numerators", "full_window_energies", "full_pair_energy",
           "complete_window_denominator", "source_identity", "energy_cache_key",
           "EnergyCache", "structural_bytes"]
