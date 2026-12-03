"""Registered 64-frame supervision for the independent 16-step SCNO."""

from copy import deepcopy

import numpy as np
import torch


FRAMES = 801
FRAME_BUDGET = 64
FORCED = (0, 1, 2, 800)
QUOTAS = (8, 5, 5, 5, 5, 5, 5, 5, 2, 2, 2, 2, 2, 2, 4, 5)


def inclusion_probabilities(mass, count):
    """Find positive first-order inclusion probabilities with a fixed sum."""
    lower, upper = 0., 1. / float(mass.min())
    for _ in range(52):
        middle = (lower + upper) / 2.
        if np.minimum(1., middle * mass).sum() < count:
            lower = middle
        else:
            upper = middle
    return np.minimum(1., (lower + upper) / 2. * mass)


class MacroFrameSampler:
    """Share each batch's adaptive slots, and retain a residual archive per shot."""

    def __init__(self, all_registered_keys, seed):
        self.keys = tuple(sorted(map(tuple, all_registered_keys)))
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("Expected distinct registered shots")
        self.index = {key: index for index, key in enumerate(self.keys)}
        self.residual = np.ones((len(self.keys), FRAMES), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def sample(self, keys):
        rows = [self.index[tuple(key)] for key in keys]
        if not rows:
            raise ValueError("The frame budget belongs to a nonempty real batch")
        frames, inverse = [], []
        for macro, quota in enumerate(QUOTAS):
            first = 50 * macro
            last = FRAMES if macro == 15 else first + 50
            anchors = [frame for frame in FORCED if first <= frame < last]
            frames.extend(anchors)
            inverse.extend([1.] * len(anchors))
            pool = np.setdiff1d(np.arange(first, last, dtype=np.int64), anchors)
            count = quota - len(anchors)
            # Draw one weighted time from each consecutive subinterval.
            # This retains nonzero inclusion for every time without clustered slots.
            for bin_frames in np.array_split(pool, count):
                mass = self.residual[np.ix_(rows, bin_frames)].mean(axis=0, dtype=np.float64).clip(.25, 4.)
                probability = mass / mass.sum()
                picked = self.rng.choice(len(bin_frames), p=probability)
                frames.append(int(bin_frames[picked]))
                inverse.append(float(1. / probability[picked]))
        order = np.argsort(frames)
        result = np.asarray(frames, dtype=np.int64)[order], np.asarray(inverse, dtype=np.float32)[order]
        if len(result[0]) != FRAME_BUDGET or len(np.unique(result[0])) != FRAME_BUDGET:
            raise RuntimeError("Expected exactly 64 distinct native label frames")
        return result

    def observe(self, keys, frames, errors):
        values = np.asarray(errors, dtype=np.float32)
        if (values.shape != (len(keys), len(frames)) or not np.isfinite(values).all()
                or (values < 0).any()):
            raise ValueError("Expected finite residual RMS values for each sample and frame")
        # Normalize within each macro window to avoid biasing time selection
        # toward a particular shot amplitude or an early high-energy window.
        for macro in range(16):
            first = 50 * macro
            last = FRAMES if macro == 15 else first + 50
            selected = (frames >= first) & (frames < last)
            window = values[:, selected]
            normalized = (window + 1.e-12) / (window.mean(axis=1, keepdims=True) + 1.e-12)
            where = np.ix_([self.index[tuple(key)] for key in keys], frames[selected])
            self.residual[where] = .8 * self.residual[where] + .2 * np.clip(normalized, .25, 4.)

    def state_dict(self):
        return {"keys": self.keys, "residual": torch.from_numpy(self.residual.copy()),
                "rng": deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, data):
        if tuple(map(tuple, data["keys"])) != self.keys:
            raise ValueError("The adaptive residual archive belongs to a different TRAIN roster")
        values = data["residual"].detach().cpu().numpy()
        if values.shape != self.residual.shape or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid adaptive residual checkpoint")
        self.residual[:] = values
        self.rng.bit_generator.state = deepcopy(data["rng"])
