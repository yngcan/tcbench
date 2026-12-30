"""Uniform sampling without replacement. No topology-based filtering."""
import numpy as np
from ..config import load_config


class InsufficientNegatives(ValueError):
    """The requested count or hard-negative quota cannot be drawn without replacement."""


def count(x):
    return int(np.floor(x + .5))


def draw(pool, size, rng):
    if size < 0 or size > len(pool):
        raise ValueError(f"Requested {size} samples from a pool of {len(pool)}.")
    return rng.choice(pool, size, replace=False)


def positive_sampling(positive_edges, ratio=1., seed=None):
    if not 0 < ratio <= 1:
        raise ValueError("positive_ratio must be in (0, 1].")
    p = np.asarray(positive_edges)
    rng = np.random.default_rng(load_config()["sampling"]["seed"] if seed is None else seed)
    return p[np.sort(draw(np.arange(len(p)), count(len(p)*ratio), rng))]


def uniform(eligible, counts, seed):
    rng = np.random.default_rng(seed)
    remaining = eligible.copy()
    source = np.zeros(len(eligible), dtype=np.int8)
    previous = 0
    for size in counts:
        ix = draw(np.flatnonzero(remaining), size-previous, rng)
        source[ix] = 1
        remaining[ix] = False
        previous = size
        yield source.copy()
