"""Mixed draws with exact cumulative quotas and disjoint source identities."""
import numpy as np
from .random import count, draw
from .distance import distances, draw_close
from .common_neighbors import common_neighbors


def _quotas(eligible, hard, sizes, fraction, rng):
    remaining = eligible.copy()
    source = np.zeros(len(eligible), dtype=np.int8)
    previous = previous_hard = 0
    for size in sizes:
        quota = count(size*fraction)
        targeted = draw(np.flatnonzero(remaining & hard), quota-previous_hard, rng)
        source[targeted] = 2
        remaining[targeted] = False
        random = draw(np.flatnonzero(remaining), size-previous-len(targeted), rng)
        source[random] = 1
        remaining[random] = False
        previous, previous_hard = size, quota
        yield source.copy()


def _direct_distance(d, eligible, sizes, fraction, seed):
    """Draw hard cases first if a small graph cannot supply the paired reference."""
    rng = np.random.default_rng(seed)
    hard = draw_close(d, eligible, count(sizes[-1]*fraction), rng)
    available = eligible.copy()
    available[hard] = False
    random = draw(np.flatnonzero(available), sizes[-1]-len(hard), rng)
    for size in sizes:
        source = np.zeros(len(eligible), dtype=np.int8)
        quota = count(size*fraction)
        source[hard[:quota]] = 2
        source[random[:size-quota]] = 1
        yield source


def mixed(graph, pairs, eligible, sizes, fraction, method, seed, reference_sizes=(), *, audit=None):
    """Retain the v0.3 paired uniform draws for distance comparisons where feasible."""
    if method not in ("distance", "common_neighbors"):
        raise ValueError("hard_method must be distance or common_neighbors.")
    if audit is None:
        audit = {}
    hard = common_neighbors(graph, pairs)
    if method == "common_neighbors":
        audit["draw_method"] = "common_neighbors"
        yield from _quotas(eligible, hard, sizes, fraction, np.random.default_rng(seed))
        return

    distance = distances(graph, pairs)
    # Reserve the same random block across requested test subsets as in v0.3.
    # Extra reference sizes only define this fixed pool. No extra evaluation is returned.
    requested = sorted(set(sizes) | set(reference_sizes))
    if requested[-1] <= int(eligible.sum()):
        try:
            reference = dict(zip(requested, _quotas(eligible, hard, requested, fraction,
                                                    np.random.default_rng(seed))))
            free = eligible & (reference[requested[-1]] != 1)
            order = draw_close(distance, free, count(requested[-1]*fraction),
                               np.random.default_rng(seed))
        except ValueError as error:
            audit["fallback"] = str(error)
        else:
            audit["draw_method"] = "paired_distance"
            for size in sizes:
                source = (reference[size] == 1).astype(np.int8)
                source[order[:count(size*fraction)]] = 2
                yield source
            return
    else:
        audit["fallback"] = "Insufficient eligible negatives for the reference ratios."
    audit["draw_method"] = "direct_distance"
    yield from _direct_distance(distance, eligible, sizes, fraction, seed)
