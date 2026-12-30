"""Distance weights use only observed co-occurrences before the forecast."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .random import InsufficientNegatives


def distances(graph, pairs):
    n = len(graph.codes)
    if not graph.g.number_of_edges():
        return np.full(len(pairs), np.inf)
    edges = list(graph.g.edges(data=True))
    lengths = np.array([attr.get("weight", 1) for _, _, attr in edges], dtype=float)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Distance sampling requires positive, finite edge weights.")
    i, j = zip(*[(a, b) for a, b, _ in edges])
    matrix = csr_matrix((1. / lengths, (i, j)), shape=(n, n))
    return dijkstra(matrix + matrix.T, directed=False)[tuple(pairs.T)]


def draw_close(distance, eligible, size, rng):
    if not size:
        return np.empty(0, dtype=int)
    pool = np.flatnonzero(eligible & np.isfinite(distance) & (distance > 0))
    if len(pool) < size:
        raise InsufficientNegatives("Too few reachable negatives for the requested hard quota.")
    weights = 1. / distance[pool]
    return rng.choice(pool, size, replace=False, p=weights/weights.sum())
