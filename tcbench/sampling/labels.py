"""First links between already active nodes, in snapshot-local order."""
import numpy as np


def get_positive_edges(graph, future_edges):
    """Keep only first links between known endpoints. Deduplicate across years."""
    if len(future_edges) and future_edges.rows[:, 2].min() < graph.year:
        raise ValueError("Future edges must not precede the forecast.")
    index = {c: i for i, c in enumerate(graph.codes)}
    codes = future_edges.codes
    out = set()
    for u, v in future_edges.rows[:, :2].tolist():
        a, b = index.get(codes[u]), index.get(codes[v])
        if a is not None and b is not None and not graph.g.has_edge(a, b):
            out.add((min(a, b), max(a, b)))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def _labels(graph, pairs, positives):
    n = len(graph.codes)
    pos = np.sort(np.asarray(positives, dtype=int).reshape(-1, 2), axis=1)
    return np.isin(pairs[:, 0]*n+pairs[:, 1], pos[:, 0]*n+pos[:, 1])
