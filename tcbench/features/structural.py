"""Network overlap and related pair features."""
from math import log
import numpy as np
from .node import degrees


def neighborhood(graph, pairs):
    """Return CN, AA, RA in input order, including unsorted pairs."""
    g = graph.g
    n = len(g)
    neighbors = [np.array(list(g[u]), dtype=int) for u in range(n)]
    deg = degrees(graph)
    order = np.argsort(pairs[:, 0], kind="stable")
    u, v = pairs[order].T
    cut = np.searchsorted(u, np.arange(n+1))
    out = np.zeros((3, len(pairs)))
    for node in range(n):
        lo, hi = cut[node:node+2]
        if hi == lo:
            continue
        cn, aa, ra = np.zeros((3, n))
        for k in neighbors[node]:
            if deg[k] < 2:
                continue
            targets = neighbors[k]
            cn[targets] += 1
            aa[targets] += 1 / log(int(deg[k]))
            ra[targets] += 1 / int(deg[k])
        ix = v[lo:hi]
        out[:, order[lo:hi]] = cn[ix], aa[ix], ra[ix]
    return out


def structural_features(graph, pairs):
    pairs = np.asarray(pairs)
    i, j = pairs.T
    deg = degrees(graph)
    cn, aa, ra = neighborhood(graph, pairs)
    union = deg[i] + deg[j] - cn
    cols = [np.log1p(cn), np.log1p(aa), np.log1p(ra),
            np.divide(cn, union, out=np.zeros_like(cn), where=union > 0),
            np.log1p(deg[i]*deg[j])]
    return np.column_stack(cols)
