"""Exact finite-window NetMF for undirected graphs. No approximate eigenvalue filter."""
import numpy as np
from .selected import SelectedEmbedding


def context_matrix(graph, cfg):
    a = graph.to_sparse(weighted=cfg.get("weighted", False)).toarray().astype(float, copy=False)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("NetMF requires finite, nonnegative weights")
    degree = a.sum(axis=1)
    inv = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
    transition = inv[:, None]*a
    power = transition
    context = power.copy()
    for _ in range(1, cfg["window"]):
        power = power @ transition
        context += power
    context *= degree.sum() / (cfg["window"]*cfg["negative_samples"])
    context *= inv[None, :]
    np.log(np.maximum(1., context, out=context), out=context)
    return (context+context.T)/2


def factorize(graph, cfg):
    # For a real symmetric matrix, left singular vectors can be obtained
    # from its eigenvectors ordered by absolute eigenvalue, including negative modes.
    matrix = context_matrix(graph, cfg)
    values, vectors = np.linalg.eigh(matrix)
    d = min(len(matrix), cfg["dim"])
    ix = np.argsort(-np.abs(values), kind="stable")[:d]
    z = vectors[:, ix]*np.sqrt(np.abs(values[ix]))
    return np.pad(z, ((0, 0), (0, cfg["dim"]-d)))


class NetMF(SelectedEmbedding):
    name = "NetMF"
    normalize = False

    def vectorizers(self, params):
        return [lambda g: factorize(g, params)]
