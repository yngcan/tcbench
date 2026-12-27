"""Exact small-graph NetMF matrix with chronological alignment and an LR decoder."""
import numpy as np
from ..base import BaseEmbedding
from ...utils.matrices import adjacency, transition


def factorize(graph, cfg):
    a = adjacency(graph)
    p = transition(a)
    power = p.copy()
    context = power.copy()
    for _ in range(1, cfg["window"]):
        power = power @ p
        context += power
    context *= a.sum() / (cfg["window"] * cfg["negative_samples"])
    context /= a.sum(0).clip(min=1)
    ppmi = np.log(np.maximum(1., context))
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    d = min(len(a), cfg["dim"])
    z = u[:, :d]*np.sqrt(s[:d])
    return np.pad(z, ((0, 0), (0, cfg["dim"]-d)))


class NetMF(BaseEmbedding):
    name = "NetMF"

    neural = False

    def vectorizers(self, params):
        return [lambda g: factorize(g, params)]
