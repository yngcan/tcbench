"""LINE with weighted positive draws, independent orders, decayed mini-batch SGD."""
import numpy as np
import torch
from .selected import SelectedEmbedding


def distributions(graph, cfg):
    mat = graph.to_sparse(weighted=cfg["weighted"]).tocoo()
    weights = np.asarray(mat.data, dtype=np.float64)
    if not len(weights) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("LINE requires finite, positive edge weights")
    edges = np.stack([mat.row, mat.col], axis=1).astype(np.int64)
    strength = np.bincount(mat.row, weights=weights, minlength=mat.shape[0])
    negative = strength**cfg["negative_power"]
    return edges, weights/weights.sum(), negative/negative.sum()


@torch.no_grad()
def line_one(graph, cfg, order):
    if order not in (1, 2) or cfg["optimizer"] != "SGD":
        raise ValueError("Expected LINE order 1 or 2 and SGD")
    rng = np.random.default_rng(cfg["seed"]+graph.year+order)
    edges, prob, negative = distributions(graph, cfg)
    dim = cfg["dim_per_order"]
    n = len(graph.codes)
    x = torch.from_numpy(((rng.random((n, dim), dtype=np.float32)-.5)/dim))
    context = x if order == 1 else torch.zeros_like(x)
    size = cfg["batch_size"]
    total = len(edges)*cfg["epochs"]
    count = cfg["negatives"]
    equiprobable = np.all(prob == prob[0])
    # Bound the draw buffer independently of graph size. In a batch, sum
    # per-example updates (learning rate per sampled directed edge).
    group = size*max(1, 65536//size)
    for start in range(0, total, group):
        m = min(group, total-start)
        ids = rng.integers(len(edges), size=m) if equiprobable else rng.choice(
            len(edges), size=m, p=prob)
        u, v = edges[ids].T
        noise = rng.choice(n, size=(m, count), p=negative)
        sources = torch.from_numpy(u.copy())
        targets = torch.from_numpy(np.column_stack((v, noise)))
        for j in range(0, m, size):
            lr = cfg["lr"]*max(1.e-4, 1.-(start+j)/total)
            i, b = sources[j:j+size], targets[j:j+size]
            center = x.index_select(0, i)
            other = context.index_select(0, b.flatten()).view(len(b), count+1, dim)
            grad = torch.bmm(other, center.unsqueeze(2)).sigmoid_().neg_()
            grad[:, 0] += 1.
            grad.mul_(lr)
            x.index_add_(0, i, torch.bmm(grad.transpose(1, 2), other).squeeze(1))
            context.index_add_(0, b.flatten(), (grad*center[:, None, :]).reshape(-1, dim))
    x[torch.from_numpy(negative == 0)] = 0
    return x.numpy().astype(float)


class LINE(SelectedEmbedding):
    name = "LINE"
    neural = True

    def vectorizers(self, params):
        return [lambda g: line_one(g, params, 1), lambda g: line_one(g, params, 2)]
