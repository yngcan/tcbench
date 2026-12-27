"""Two-hop ELPH with trainable GCN features and propagated MinHash/HLL sketches."""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv
from scipy.sparse import csr_matrix

from ..base import BaseSubgraph
from ...nn.encoder import node_features
from ...utils.matrices import adjacency
from ...nn.neural import batch, edge_index, optimize, update
from .buddy import estimate


def propagate(graph, cfg):
    """Union closed neighborhoods by transmitting minima and register maxima."""
    a = csr_matrix(adjacency(graph))
    n = a.shape[0]
    rng = np.random.default_rng(cfg["seed"] + graph.year)
    mh = np.stack([rng.permutation(n) for _ in range(cfg["minhash"])], axis=1).astype("i")
    size = cfg["hll_registers"]
    hll = np.zeros((n, size), dtype=np.int16)
    hll[np.arange(n), rng.integers(size, size=n)] = rng.geometric(.5,
                                                                  n).clip(1, cfg["hll_max_rank"])
    keys = [np.r_[i, a.indices[a.indptr[i]:a.indptr[i+1]]] for i in range(n)]
    result = []
    for _ in range(cfg["hops"]):
        mh = np.stack([mh[ix].min(0) for ix in keys])
        hll = np.stack([hll[ix].max(0) for ix in keys])
        result.append((mh, hll, estimate(hll)))
    return result, (a @ a).toarray() > 0


def shell_features(sketch, pairs):
    (one, two), connected = sketch
    a, b = pairs.T

    def shared(s, t):
        jac = (s[0][a] == t[0][b]).mean(1)
        return jac * estimate(np.maximum(s[1][a], t[1][b]))

    c11, c12 = shared(one, one), shared(one, two)
    c21, c22 = shared(two, one), shared(two, two)
    v0, v1 = one[2], two[2]
    # For a nonedge, remove the two targets from the closed-ball shell estimates.
    near = connected[a, b].astype(float)
    raw = np.column_stack([c11, c12-c11-near, c21-c11-near, c22-c12-c21+c11,
                           v0[a]-c12-(1-near), v0[b]-c21-(1-near),
                           v1[a]-v0[a]-c22+c12, v1[b]-v0[b]-c22+c21])
    return torch.tensor(np.log1p(raw.clip(min=0)), dtype=torch.float32)


class ElphNetwork(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        w, h = cfg["width"], cfg["struct_width"]
        self.g1, self.g2 = GCNConv(d, w), GCNConv(w, w)
        self.dropout = nn.Dropout(cfg["dropout"])

        def head(inp, out):
            return nn.Sequential(nn.Linear(inp, out), nn.BatchNorm1d(out),
                                 nn.ReLU(), nn.Dropout(cfg["head_dropout"]))

        self.structure = head(8, h)
        self.attributes = head(w, w)
        self.out = nn.Linear(w+h, 1)

    def encode(self, x, edges):
        return self.g2(self.dropout(self.g1(x, edges).relu()), edges)

    def score(self, z, pairs, s):
        a, b = pairs.T
        x = self.attributes(z[a] * z[b])
        both = torch.cat((s, s[:, [0, 2, 1, 3, 5, 4, 7, 6]]))
        left, right = self.structure(both).chunk(2)
        return self.out(torch.cat([x, (left+right)*.5], dim=1)).flatten()


class ELPH(BaseSubgraph):
    name = "ELPH"

    def _fit(self, train, validation, cfg):
        features = node_features(train, cfg)

        def inputs(g):
            return torch.tensor(features(g), dtype=torch.float32), edge_index(g)

        def block(s):
            return inputs(s.graph), torch.tensor(s.pairs), shell_features(propagate(s.graph, cfg), s.pairs)

        blocks = [block(s) for s in train]
        labels = torch.tensor(np.concatenate([s.labels for s in train]), dtype=torch.float)
        if validation is not None:
            valid = block(validation)
        torch.manual_seed(cfg["seed"])
        net = ElphNetwork(blocks[0][0][0].shape[1], cfg)

        def apply(b):
            return net.score(net.encode(*b[0]), b[1], b[2])

        def step(opt):
            update(opt, torch.cat([apply(b) for b in blocks]), labels)

        epoch = optimize(net, cfg, step, validation, lambda: apply(valid).sigmoid().numpy())

        @torch.no_grad()
        def predict(graph, pairs):
            z = net.encode(*inputs(graph))
            sketch = propagate(graph, cfg)

            def score(p):
                return net.score(z, torch.tensor(p), shell_features(sketch, p)).sigmoid().numpy()

            return batch(score, pairs, cfg["predict_batch"])

        return predict, epoch
