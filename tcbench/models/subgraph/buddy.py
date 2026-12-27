"""BUDDY: MinHash / HLL structural counts and propagated node attributes."""
from ..base import BaseSubgraph
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn

from ...nn.encoder import node_features
from ...nn.neural import batch, optimize, update


def estimate(reg):
    m = reg.shape[-1]
    raw = (.7213/(1+1.079/m))*m*m/np.exp2(-reg.astype(np.float32)).sum(-1)
    zero = (reg == 0).sum(-1)
    return np.where((zero > 0) & (raw < 2.5*m), m*np.log(m/zero.clip(min=1)), raw)


def sketch(ball, rng, cfg):
    P = cfg["minhash"]
    REG = cfg["hll_registers"]
    n = len(ball[0])
    if any(not row.any() for row in ball[0]):
        raise ValueError("BUDDY requires a graph without isolates.")
    hsh = np.stack([rng.permutation(n) for _ in range(P)], axis=1).astype(np.int32)
    buckets = rng.integers(REG, size=n)
    rho = rng.geometric(.5, n).clip(1, cfg["hll_max_rank"])
    hll = np.zeros((n, REG), np.int8)
    hll[np.arange(n), buckets] = rho
    # 2-hop balls come from Boolean sparse propagation. Extrema commute with the union.
    return [(np.array([hsh[b].min(0) for b in B]), np.array([hll[b].max(0) for b in B])) for B in ball]


def intersect(x, y, u, v):
    jac = (x[0][u] == y[0][v]).mean(-1)
    union = estimate(np.maximum(x[1][u], y[1][v]))
    return jac*union


def counts(ij, ball, sk):
    a, b = ij.T
    linked = ball[1][a, b].astype(float)
    x, y = sk
    c11, c12, c21, c22 = [intersect(i, j, a, b) for i, j in [(x, x), (x, y), (y, x), (y, y)]]
    S = [estimate(i[1]) for i in sk]
    # Shell intersections via 2-D differences, and residual counts outside the other 2-ball
    raw = np.column_stack([c11, c12-c11, c21-c11, c22-c12-c21+c11,
                           S[0][a]-c12, S[0][b]-c21, S[1][a]-S[0][a]-c22+c12-linked, S[1][b]-S[0][b]-c22+c21-linked])
    return raw.clip(min=0)


def prep(s, x, cfg):
    A = csr_matrix(nx.to_scipy_sparse_matrix(s.g, nodelist=range(
        len(s.g)), format='csr', weight=None, dtype=float))
    H = A.toarray() > 0
    T = (A+A@A).toarray() > 0
    np.fill_diagonal(T, False)
    balls = [H, T if cfg["hops"] == 2 else H]
    values = [x]
    for d in range(cfg["hops"]):
        values.append((A@values[-1])/np.asarray(A.sum(1)).clip(min=1))

    return torch.tensor(np.column_stack(values), dtype=torch.float), balls, sketch(balls, np.random.default_rng(cfg["seed"]+s.year), cfg)


class Buddy(nn.Module):
    def __init__(self, d, cfg):
        w = cfg["width"]
        super().__init__()
        self.structure = cfg["use_structure"]
        self.project = nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Dropout(cfg["dropout"]))
        self.sf = nn.Sequential(nn.Linear(8, w), nn.ReLU(), nn.Dropout(cfg["dropout"]))
        self.final = nn.Sequential(nn.Linear(w*2, w), nn.ReLU(),
                                   nn.Dropout(cfg["dropout"]), nn.Linear(w, 1))

    def forward(self, x, p, s):
        z = self.project(x)
        a, b = p.T
        h = z[a]*z[b]
        def score(v): return self.final(torch.cat([h, self.sf(v)*float(self.structure)], dim=1))
        return ((score(s)+score(s[:, [0, 2, 1, 3, 5, 4, 7, 6]]))*.5).flatten()


class BUDDY(BaseSubgraph):
    """BUDDY predictor for first co-occurrence."""
    name = "BUDDY"

    def _fit(self, train, validation, cfg):
        if cfg["hops"] not in (1, 2):
            raise ValueError("BUDDY supports one or two hops.")
        features = node_features(train, cfg)
        blocks = [prep(w.graph, features(w.graph), cfg) for w in train]
        raw = [np.log1p(counts(w.pairs, b[1], b[2])) for w, b in zip(train, blocks)]
        scale = np.sqrt(np.mean(np.vstack(raw)**2, axis=0)).clip(min=cfg["scale_floor"])
        for i, j in [(1, 2), (4, 5), (6, 7)]:
            scale[[i, j]] = scale[[i, j]].mean()
        xs = [(b[0], torch.tensor(w.pairs), torch.tensor(r/scale, dtype=torch.float))
              for b, w, r in zip(blocks, train, raw)]
        y = torch.tensor(np.concatenate([w.labels for w in train]), dtype=torch.float)
        torch.manual_seed(cfg["seed"])
        net = Buddy(xs[0][0].shape[1], cfg)

        def block(b, pairs):
            x, balls, sk = b
            sf = np.log1p(counts(pairs, balls, sk))/scale
            return x, torch.tensor(pairs), torch.tensor(sf, dtype=torch.float)

        if validation is not None:
            valid = block(prep(validation.graph, features(
                validation.graph), cfg), validation.pairs)

        def step(opt):
            update(opt, torch.cat([net(*x) for x in xs]), y)

        epoch = optimize(net, cfg, step, validation, lambda: net(*valid).sigmoid().numpy())

        @torch.no_grad()
        def predict(graph, pairs):
            b = prep(graph, features(graph), cfg)
            return batch(lambda p: net(*block(b, p)).sigmoid().numpy(), pairs, cfg["predict_batch"])

        return predict, epoch
