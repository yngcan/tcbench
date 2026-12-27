"""Enclosing subgraphs with DRNL labeling, graph convolution and SortPooling."""
from ..base import BaseSubgraph
import ctypes as ct
import functools
import os
from pathlib import Path
import subprocess
import tempfile

import networkx as nx
import numpy as np
import torch
from torch import nn
from ...nn.neural import batch, optimize, update


@functools.lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)/'enclosing.so'
        subprocess.run([os.getenv('CXX', 'c++'), '-O3', '-std=c++17', '-shared', '-fPIC',
                       str(Path(__file__).with_name('enclosing.cpp')), '-o', str(output)], check=True)
        fn = ct.CDLL(str(output)).graphs
        fn.argtypes = [ct.c_int]*4+[ct.c_void_p]*7
        fn.restype = None
        return fn


def prep(s):
    g = s.g
    n = len(g)
    a = nx.to_scipy_sparse_matrix(g, nodelist=range(n), weight=None, format='csr')
    a.sort_indices()
    return n, a.indptr.astype('i'), a.indices.astype('i'), a.toarray().astype(bool)


def extract(spec, pairs, cfg):
    bins = cfg['drnl_bins']
    n, ptr, col, adj = spec
    p = np.ascontiguousarray(pairs, dtype='i')
    if adj[p[:, 0], p[:, 1]].any():
        raise ValueError("SEAL expects previously unconnected pairs.")
    b = len(p)
    out = np.zeros((b, n, bins), 'f')
    ids = np.full((b, n), -1, 'i')
    labels = np.full((b, n), -1, 'i')
    sizes = np.empty(b, 'i')
    native()(n, b, bins, cfg["hops"], *
             (x.ctypes.data for x in (ptr, col, p, out, ids, labels, sizes)))
    return torch.from_numpy(out), torch.from_numpy(sizes)


class EnclosingGCN(nn.Module):
    def __init__(self, cfg):
        width, k, head = cfg['width'], cfg['sort_k'], cfg['head_width']
        super().__init__()
        self.k = k
        self.conv = nn.Linear(cfg["drnl_bins"], width)
        self.score = nn.Linear(width, 1)
        self.head = nn.Sequential(nn.Linear(width*3+k*(width+1), head),
                                  nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(head, 1))

    def forward(self, x, size):
        h = self.conv(x).relu()
        mask = torch.arange(x.size(1))[None, :] >= size[:, None]
        h = h.masked_fill(mask.unsqueeze(2), 0.)
        s = self.score(h).squeeze(2).masked_fill(mask, -1e5)
        v, ix = s.topk(min(self.k, x.size(1)), dim=1)
        chosen = h.gather(1, ix.unsqueeze(2).expand(-1, -1, h.size(2)))
        a = torch.cat((chosen, v.masked_fill(v == -1e5, 0.).unsqueeze(2)), 2)
        if a.size(1) < self.k:
            a = nn.functional.pad(a, (0, 0, 0, self.k-a.size(1)))
        pooled = torch.cat((h[:, :2].sum(1), h.sum(1)/size.float().sqrt()
                           [:, None], h.amax(1), a.flatten(1)), 1)
        return self.head(pooled).flatten()


class SEAL(BaseSubgraph):
    """SEAL predictor for first co-occurrence."""
    name = "SEAL"

    def _fit(self, train, validation, cfg):
        if cfg["hops"] not in (1, 2) or cfg["drnl_bins"] < 2 or cfg["sort_k"] < 1:
            raise ValueError(
                "SEAL expects one or two hops, at least two bins and positive sort_k.")
        size = cfg["batch_size"]

        def prepare(window):
            return (*extract(prep(window.graph), window.pairs, cfg),
                    torch.tensor(window.labels, dtype=torch.float))

        sets = [prepare(w) for w in train]
        if validation is not None:
            xv, mv, _ = prepare(validation)
        torch.manual_seed(cfg["seed"])
        net = EnclosingGCN(cfg)

        def step(opt):
            blocks = [(t, ids) for t, (_, _, y) in enumerate(sets)
                      for ids in torch.randperm(len(y)).split(size)]
            for i in torch.randperm(len(blocks)):
                t, ids = blocks[i]
                x, m, y = sets[t]
                update(opt, net(x.index_select(0, ids), m[ids]), y[ids])

        def valid():
            return np.concatenate([net(xv[i:i+size], mv[i:i+size]).sigmoid().numpy()
                                   for i in range(0, len(mv), size)])

        epoch = optimize(net, cfg, step, validation, valid)

        @torch.no_grad()
        def predict(graph, pairs):
            spec = prep(graph)
            return batch(lambda p: net(*extract(spec, p, cfg)).sigmoid().numpy(), pairs, size)

        return predict, epoch
