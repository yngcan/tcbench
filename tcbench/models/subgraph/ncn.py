"""NCN combines endpoint products with a sum of common-neighbor representations."""
from ..base import BaseSubgraph
from torch_geometric.nn import GCNConv
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn

from ...nn.encoder import node_features
from ...nn.neural import batch, edge_index, optimize, update


def overlap(A, pairs):
    i, j = pairs.T
    c = A[i].multiply(A[j]).tocoo()
    return torch.sparse_coo_tensor(torch.tensor(np.stack([c.row, c.col]), dtype=torch.long), torch.ones(len(c.data)), c.shape).coalesce()


class NCNNetwork(nn.Module):
    def __init__(self, d, cfg):
        h = cfg["width"]
        self.dropout = cfg["dropout"]
        super().__init__()
        self.cn = cfg["use_common_neighbors"]
        self.aggregate = cfg["aggregation"]
        if self.aggregate not in ("sum", "mean"):
            raise ValueError("aggregation must be sum or mean")
        self.gcn1 = GCNConv(d, h)
        self.gcn2 = GCNConv(h, h)
        self.f = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(cfg["head_dropout"]))
        self.g = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(cfg["head_dropout"]))
        self.out = nn.Sequential(nn.Linear(2*h, h), nn.ReLU(),
                                 nn.Dropout(cfg["head_dropout"]), nn.Linear(h, 1))

    def encode(self, x, edges):
        x = nn.functional.dropout(self.gcn1(x, edges).relu(),
                                  p=self.dropout, training=self.training)
        return self.gcn2(x, edges)

    def forward(self, z, ij, C):
        u, v = ij.T
        pair = self.f(z[u]*z[v])
        neighbors = torch.sparse.mm(C, z)
        if self.aggregate == "mean":
            neighbors = neighbors/torch.sparse.sum(C, dim=1).to_dense().clamp(min=1)[:, None]
        cn = self.g(neighbors)
        return self.out(torch.cat((pair, cn*float(self.cn)), dim=1)).flatten()


class NCN(BaseSubgraph):
    """NCN predictor for first co-occurrence."""
    name = "NCN"

    def _fit(self, train, validation, cfg):
        features = node_features(train, cfg)

        def prepare(graph):
            a = csr_matrix(nx.to_scipy_sparse_matrix(graph.g, nodelist=range(len(graph.g)),
                           weight=None, format='csr', dtype=np.float32))
            x = torch.tensor(features(graph), dtype=torch.float32)
            return x, edge_index(graph), a

        def block(w):
            x, edges, a = prepare(w.graph)
            return x, edges, torch.tensor(w.pairs), overlap(a, w.pairs)

        blocks = [block(w) for w in train]
        if validation is not None:
            valid = block(validation)
        labels = torch.tensor(np.concatenate([w.labels for w in train]), dtype=torch.float)
        torch.manual_seed(cfg["seed"])
        net = NCNNetwork(blocks[0][0].shape[1], cfg)

        def apply(b):
            x, edges, pairs, common = b
            return net(net.encode(x, edges), pairs, common)

        def step(opt):
            update(opt, torch.cat([apply(b) for b in blocks]), labels)

        epoch = optimize(net, cfg, step, validation, lambda: apply(valid).sigmoid().numpy())

        @torch.no_grad()
        def predict(graph, pairs):
            x, edges, a = prepare(graph)
            z = net.encode(x, edges)
            return batch(lambda b: net(z, torch.tensor(b), overlap(a, b)).sigmoid().numpy(),
                         pairs, cfg["predict_batch"])

        return predict, epoch
