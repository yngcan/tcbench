"""One-layer NCN encoder and additive common-neighbor predictor."""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv

from ..base import BaseSubgraph
from ...data.converters import edge_index, to_sparse
from ...nn.encoder import node_features
from ...nn.text import adapt, adapted_width, attach_text
from ...nn.pair import PairTransform, readout
from .training import fit_epochs, part


def overlap(a, pairs):
    i, j = pairs.T
    c = a[i].multiply(a[j]).tocoo()
    ij = torch.as_tensor(np.stack([c.row, c.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(ij, torch.ones(c.nnz), c.shape).coalesce()


class Encoder(nn.Module):
    def __init__(self, d, cfg, num_ids=None):
        super().__init__()
        w = cfg['width']
        self.edge_dp = cfg['edge_dropout']
        if num_ids is not None:
            self.table = nn.Embedding(num_ids + 1, w)
            nn.init.orthogonal_(self.table.weight)
            self.drop = nn.Dropout(cfg['dropout'])
        else:
            self.drop = nn.Dropout(cfg['input_dropout'])
            self.conv = GCNConv(d, w)
            self.post = nn.Sequential(nn.LayerNorm(w), nn.Dropout(cfg['dropout']), nn.ReLU())

    def forward(self, x, edges):
        if hasattr(self, 'table'):
            x = self.drop(self.table(x))
            return x + torch.zeros_like(x).index_add_(0, edges[1], x[edges[0]])
        x = self.drop(x)
        weight = None
        if self.training and self.edge_dp:
            # SparseTensor draws the masks in (target, source) CSR order.
            # With directional edge dropout, transposing after masking changes
            # incoming messages even though the original graph is undirected.
            order = (edges[1] * len(x) + edges[0]).argsort()
            keep = torch.rand(edges.size(1)) > self.edge_dp
            edges = edges[:, order[keep]]
            weight = x.new_full((edges.size(1),), 1/(1-self.edge_dp))
        h = self.post(self.conv(x, edges, weight))
        return x + h if h.shape == x.shape else h


class NCNNetwork(nn.Module):
    """For DDI pass num_ids. For continuous attributes use the Collab predictor."""
    def __init__(self, d, cfg, num_ids=None):
        super().__init__()
        self.encoder = Encoder(d, cfg, num_ids)
        w, p = cfg['width'], cfg['head_dropout']
        self.cn = cfg.get('use_common_neighbors', True)
        self.aggregate = cfg.get('aggregation', 'sum')
        if self.aggregate not in ('sum', 'mean'):
            raise ValueError('aggregation must be sum or mean')
        self.beta = nn.Parameter(torch.ones(1))

        def block():
            return [nn.Linear(w, w), nn.LayerNorm(w), nn.Dropout(p), nn.ReLU()]

        def transform():
            return [nn.Linear(w, w), nn.Dropout(p), nn.ReLU()] + block()

        self.xlin = nn.Sequential(*transform())
        self.xcnlin = nn.Sequential(*transform())
        self.xijlin = nn.Sequential(*block())
        head = block()
        if num_ids is not None:
            self.xcnlin.append(nn.Linear(w, w))
            self.xijlin.append(nn.Linear(w, w))
            head.extend(block())
        else:
            head.extend(nn.Identity() for _ in range(4))
        self.lin = nn.Sequential(*head, nn.Linear(w, 1))

    def encode(self, x, edges):
        return self.encoder(adapt(self, x), edges)

    def forward(self, z, pairs, common, explicit=None, transformed=None):
        u, v = pairs.T
        y = z + self.xlin(z) if transformed is None else transformed
        pooled = torch.sparse.mm(common, y)
        if self.aggregate == 'mean':
            pooled = pooled / torch.sparse.sum(common, dim=1).to_dense().clamp(min=1)[:, None]
        h = self.xijlin(z[u]*z[v])
        if self.cn:
            h = h + self.beta * self.xcnlin(pooled)
        return readout(self, self.lin, h, explicit)


class NCN(BaseSubgraph):
    name = "NCN"

    def _fit(self, train, validation, cfg):
        extra = PairTransform(train, cfg)
        features = node_features(train, cfg)

        def prepare(graph):
            return (torch.tensor(features(graph), dtype=torch.float32), edge_index(graph),
                    to_sparse(graph, weighted=False).astype(np.float32))

        blocks = [(prepare(w.graph), extra(w.graph, w.pairs)) for w in train]
        torch.manual_seed(cfg["seed"])
        net = attach_text(NCNNetwork(adapted_width(blocks[0][0][0].shape[1], cfg), cfg), cfg)
        extra.attach(net, net.lin)

        def decode(z, a, p, e):
            if self.name == 'NCNC':
                from .ncnc import complete
                return complete(net, z, a, p, e, cfg)
            return net(z, torch.tensor(p), overlap(a, p), e)

        def step(i, ix):
            (x, edges, a), e = blocks[i]
            return decode(net.encode(x, edges), a, train[i].pairs[ix.numpy()], part(e, ix))

        def evaluate(graph, pairs, block):
            x, edges, a = block
            z = net.encode(x, edges)
            return extra.batches(graph, pairs, cfg['predict_batch'], lambda p, e: decode(z, a, p, e))

        if validation is not None:
            valid = prepare(validation.graph)
        groups = [dict(params=net.encoder.parameters()), dict(lr=cfg['decoder_lr'], params=[
            v for key, v in net.named_parameters() if not key.startswith('encoder.')])]
        epoch = fit_epochs(self, net, cfg, train, validation, step,
                           lambda: evaluate(validation.graph, validation.pairs, valid), groups)

        @torch.no_grad()
        def predict(graph, pairs):
            return evaluate(graph, pairs, prepare(graph))

        predict.network = net
        return predict, epoch
