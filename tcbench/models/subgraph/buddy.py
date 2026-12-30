"""BUDDY and ELPH readouts with an optional ID/SIGN path for DDI checks."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from ..base import BaseSubgraph
from ...data.converters import to_sparse, edge_index
from ...nn.encoder import node_features
from ...nn.text import adapt, adapted_width, attach_text
from ...nn.pair import PairTransform, readout
from .training import fit_epochs, part
from .sketch import Sketch, REVERSE


def transition(edges, n, weight=None):
    ix, val = gcn_norm(edges, weight, num_nodes=n)
    return torch.sparse_coo_tensor(ix, val, (n, n)).coalesce()


class IDSign(nn.Module):
    def __init__(self, n, w, dropout):
        super().__init__()
        self.embedding = nn.Embedding(n, w)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.lins = nn.ModuleList([nn.Linear(w, w) for _ in range(3)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(3)])
        self.lin_out = nn.Linear(3*w, w)
        self.dp = nn.Dropout(dropout)

    def forward(self, edges):
        x = self.embedding.weight
        mat = transition(edges, len(x))
        parts = []
        for k in range(3):
            if k:
                x = torch.sparse.mm(mat, x)
            parts.append(self.dp(self.bns[k](self.lins[k](x)).relu()))
        return self.lin_out(torch.cat(parts, dim=1))


def norm(bn, x):
    if bn.training and len(x) == 1:
        return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, False)
    return bn(x)


class SketchNetwork(nn.Module):
    def __init__(self, d, cfg, *, elph, num_ids=None):
        super().__init__()
        w = cfg['width']
        self.elph = elph
        self.hops = cfg['hops']
        self.structure = cfg.get('use_structure', True)
        self.normalized = not elph and cfg.get('add_normed_features', False)
        dim = self.hops * (self.hops+2) * (2 if self.normalized else 1)
        self.label_lin_layer = nn.Linear(dim, dim)
        self.bn_labels = nn.BatchNorm1d(dim)
        self.feature_dp = nn.Dropout(cfg['dropout'])
        self.label_dp = nn.Dropout(cfg['head_dropout'])
        if num_ids is not None:
            self.sign = IDSign(num_ids, w, cfg['dropout'])
            self.lin_emb = nn.Linear(w, w)
            self.lin_emb_out = nn.Linear(w, w)
            self.bn_embs = nn.BatchNorm1d(w)
        else:
            if elph:
                self.convs = nn.ModuleList([GCNConv(d if k == 0 else w, w)
                                            for k in range(self.hops)])
            else:
                self.lin_feat = nn.Linear(d, w)
            self.lin_out = nn.Linear(w, w)
            self.bn_feats = nn.BatchNorm1d(w)
        self.final = nn.Sequential(nn.Linear(w + dim, 1))

    def encode(self, x, edges, weight=None):
        if hasattr(self, 'sign'):
            return self.sign(edges)
        x = adapt(self, x)
        if self.elph:
            for conv in self.convs:
                x = self.feature_dp(conv(x, edges))
            return x
        return torch.sparse.mm(transition(edges, len(x), weight), x)

    def score(self, z, p, sf, degree, explicit=None, *, symmetric=True):
        u, v = p.T
        if symmetric:
            sf = torch.cat([sf, sf[:, REVERSE[self.hops]]])
        if self.normalized:
            scale = (degree[u] * degree[v]).sqrt()[:, None]
            if symmetric:
                scale = scale.repeat(2, 1)
            scaled = torch.nan_to_num(sf / scale, nan=0., posinf=0., neginf=0.)
            sf = torch.cat([sf, scaled], dim=1)
        h = self.label_dp(norm(self.bn_labels, self.label_lin_layer(sf)).relu())
        if symmetric:
            left, right = h.chunk(2)
            h = (left + right) / 2
        x = z[p]
        if hasattr(self, 'sign'):
            x = self.lin_emb(x)
            a = norm(self.bn_embs, self.lin_emb_out(x[:, 0]*x[:, 1]))
        else:
            if not self.elph:
                x = self.lin_feat(x)
            a = norm(self.bn_feats, self.lin_out(x[:, 0]*x[:, 1]))
        rep = torch.cat([h * float(self.structure), self.feature_dp(a.relu())], 1)
        return readout(self, self.final, rep, explicit)


class BUDDY(BaseSubgraph):
    name = 'BUDDY'

    def _fit(self, train, validation, cfg):
        features = node_features(train, cfg)
        extra = PairTransform(train, cfg)

        def prepare(g):
            a = to_sparse(g, weighted=False)
            return (torch.tensor(features(g), dtype=torch.float32), edge_index(g),
                    Sketch(a, cfg), torch.tensor(a.getnnz(axis=1), dtype=torch.float32))

        def block(w):
            x, edges, sketch, degree = prepare(w.graph)
            return (x, edges, degree, torch.tensor(w.pairs), sketch.features(w.pairs),
                    extra(w.graph, w.pairs))

        blocks = [block(w) for w in train]
        if validation is not None:
            hold = block(validation)
        torch.manual_seed(cfg['seed'])
        d = adapted_width(blocks[0][0].size(1), cfg)
        net = attach_text(SketchNetwork(d, cfg, elph=self.name == 'ELPH'), cfg)
        extra.attach(net, net.final)

        def logits(data, ix):
            x, edges, degree, p, sf, e = data
            return net.score(net.encode(x, edges), p[ix], sf[ix], degree, part(e, ix))

        epoch = fit_epochs(self, net, cfg, train, validation, lambda i, ix: logits(blocks[i], ix),
                           lambda: logits(hold, slice(None)).sigmoid().numpy())

        @torch.no_grad()
        def predict(graph, pairs):
            x, edges, sketch, degree = prepare(graph)
            z = net.encode(x, edges)
            return extra.batches(graph, pairs, cfg['predict_batch'],
                                 lambda p, e: net.score(z, torch.tensor(p), sketch.features(p), degree, e))

        predict.network = net
        return predict, epoch
