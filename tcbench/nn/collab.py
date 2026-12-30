"""OGB collab GNN protocol adapted to chronological, undirected Form snapshots.

Architecture and optimization follow snap-stanford/ogb examples/linkproppred/
collab/gnn.py (36e64a56). See LICENSE-OGB. Each snapshot has local node IDs.
"""
from copy import deepcopy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv

from ..models.base import BaseGNN
from ..metrics import average_precision
from .encoder import node_features
from .neural import edge_index, optimizer
from .pair import PairTransform, readout
from .text import adapt, adapted_width, attach_text


class CollabNet(nn.Module):
    """Message passing and a symmetric edge MLP. forward returns logits."""
    def __init__(self, width, cfg, sage):
        super().__init__()
        self.sage = sage
        self.dropout = cfg['dropout']
        self.convs = nn.ModuleList()
        for out in cfg['hidden']:
            conv = (SAGEConv(width, out, aggr=cfg['aggregation']) if sage else
                    GCNConv(width, out, cached=False))
            self.convs.append(conv)
            width = out
        layers = []
        for _ in range(len(self.convs) - 1):
            layers.extend([nn.Linear(width, cfg['head_width']), nn.ReLU(),
                           nn.Dropout(self.dropout)])
            width = cfg['head_width']
        self.head = nn.Sequential(*layers, nn.Linear(width, 1))
        # The reference constructs both components before resetting for run 1.
        for layer in [*self.convs, *self.head]:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()

    def encode(self, x, edges, weight=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edges) if self.sage else conv(x, edges, weight)
            if i + 1 < len(self.convs):
                x = F.dropout(x.relu(), self.dropout, self.training)
        return x

    def score(self, z, pairs, explicit=None):
        u, v = pairs.T
        return readout(self, self.head, z[u] * z[v], explicit)

    def forward(self, x, edge_index, edge_label_index=None, edge_weight=None):
        z = self.encode(x, edge_index, edge_weight)
        return z if edge_label_index is None else self.score(z, edge_label_index.T)


class FormNegatives:
    """Sample uniformly with replacement from the upper triangle minus exclusions.

    A compressed index skips observed edges and current positive targets without
    a quadratic table. Neither later windows nor held-out labels are consulted.
    """
    def __init__(self, graph, positive):
        n = len(graph.codes)
        i = np.arange(n, dtype=np.int64)
        self.start = i * (2*n-i-1) // 2
        blocked = np.concatenate([np.asarray(list(graph.g.edges()), dtype=np.int64).reshape(-1, 2),
                                  np.asarray(positive, dtype=np.int64).reshape(-1, 2)])
        a, b = np.sort(blocked, axis=1).T
        ids = np.unique(self.start[a] + b - a - 1)
        self.skip = ids - np.arange(len(ids))
        self.size = n * (n-1) // 2 - len(ids)
        if self.size <= 0:
            raise ValueError("No eligible Form negatives in this training window.")

    def decode(self, ranks):
        full = ranks + np.searchsorted(self.skip, ranks, side='right')
        u = np.searchsorted(self.start, full, side='right') - 1
        return np.column_stack((u, full - self.start[u] + u + 1))

    def draw(self, count, rng):
        ranks = torch.randint(self.size, (count,), generator=rng).numpy()
        return torch.from_numpy(self.decode(ranks))


def validation_hits50(labels, prob):
    """OGB Hits@50, strict greater-than against the 50th highest negative."""
    neg = prob[labels == 0]
    if len(neg) < 50:
        return None
    return float(np.mean(prob[labels == 1] > np.partition(neg, -50)[-50]))


class CollabGNN(BaseGNN):
    def _fit(self, train, validation, cfg):
        features = node_features(train, cfg)
        extra = PairTransform(train, cfg)
        mode = cfg['negative_sampling']
        if mode == 'ogb' and extra.scaler is not None:
            raise ValueError("Raw OGB draws include self pairs. Use form or supplied for pair features.")

        if (validation is not None and validation.graph.year == train[-1].graph.year
                and mode != 'supplied'):
            raise ValueError("Same-year validation requires negative_sampling='supplied' "
                             "to protect held-out pairs.")
        use_weight = self.name == 'GCN'

        def prepare(graph):
            x = torch.tensor(features(graph), dtype=torch.float32)
            edges = edge_index(graph)
            weight = None
            if use_weight:
                weight = torch.tensor([graph.g[u][v].get('weight', 1.)
                                       for u, v in edges.T.tolist()], dtype=torch.float32)
            return x, edges, weight

        blocks = []
        for block in train:
            pos = torch.as_tensor(block.pairs[block.labels == 1])
            if not len(pos):
                raise ValueError("Each Collab training window needs positive targets.")
            sampler = FormNegatives(block.graph, pos.numpy()) if mode == 'form' else None
            supplied = torch.as_tensor(block.pairs[block.labels == 0])
            if mode == 'supplied' and not len(supplied):
                raise ValueError("Expected supplied negatives in each window.")
            blocks.append((block.graph, prepare(block.graph), pos, sampler, supplied))
        if validation is not None:
            valid = prepare(validation.graph)
            vp = torch.as_tensor(validation.pairs)
            ve = extra(validation.graph, validation.pairs)

        torch.manual_seed(cfg['seed'])
        rng = torch.Generator().manual_seed(cfg['sampling_seed'])
        net = self.build_encoder(adapted_width(blocks[0][1][0].size(1), cfg), cfg)
        attach_text(net, cfg)
        extra.attach(net, net.head)
        enc = list(net.convs.parameters())
        if hasattr(net, 'text_adapter'):
            enc.extend(net.text_adapter.parameters())
        head = list(net.head.parameters())
        if hasattr(net, 'pair_weight'):
            head.append(net.pair_weight)
        opt = optimizer(enc + head, cfg)

        def encode(data):
            x, edges, weight = data
            return net.encode(adapt(net, x), edges, weight)

        select = cfg['selection']
        if validation is None:
            select = 'last'
        elif select == 'hits50' and np.count_nonzero(validation.labels == 0) < 50:
            select = 'ap'
        self.selection_ = select
        self.history_ = []
        best, chosen, state = -math.inf, 0, None
        steps = 0
        for epoch in range(1, cfg['epochs']+1):
            net.train()
            total = count = 0
            for graph, data, pos, sampler, supplied in blocks:
                loader = DataLoader(range(len(pos)), cfg['batch_size'], shuffle=True, generator=rng)
                for ix in loader:
                    opt.zero_grad()
                    z = encode(data)
                    p = pos[ix]
                    p_out = net.score(z, p, extra(graph, p.numpy())).sigmoid()
                    if mode == 'form':
                        neg = sampler.draw(len(ix), rng)
                    elif mode == 'ogb':
                        neg = torch.randint(len(graph.codes), (2, len(ix)), generator=rng).T
                    else:
                        neg = supplied[torch.randint(len(supplied), (len(ix),), generator=rng)]
                    n_out = net.score(z, neg, extra(graph, neg.numpy())).sigmoid()
                    loss = -(p_out + 1e-15).log().mean() - (1 - n_out + 1e-15).log().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite collab training loss")
                    loss.backward()
                    for group in (enc, head):
                        nn.utils.clip_grad_norm_(group, cfg['clip_norm'], error_if_nonfinite=True)
                    opt.step()
                    steps += 1
                    count += len(ix)
                    total += loss.item() * len(ix)
            net.eval()
            row = dict(epoch=epoch, steps=steps, loss=total/count, positives=count, negatives=count)
            if validation is not None:
                with torch.no_grad():
                    prob = net.score(encode(valid), vp, ve).sigmoid().numpy()
                row.update(ap=average_precision(validation.labels, prob),
                           hits50=validation_hits50(validation.labels, prob))
                if row[select] > best:
                    best, chosen = row[select], epoch
                    state = deepcopy(net.state_dict())
            else:
                chosen = epoch
            self.history_.append(row)
            if cfg['patience'] is not None and epoch - chosen >= cfg['patience']:
                break
        if state is not None:
            net.load_state_dict(state)
        self.steps_ = steps

        @torch.no_grad()
        def predict(graph, pairs):
            z = encode(prepare(graph))
            return extra.batches(graph, pairs, cfg['predict_batch'],
                                 lambda p, a: net.score(z, torch.as_tensor(p), a))
        predict.network = net
        return predict, chosen
