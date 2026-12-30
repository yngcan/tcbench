"""Enclosing graph extraction, double-radius labels and SEAL-DGCNN."""
import math
import random
import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch_geometric.nn import GCNConv
from torch_geometric.nn.aggr import SortAggregation

from ..base import BaseSubgraph
from ...data.converters import to_sparse
from ...features.reduction import TextReducer
from ...nn.text import adapt, attach_text, adapted_width
from ...nn.pair import PairTransform, readout
from .training import fit_epochs, part


def drnl(a):
    # The two target nodes occupy local positions 0 and 1. For each
    # distance calculation, delete the opposite target (including all arcs).
    n = a.shape[0]
    label = np.zeros(n, dtype=np.int64)
    label[:2] = 1
    if n > 2:
        def distances(i):
            keep = np.r_[i, 2:n]
            return shortest_path(a[keep][:, keep], directed=False, unweighted=True,
                                 indices=0)[1:]
        left, right = distances(0), distances(1)
        finite = np.isfinite(left + right)
        total = (left + right)[finite].astype(np.int64)
        half, odd = divmod(total, 2)
        label[2:][finite] = (1 + np.minimum(left, right)[finite] +
                             half * (half - 1 + odd))
    return label


def enclose(a, pair, hops=1, ratio=1., rng=None):
    ids = list(map(int, pair))
    if ids[0] == ids[1]:
        raise ValueError("DRNL needs distinct endpoints")
    visited = set(ids)
    front = set(ids)
    for _ in range(hops):
        neighbors = set(a[list(front)].indices) - visited
        visited.update(neighbors)
        front = (rng.sample(list(neighbors), int(len(neighbors)*ratio))
                 if ratio < 1 else list(neighbors))
        if not front:
            break
        ids.extend(front)
    sub = a[ids][:, ids].tocoo()
    # Remove both directions before computing labels or passing messages.
    keep = (sub.row >= 2) | (sub.col >= 2)
    mat = csr_matrix((sub.data[keep], (sub.row[keep], sub.col[keep])), shape=sub.shape)
    mat.eliminate_zeros()
    coo = mat.tocoo()
    return (np.asarray(ids, dtype=np.int64), drnl(mat),
            np.stack((coo.row, coo.col)), coo.data.astype(np.float32))


def extract(a, pairs, cfg):
    result = []
    for i, j in pairs:
        # A per-pair stream keeps sampling independent of inference chunking.
        seed = cfg['seed'] + int(i) * a.shape[0] + int(j)
        result.append(enclose(a, (i, j), cfg['hops'], cfg['ratio_per_hop'],
                              random.Random(seed) if cfg['ratio_per_hop'] < 1 else None))
    return result


class Bank:
    """Cache small training graphs and re-extract overflow records on demand."""
    def __init__(self, graph, pairs, cfg, budget):
        self.a = to_sparse(graph, weighted=cfg['use_edge_weight'])
        self.pairs, self.cfg = pairs, cfg
        self.cached, self.sizes = {}, []
        for i in range(len(pairs)):
            item = self[i]
            self.sizes.append(len(item[0]))
            cost = sum(x.nbytes for x in item)
            if cost <= budget[0]:
                self.cached[i] = item
                budget[0] -= cost

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i not in self.cached:
            return extract(self.a, self.pairs[i:i+1], self.cfg)[0]
        return self.cached[i]


def pack(graphs):
    ids, z, indices, weights = zip(*graphs)
    sizes = np.array(list(map(len, ids)))
    starts = sizes.cumsum() - sizes
    edges = np.concatenate([e + start for e, start in zip(indices, starts)], axis=1)
    return (torch.from_numpy(np.concatenate(z)), torch.as_tensor(edges, dtype=torch.long),
            torch.from_numpy(np.repeat(np.arange(len(ids)), sizes)),
            torch.from_numpy(np.concatenate(ids)), torch.from_numpy(np.concatenate(weights)))


def pool_size(sizes, k):
    if k <= 1:
        return max(10, sorted(sizes)[math.ceil(k * len(sizes))-1])
    return int(k)


def node_tensor(graph, reducer):
    x = reducer(graph)
    return None if x is None else torch.tensor(x, dtype=torch.float32)


class EnclosingGCN(nn.Module):
    def __init__(self, cfg, k, node_width=0):
        super().__init__()
        w = cfg['width']
        self.k = k
        self.use_weight = cfg["use_edge_weight"]
        self.z_embedding = nn.Embedding(cfg["drnl_bins"], w)
        self.convs = nn.ModuleList([GCNConv(w + node_width, w), GCNConv(w, w),
                                    GCNConv(w, w), GCNConv(w, 1)])
        self.pool = SortAggregation(k=k)
        self.conv1 = nn.Conv1d(1, 16, 3*w+1, stride=3*w+1)
        self.conv2 = nn.Conv1d(16, 32, 5)
        h = cfg['head_width']
        self.head = nn.Sequential(nn.Linear(32*(k//2-4), h), nn.ReLU(),
                                  nn.Dropout(cfg['dropout']), nn.Linear(h, 1))

    @property
    def node_weight(self):
        return self.convs[0].lin.weight[:, self.z_embedding.embedding_dim:]

    def forward(self, batch, nodes=None, explicit=None):
        z, edges, group, ids, weight = batch
        if z.max() >= self.z_embedding.num_embeddings:
            raise ValueError("DRNL label out of range. Increase drnl_bins.")
        x = self.z_embedding(z)
        if nodes is not None:
            x = torch.cat([x, adapt(self, nodes)[ids]], 1)
        outputs = []
        for conv in self.convs:
            x = conv(x, edges, weight if self.use_weight else None).tanh()
            outputs.append(x)
        sorted_nodes = self.pool(torch.cat(outputs, 1), group)
        y = self.conv1(sorted_nodes.unsqueeze(1)).relu()
        y = self.conv2(nn.functional.max_pool1d(y, 2)).relu()
        return readout(self, self.head, y.flatten(1), explicit)


class SEAL(BaseSubgraph):
    name = "SEAL"

    def _fit(self, train, validation, cfg):
        extra = PairTransform(train, cfg)
        reducer = TextReducer(train, cfg)
        size = cfg["batch_size"]

        cache_budget = [256 * 1024**2]

        def prepare(w):
            g = w.graph
            return (Bank(g, w.pairs, cfg, cache_budget),
                    node_tensor(g, reducer), extra(g, w.pairs))

        sets = [prepare(w) for w in train]
        sizes = [n for bank, _, _ in sets for n in bank.sizes]
        self.sort_k_ = pool_size(sizes, cfg['sort_k'])
        if validation is not None:
            hold = prepare(validation)
        nodes = sets[0][1]
        d = 0 if nodes is None else adapted_width(nodes.size(1), cfg)
        torch.manual_seed(cfg["seed"])
        net = attach_text(EnclosingGCN(cfg, self.sort_k_, d), cfg)
        extra.attach(net, net.head)

        def logits(data, ix):
            graphs, x, e = data
            records = graphs[ix] if isinstance(ix, slice) else [graphs[i] for i in ix.tolist()]
            return net(pack(records), x, part(e, ix))

        def valid():
            return torch.cat([logits(hold, slice(i, i+size)) for i in
                              range(0, len(hold[0]), size)]).sigmoid().numpy()

        epoch = fit_epochs(self, net, cfg, train, validation,
                           lambda i, ix: logits(sets[i], ix), valid)

        @torch.no_grad()
        def predict(graph, pairs):
            a = to_sparse(graph, weighted=cfg['use_edge_weight'])
            x = node_tensor(graph, reducer)
            return extra.batches(graph, pairs, size,
                                 lambda p, e: net(pack(extract(a, p, cfg)), x, e))

        predict.reducer = reducer
        predict.network = net
        predict.pair_transform = extra
        return predict, epoch
