"""One-step Neural Common Neighbor with Completion for historical nonedges."""
import math
import numpy as np
import torch
from scipy.sparse import csr_matrix

from ..base import BaseSubgraph
from ...nn.encoder import node_features
from ...utils.matrices import adjacency
from ...nn.neural import batch, edge_index, optimize, update
from .ncn import NCNNetwork, overlap


def completion_plan(a, pairs, size):
    """Index common neighbors and one-sided neighbors without consulting any labels."""
    i, j = pairs.T
    left, right = a[i], a[j]
    intersection = left.multiply(right)
    rows, nodes, absent = [], [], []
    for side, opposite in ((left, j), (right, i)):
        unique = (side - intersection).tocoo()
        row, u = unique.row, unique.col
        keep = (u != i[row]) & (u != j[row])
        row, u = row[keep], u[keep]
        v = opposite[row]
        rows.append(row)
        nodes.append(u)
        absent.append(np.minimum(u, v).astype(np.int64) * a.shape[0] + np.maximum(u, v))
    keys, inverse = np.unique(np.concatenate(absent), return_inverse=True)
    missing = np.column_stack(divmod(keys, a.shape[0]))
    tasks = []
    for start in range(0, len(missing), size):
        p = missing[start:start+size]
        tasks.append((torch.tensor(p), overlap(a, p)))
    positions = torch.tensor(
        np.stack([np.concatenate(rows), np.concatenate(nodes)]), dtype=torch.long)
    return torch.tensor(pairs), overlap(a, pairs), positions, torch.tensor(inverse), tasks


@torch.no_grad()
def completed_matrix(net, z, plan, cfg):
    """One shared NCN pass scores each distinct missing edge, with stopped gradients."""
    _, common, positions, inverse, tasks = plan
    if not tasks or cfg["completion_scale"] == 0:
        return common
    prior = cfg["completion_prior"]
    training = net.training
    try:
        net.eval()
        logits = torch.cat([net(z, pairs, c) for pairs, c in tasks])
    finally:
        net.train(training)
    # Adjust the odds of a balanced classifier to the specified missing-link prior.
    weights = (logits + math.log(prior/(1-prior))).sigmoid() * cfg["completion_scale"]
    extra = torch.sparse_coo_tensor(positions, weights[inverse], common.shape)
    return (common + extra).coalesce()


class NCNC(BaseSubgraph):
    name = "NCNC"

    def _fit(self, train, validation, cfg):
        features = node_features(train, cfg)

        def inputs(graph):
            x = torch.tensor(features(graph), dtype=torch.float32)
            return (x, edge_index(graph)), csr_matrix(adjacency(graph), dtype=np.float32)

        def block(s):
            x, a = inputs(s.graph)
            return x, completion_plan(a, s.pairs, cfg["completion_batch"])

        blocks = [block(s) for s in train]
        labels = torch.tensor(np.concatenate([s.labels for s in train]), dtype=torch.float)
        if validation is not None:
            valid = block(validation)
        torch.manual_seed(cfg["seed"])
        params = dict(cfg, use_common_neighbors=True, aggregation="sum")
        net = NCNNetwork(blocks[0][0][0].shape[1], params)

        def decode(z, plan):
            return net(z, plan[0], completed_matrix(net, z, plan, cfg))

        def apply(b):
            return decode(net.encode(*b[0]), b[1])

        def step(opt):
            update(opt, torch.cat([apply(b) for b in blocks]), labels)

        epoch = optimize(net, cfg, step, validation, lambda: apply(valid).sigmoid().numpy())

        @torch.no_grad()
        def predict(graph, pairs):
            features, a = inputs(graph)
            z = net.encode(*features)

            def score(p):
                plan = completion_plan(a, p, cfg["completion_batch"])
                return decode(z, plan).sigmoid().numpy()

            return batch(score, pairs, cfg["predict_batch"])

        return predict, epoch
