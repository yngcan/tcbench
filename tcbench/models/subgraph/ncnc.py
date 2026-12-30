"""Depth-one completion. Auxiliary predictions stop gradients, not dropout."""
import math
import numpy as np
import torch

from .ncn import NCN, overlap


def completion_plan(a, pairs, size, *, deduplicate=False):
    i, j = pairs.T
    left, right = a[i], a[j]
    intersection = left.multiply(right)
    positions, tasks = [], []
    for side, opposite in ((left, j), (right, i)):
        exclusive = (side - intersection).tocoo()
        rows, nodes = exclusive.row, exclusive.col
        pos = torch.as_tensor(np.stack([rows, nodes]), dtype=torch.long)
        positions.append(pos)
        missing = np.column_stack((opposite[rows], nodes)).astype(np.int64)
        inverse = None
        if deduplicate:
            missing, inverse = np.unique(np.sort(missing, axis=1), axis=0, return_inverse=True)
        tasks.append((missing, inverse))
    return overlap(a, pairs), a, positions, tasks, size


def calibration(scores, cfg):
    # Stable form of alpha * pt * p / (1 - p + pt * p), with p=sigmoid(s).
    s = cfg['prob_scale'] * (scores - cfg['prob_offset'])
    return cfg['completion_scale'] * (s + math.log(cfg['completion_prior'])).sigmoid()


@torch.no_grad()
def completed_matrix(net, y, plan, cfg):
    common, a, positions, tasks, size = plan
    if cfg["completion_scale"] == 0:
        return common
    for pos, (missing, inv) in zip(positions, tasks):
        if not len(missing):
            continue
        logits = []
        for start in range(0, len(missing), size):
            p = missing[start:start+size]
            args = (y, torch.tensor(p), overlap(a, p))
            # Auxiliary pairs are not supervised targets. Optional explicit
            # covariates enter at the mean of the fitted training columns.
            if hasattr(net, "pair_weight"):
                args += (y.new_zeros((len(p), net.pair_weight.size(1))),)
            logits.append(net(*args))
        values = calibration(torch.cat(logits), cfg)
        if inv is not None:
            values = values[inv]
        common = common + torch.sparse_coo_tensor(pos, values, common.shape)
    return common.coalesce()


def complete(net, z, a, pairs, explicit, cfg):
    plan = completion_plan(a, pairs, cfg['completion_batch'], deduplicate=not net.training)
    y = z + net.xlin(z)
    matrix = completed_matrix(net, y, plan, cfg)
    return net(z, torch.tensor(pairs), matrix, explicit, transformed=y)


class NCNC(NCN):
    name = "NCNC"
