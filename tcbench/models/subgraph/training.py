"""Selection and batching shared only by the five subgraph estimators."""
from copy import deepcopy

import torch
from torch.nn import functional as F

from ..selection import ValidationChoice
from ...nn.neural import optimizer


def fit_epochs(est, net, cfg, blocks, valid, step, score, groups=None):
    choice = ValidationChoice(est, valid, cfg)
    opt = optimizer(net.parameters() if groups is None else groups, cfg)
    for epoch in range(1, cfg['epochs'] + 1):
        net.train()
        tasks = [(i, ix) for i, w in enumerate(blocks)
                 for ix in torch.randperm(len(w.labels)).split(cfg['batch_size'])]
        for j in torch.randperm(len(tasks)).tolist():
            i, ix = tasks[j]
            y = torch.tensor(blocks[i].labels[ix.numpy()], dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            logits = step(i, ix)
            if cfg.get("balance_loss") and y.min() != y.max():
                loss = F.softplus(-logits[y == 1]).mean() + F.softplus(logits[y == 0]).mean()
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite subgraph loss")
            loss.backward()
            opt.step()
        net.eval()
        if valid is not None:
            with torch.no_grad():
                if choice.consider(epoch, score(), {"epoch": epoch}):
                    state = deepcopy(net.state_dict())
            if choice.stop(epoch):
                break
    if valid is not None:
        net.load_state_dict(state)
    return choice.finish(epoch, {"epoch": epoch})


def part(x, ix):
    return None if x is None else x[ix]
