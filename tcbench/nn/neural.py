"""Full-batch optimizers and validation-only checkpoint selection."""
from contextlib import contextmanager
from copy import deepcopy

from ..data.converters import edge_index
from ..utils import array_batches as batch
import torch
from sklearn.metrics import average_precision_score
from torch import nn


@contextmanager
def deterministic():
    threads = torch.get_num_threads()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.set_num_threads(threads)


def optimizer(weights, params):
    choices = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    if params["optimizer"] not in choices:
        raise ValueError("optimizer must be Adam or AdamW")
    return choices[params["optimizer"]](weights, lr=params["lr"],
                                        weight_decay=params["weight_decay"])


def optimize(net, options, step, validation, score):
    """Without validation, run exactly epochs steps and use the final weights."""
    opt = optimizer(net.parameters(), options)
    best, chosen, state = -1., 0, None
    if options["epochs"] <= 0:
        raise ValueError("epochs must be positive")
    for epoch in range(1, options["epochs"] + 1):
        net.train()
        step(opt)
        net.eval()
        if validation is None:
            continue
        with torch.no_grad():
            ap = average_precision_score(validation.labels, score())
        if ap > best:
            best, chosen = ap, epoch
            state = deepcopy(net.state_dict())
        if options["patience"] is not None and epoch - chosen >= options["patience"]:
            break
    if state is not None:
        net.load_state_dict(state)
    return chosen if validation is not None else epoch


def update(opt, logits, labels):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    opt.step()
