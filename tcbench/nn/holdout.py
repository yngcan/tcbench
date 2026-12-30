"""Validation-only checkpoint selection for full-graph temporal models."""
from copy import deepcopy
import torch
from ..models.selection import ValidationChoice
from .neural import optimizer


def select(estimator, net, cfg, step, validation, score):
    choice = ValidationChoice(estimator, validation, cfg)
    opt = optimizer(net.parameters(), cfg)
    for epoch in range(1, cfg['epochs'] + 1):
        net.train()
        step(opt)
        net.eval()
        if validation is not None:
            with torch.no_grad():
                if choice.consider(epoch, score(), dict(epoch=epoch)):
                    state = deepcopy(net.state_dict())
            if choice.stop(epoch):
                break
    if validation is not None:
        net.load_state_dict(state)
    return choice.finish(epoch, dict(epoch=epoch))
