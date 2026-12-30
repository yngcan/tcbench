"""Trainable adapters on the historical node text branch."""
import torch
from torch import nn


class TextAdapter(nn.Module):
    """Pass through or transform the text before graph fusion."""

    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.get("node_dim", 384)
        self.mode = cfg.get("node_fusion", "concat")
        self.out_dim = self.dim if self.mode == "concat" else cfg.get("projection_dim", 32)
        if self.mode != "concat":
            self.projection = nn.Linear(self.dim, self.out_dim)
        if self.mode == "gated":
            self.gate = nn.Linear(self.dim, self.out_dim)

    def forward(self, x):
        if self.mode == "concat":
            return x
        projected = self.projection(x).tanh()
        if self.mode == "gated":
            return self.gate(x).sigmoid() * projected
        return projected


def adapted_width(width, cfg):
    if cfg.get("node_text") and cfg.get("node_fusion", "concat") != "concat":
        return width - cfg["node_dim"] + cfg["projection_dim"]
    return width


def attach_text(net, cfg, suffix=0):
    """Register the adapter before optimization and preserve the backbone RNG."""
    if cfg.get("node_text") and cfg.get("node_fusion", "concat") != "concat":
        with torch.random.fork_rng(devices=[]):
            net.text_adapter = TextAdapter(cfg)
        net.text_suffix = suffix
    return net


def adapt(net, x):
    branch = getattr(net, "text_adapter", None)
    if branch is None:
        return x
    stop = x.shape[1] - net.text_suffix
    start = stop - branch.dim
    return torch.cat([x[:, :start], branch(x[:, start:stop]), x[:, stop:]], dim=1)

