"""Collab-style GCN for first co-occurrence."""
from ...nn.collab import CollabGNN, CollabNet


def build(d, cfg):
    return CollabNet(d, cfg, sage=False)


class GCN(CollabGNN):
    name = "GCN"
    build_encoder = staticmethod(build)
