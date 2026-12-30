"""Collab-style GraphSAGE for first co-occurrence."""
from ...nn.collab import CollabGNN, CollabNet


def build(d, cfg):
    return CollabNet(d, cfg, sage=True)


class GraphSAGE(CollabGNN):
    name = "GraphSAGE"
    build_encoder = staticmethod(build)
