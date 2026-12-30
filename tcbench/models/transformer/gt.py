"""Neighborhood Graph Transformer. legacy_083 restores the old global-only control."""
from ..base import BaseGraphTransformer
from ...nn.gps import AttentionEncoder


def build(d, cfg):
    return AttentionEncoder(d, cfg, local=False)


class GT(BaseGraphTransformer):
    name = "GT"

    build_encoder = staticmethod(build)
