"""Global-only attention control with the same structural encodings as GraphGPS."""
from ..base import BaseGraphTransformer
from ...nn.gps import AttentionEncoder


def build(d, cfg):
    return AttentionEncoder(d, cfg, local=False)


class GT(BaseGraphTransformer):
    name = "GT"

    build_encoder = staticmethod(build)
