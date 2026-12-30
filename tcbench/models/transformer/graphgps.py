"""GraphGPS with local GCN, global attention and random-walk structural encodings."""
from ..base import BaseGraphTransformer
from ...nn.gps import AttentionEncoder


def build(d, cfg):
    return AttentionEncoder(d, cfg, local=cfg["local"])


class GraphGPS(BaseGraphTransformer):
    name = "GraphGPS"

    build_encoder = staticmethod(build)
