"""Two-layer GCNConv with a symmetric edge prediction head."""
from ..base import BaseGNN
from torch_geometric.nn import GCNConv
from ...nn.encoder import EdgeEncoder


def build(d, cfg):
    h, out = cfg["hidden"]
    return EdgeEncoder(GCNConv(d, h), GCNConv(h, out), out, cfg)


class GCN(BaseGNN):
    """GCN predictor for first co-occurrence."""
    name = "GCN"

    build_encoder = staticmethod(build)
