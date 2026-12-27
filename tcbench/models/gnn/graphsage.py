"""Two-layer SAGEConv with a symmetric edge prediction head."""
from ..base import BaseGNN
from torch_geometric.nn import SAGEConv
from ...nn.encoder import EdgeEncoder


def build(d, cfg):
    h, out = cfg["hidden"]
    return EdgeEncoder(SAGEConv(d, h, aggr=cfg["aggregation"]), SAGEConv(h, out, aggr=cfg["aggregation"]), out, cfg)


class GraphSAGE(BaseGNN):
    """GraphSAGE predictor for first co-occurrence."""
    name = "GraphSAGE"

    build_encoder = staticmethod(build)
