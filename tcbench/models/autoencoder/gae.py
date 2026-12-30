"""Temporal GAE with two graph convolutions and inner-product decoding."""
from torch import nn
from torch_geometric.nn import GCNConv, GAE as PyGGAE
from ..base import BaseAutoEncoder


class Encoder(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        self.hidden = GCNConv(d, cfg["width"], bias=False)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.mu = GCNConv(cfg["width"], cfg["dim"], bias=False)

    def forward(self, x, edge_index):
        h = self.dropout(self.hidden(x, edge_index).relu())
        return self.mu(h, edge_index)


def build(d, cfg):
    return PyGGAE(Encoder(d, cfg))


class GAE(BaseAutoEncoder):
    name = "GAE"

    build_encoder = staticmethod(build)
