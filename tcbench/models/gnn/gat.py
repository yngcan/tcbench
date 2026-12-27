"""Multi-head graph attention with an edge prediction loss."""
from ..base import BaseGNN
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from ...nn.encoder import EdgeEncoder


class GATNetwork(EdgeEncoder):
    def __init__(self, d, cfg):
        heads, hidden, out = cfg["heads"], cfg["hidden_per_head"], cfg["output_dim"]
        drop = cfg["attention_dropout"]
        first = GATConv(d, hidden, heads=heads, dropout=drop)
        second = GATConv(heads*hidden, out, heads=1, concat=False, dropout=drop)
        super().__init__(first, second, out, cfg)

    def encode(self, x, edges):
        h = F.elu(self.first(x, edges))
        return self.second(F.dropout(h, p=self.dropout, training=self.training), edges)


class GAT(BaseGNN):
    """GAT predictor for first co-occurrence."""
    name = "GAT"

    build_encoder = staticmethod(GATNetwork)
    joint_loss = True
