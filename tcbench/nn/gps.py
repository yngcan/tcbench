"""Global attention and local-plus-global graph Transformers on individual snapshots."""
import torch
from torch import nn
from torch_geometric.nn import GCNConv, GPSConv


def augment(x, edges, cfg):
    """Unweighted random-walk return probabilities for steps 2 through rw_steps."""
    p = torch.zeros(len(x), len(x))
    p[edges[0], edges[1]] = 1.
    p = p / p.sum(dim=1, keepdim=True).clamp(min=1.)
    power = p
    columns = []
    for _ in range(2, cfg["rw_steps"] + 1):
        power = power @ p
        columns.append(power.diagonal().clone())
    se = torch.stack(columns, dim=1)
    return torch.cat([x, torch.log1p(cfg["rw_scale"] * se)], dim=1)


class AttentionEncoder(nn.Module):
    def __init__(self, in_dim, cfg, *, local):
        super().__init__()
        d = cfg["width"]
        self.proj = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList()
        for _ in range(cfg["layers"]):
            conv = GCNConv(d, d) if local else None
            layer = GPSConv(d, conv, heads=cfg["heads"], dropout=cfg["dropout"],
                            norm=None, attn_type="multihead")
            # Normalize channels per node, never across time.
            layer.norm1 = nn.LayerNorm(d) if local else None
            layer.norm2, layer.norm3 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.blocks.append(layer)
        self.head = nn.Sequential(nn.Linear(d, cfg["head_width"]), nn.ReLU(),
                                  nn.Linear(cfg["head_width"], 1))

    def encode(self, x, edges):
        z = self.proj(x)
        for layer in self.blocks:
            z = layer(z, edges)
        return z

    def forward(self, x, edge_index, edge_label_index=None):
        """Return node representations or logits for PyG-style [2, N] targets."""
        z = self.encode(x, edge_index)
        if edge_label_index is None:
            return z
        return self.score(z, edge_label_index.t())

    def score(self, z, pairs):
        i, j = pairs.T
        return self.head(z[i] * z[j]).flatten()
