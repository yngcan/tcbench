"""LINE first- and second-order proximity, separately trained and aligned."""
from ..base import BaseEmbedding
import torch
from torch.nn import functional as F
from ...nn.neural import optimizer
from ...nn.neural import edge_index


def line_one(graph, cfg, order):
    torch.manual_seed(cfg["seed"] + graph.year)
    d = cfg["dim_per_order"]
    pairs = edge_index(graph).T.contiguous()
    x = torch.nn.Embedding(len(graph.g), d)
    y = x if order == 1 else torch.nn.Embedding(len(graph.g), d)
    torch.nn.init.normal_(x.weight, 0, cfg["init_std"])
    if order == 2:
        torch.nn.init.zeros_(y.weight)
    opt = optimizer([x.weight] if order == 1 else [x.weight, y.weight], cfg)
    degrees = torch.bincount(pairs[:, 0]).float().pow(cfg["negative_power"])
    # Binary historical graph: each edge is sampled equally in both directions.
    for _ in range(cfg["epochs"]):
        for b in torch.randperm(len(pairs)).split(cfg["batch_size"]):
            u, v = pairs[b].T
            noise = torch.multinomial(degrees, len(
                b)*cfg["negatives"], True).view(-1, cfg["negatives"])
            center = x(u)
            pos = (center*y(v)).sum(1)
            neg = (center[:, None, :]*y(noise)).sum(2)
            loss = -(F.logsigmoid(pos)+F.logsigmoid(-neg).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return x.weight.detach().numpy().astype(float)


class LINE(BaseEmbedding):
    """LINE predictor for first co-occurrence."""
    name = "LINE"

    def vectorizers(self, params):
        return [lambda g: line_one(g, params, 1), lambda g: line_one(g, params, 2)]
