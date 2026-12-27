"""Random walks and skip-gram with negative sampling."""
import numpy as np
import torch
from torch.nn import functional as F
from .neural import optimizer


def walks(graph, rng, p, q, length, repeats):
    """Unweighted walks with transition weights 1/p, 1 and 1/q."""
    n = len(graph)
    adj = np.zeros((n, n), dtype=bool)
    rows = np.zeros((n, n), dtype=np.int64)
    deg = np.zeros(n, dtype=np.int64)
    for u in range(n):
        ns = sorted(graph[u])
        adj[u, ns] = True
        rows[u, :len(ns)] = ns
        deg[u] = len(ns)
    w = np.empty((length, n*repeats), dtype=np.int64)
    w[0] = np.tile(np.arange(n), repeats)
    for k in range(1, length):
        todo = np.arange(w.shape[1])
        while len(todo):
            last = w[k-1, todo]
            proposal = rows[last, rng.integers(deg[last])]
            w[k, todo] = proposal
            if k == 1:
                break
            prev = w[k-2, todo]
            prob = np.where(prev == proposal, 1/p, np.where(adj[prev, proposal], 1., 1/q))
            todo = todo[rng.random(len(todo))*max(1., 1/p, 1/q) >= prob]
    return torch.from_numpy(w.T.copy())


def skipgram(graph, cfg, p, q):
    seed = cfg["seed"]+graph.year
    dim = cfg["dim"]
    if p <= 0 or q <= 0 or cfg["walk_length"] < 2 or cfg["context_size"] < 1:
        raise ValueError("Invalid walk parameters.")
    graph = graph.g
    if any(d == 0 for _, d in graph.degree()):
        raise ValueError("Walks require a graph without isolates.")
    torch.manual_seed(seed)
    paths = walks(graph, np.random.default_rng(seed), p, q,
                  cfg["walk_length"], cfg["walks_per_node"])
    pair = torch.cat([torch.stack([paths[:, :-k].flatten(), paths[:, k:].flatten()], dim=1)
                      for k in range(1, cfg["context_size"]+1)])
    pair = torch.cat((pair, pair.flip(1)))
    x = torch.nn.Embedding(len(graph), dim)
    y = torch.nn.Embedding(len(graph), dim)
    torch.nn.init.normal_(x.weight, 0., cfg["init_std"])
    torch.nn.init.zeros_(y.weight)
    opt = optimizer([x.weight, y.weight], cfg)
    base = torch.bincount(paths.flatten()).float().pow(cfg["negative_power"])
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(len(pair)).split(cfg["batch_size"]):
            u, v = pair[idx].T
            negative = torch.multinomial(
                base, len(idx)*cfg["negatives"], True).reshape(-1, cfg["negatives"])
            center = x(u)
            pos = (center*y(v)).sum(1)
            neg = (center[:, None, :]*y(negative)).sum(2)
            loss = -(F.logsigmoid(pos)+F.logsigmoid(-neg).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return x.weight.detach().numpy().astype(float)
