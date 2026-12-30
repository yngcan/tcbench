"""Deterministic unweighted random walks and single-worker Gensim Skip-gram."""
import numpy as np


def walks(graph, rng, p, q, length, repeats):
    """Return one walk per active vertex per shuffled pass. Reject by second-order bias."""
    if not (0 < p < np.inf and 0 < q < np.inf and length >= 2 and repeats >= 1):
        raise ValueError("Invalid random walk parameters")
    n = len(graph)
    degree = np.array([graph.degree(i) for i in range(n)], dtype=np.int64)
    offset = np.r_[0, np.cumsum(degree)]
    active = np.flatnonzero(degree)
    neighbors = np.fromiter((v for u in range(n) for v in sorted(graph[u])), dtype=np.int64)
    if p != 1 or q != 1:
        keys = np.r_[np.repeat(np.arange(n, dtype=np.int64), degree)*n+neighbors, n*n]
    out = np.empty((length, len(active)*repeats), dtype=np.int64)
    out[0] = np.concatenate([rng.permutation(active) for _ in range(repeats)])
    for step in range(1, length):
        todo = np.arange(out.shape[1])
        while len(todo):
            last = out[step-1, todo]
            proposal = neighbors[offset[last]+rng.integers(degree[last])]
            out[step, todo] = proposal
            if step == 1 or (p == 1 and q == 1):
                break
            prev = out[step-2, todo]
            edge = prev*n+proposal
            connected = keys[np.searchsorted(keys, edge)] == edge
            weight = np.where(proposal == prev, 1/p, np.where(connected, 1., 1/q))
            todo = todo[rng.random(len(todo))*max(1., 1/p, 1/q) >= weight]
    return out.T.copy()


def skipgram(graph, cfg, p, q, *, hs):
    try:
        from gensim.models import Word2Vec
    except ImportError as exc:
        raise ImportError("Install tcbench[walks] for DeepWalk and node2vec") from exc
    seed = int(cfg["seed"]+graph.year)
    paths = walks(graph.g, np.random.default_rng(seed), p, q, cfg["walk_length"], cfg["walks_per_node"])
    z = np.zeros((len(graph.codes), cfg["dim"]), dtype=float)
    if len(paths) == 0:
        return z
    # String keys avoid Gensim interpreting a numeric node ID as a row index.
    tokens = [str(i) for i in range(len(z))]
    sentences = [[tokens[i] for i in walk] for walk in paths]
    model = Word2Vec(sentences, vector_size=cfg["dim"], window=cfg["context_size"],
                     min_count=0, workers=1, sg=1, hs=int(hs), negative=0 if hs else cfg["negatives"],
                     ns_exponent=cfg.get("negative_power", .75), alpha=cfg["lr"], min_alpha=min(.0001, cfg["lr"]),
                     epochs=cfg["epochs"], seed=seed, shrink_windows=True)
    for i, key in enumerate(tokens):
        if key in model.wv:
            z[i] = model.wv[key]
    return z
