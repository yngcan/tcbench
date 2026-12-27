"""Adapters for historical NetworkX, SciPy and PyG data."""
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

from .graph import Snapshot
from .samples import PairInput, Samples


def to_sparse(graph, *, weighted=True):
    mat = nx.to_scipy_sparse_matrix(graph.g, nodelist=range(len(graph.codes)),
                                    weight="weight" if weighted else None, format="csr")
    return csr_matrix(mat)


def edge_index(graph):
    """Bidirectional historical edges in deterministic PyG order."""
    import torch
    e = torch.tensor(sorted(graph.g.edges()), dtype=torch.long).reshape(-1, 2).T
    return torch.cat([e, e.flip(0)], dim=1).contiguous()


def to_pyg(graph, pairs=None, labels=None):
    """Separate observed message edges from prediction targets in one PyG Data object."""
    import torch
    from torch_geometric.data import Data
    from ..features import node_features

    ei = edge_index(graph)
    attributes = [graph.g[u][v] for u, v in ei.T.tolist()]
    data = Data(x=torch.as_tensor(node_features(graph), dtype=torch.float32), edge_index=ei,
                edge_weight=torch.tensor([d.get("weight", 1)
                                         for d in attributes], dtype=torch.float64),
                num_nodes=len(graph.codes))
    data.snapshot_year = graph.year
    data.node_codes = list(graph.codes)
    data.edge_years = [tuple(d.get("years", ())) for d in attributes]
    if pairs is not None:
        data.edge_label_index = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    if labels is not None:
        if pairs is None:
            raise ValueError("Labels need candidate pairs.")
        data.edge_label = torch.tensor(labels, dtype=torch.float32)
    return data


def from_pyg(data, *, labels=True):
    """Restore a single temporal snapshot, optionally with edge targets."""
    if getattr(data, "num_graphs", 1) != 1:
        raise ValueError("Pass one graph per time point, not a batched graph.")
    n = data.num_nodes
    g = nx.Graph()
    g.add_nodes_from(range(n))
    ei = data.edge_index.detach().cpu().numpy()
    if ei.ndim != 2 or ei.shape[0] != 2 or ei.dtype.kind not in "iu":
        raise ValueError("edge_index must be an integral [2,E] tensor.")
    w = getattr(data, "edge_weight", None)
    weights = np.ones(ei.shape[1]) if w is None else w.detach().cpu().numpy().reshape(-1)
    times = getattr(data, "edge_years", [()] * ei.shape[1])
    if len(weights) != ei.shape[1] or len(times) != ei.shape[1]:
        raise ValueError("Misaligned PyG edge attributes.")
    year = int(data.snapshot_year)
    for (i, j), weight, history in zip(ei.T.tolist(), weights, times):
        if any(t >= year for t in history):
            raise ValueError("Historical timestamps must precede the forecast.")
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Historical edge weights must be positive.")
        if g.has_edge(i, j) and g[i][j]["weight"] != weight:
            raise ValueError("Opposite edge weights disagree.")
        g.add_edge(i, j, weight=float(weight), years=list(history))
    graph = Snapshot(year, g, tuple(data.node_codes))
    idx = getattr(data, "edge_label_index", None)
    if idx is None:
        return graph
    pairs = idx.detach().cpu().numpy().T
    if labels and getattr(data, "edge_label", None) is not None:
        return Samples(graph, pairs, data.edge_label.detach().cpu().numpy())
    return PairInput(graph, pairs)
