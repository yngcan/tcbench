"""Adapters for historical NetworkX, SciPy and PyG data."""
from hashlib import sha256
import json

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


def _historical_columns(graph):
    """Use the original node statistics as the standard PyG input prefix."""
    from ..features.node import numeric
    return np.column_stack(numeric(graph)).astype(np.float32)


def _code_digest(codes):
    return sha256(json.dumps(list(map(str, codes)), ensure_ascii=False).encode("utf-8")).hexdigest()


def to_pyg(graph, pairs=None, labels=None, *, window=None, sources=None, ties=None):
    """Export historical inputs, optional targets and separate audit fields.

    x starts with the three original historical statistics. Additional columns
    are copied from graph.node_attributes in snapshot order. Labeled audit
    fields must never be concatenated to the features.
    """
    import torch
    from torch_geometric.data import Data

    ei = edge_index(graph)
    attributes = [graph.g[u][v] for u, v in ei.T.tolist()]
    values = _historical_columns(graph)
    if graph.node_attributes is not None:
        values = np.column_stack((values, graph.node_attributes))
    data = Data(x=torch.as_tensor(values, dtype=torch.float32), edge_index=ei,
                edge_weight=torch.tensor([d.get("weight", 1)
                                         for d in attributes], dtype=torch.float64),
                num_nodes=len(graph.codes))
    data.snapshot_year = graph.year
    data.node_codes = list(graph.codes)
    # NetworkX uses insertion order to orient undirected edges. Recreate the
    # order so both the PyG columns and message-passing sums stay reproducible.
    data.node_iteration_order = list(graph.g)
    # Sorting edge_index loses the order of floating-point sums in AA and RA.
    data.neighbor_iteration_order = [list(graph.g[u]) for u in range(len(graph.codes))]
    data.code_order_sha256 = _code_digest(graph.codes)
    if graph.dataset_name is not None:
        data.dataset_name = graph.dataset_name
    if window is not None:
        data.label_window = tuple(window)
    data.edge_years = [tuple(d.get("years", ())) for d in attributes]
    if pairs is not None:
        data.edge_label_index = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    if labels is not None:
        if pairs is None:
            raise ValueError("Labels need candidate pairs.")
        data.edge_label = torch.tensor(labels, dtype=torch.float32)
    if sources is not None or ties is not None:
        if labels is None:
            raise ValueError("Sampling provenance requires labeled targets.")
        if sources is not None:
            data.sample_sources = torch.tensor(sources)
        if ties is not None:
            data.sample_ties = torch.tensor(ties)
    return data


def _restore_attributes(data, graph):
    x = getattr(data, "x", None)
    if x is None:
        return graph
    if x.ndim != 2 or x.shape[0] != len(graph.codes) or x.shape[1] == 0 or x.is_complex():
        raise ValueError("PyG x must be a real [num_nodes, features] tensor.")
    values = x.detach().float().cpu().numpy()
    # External PyG data can replace x entirely. Strip the historical prefix
    # only when it agrees with the reconstructed graph row by row.
    prefix = _historical_columns(graph)
    if np.array_equal(values[:, :prefix.shape[1]], prefix):
        values = values[:, prefix.shape[1]:]
    return graph.with_node_attributes(values) if values.shape[1] else graph


def _audit_array(data, name):
    value = getattr(data, name, None)
    return None if value is None else value.detach().cpu().numpy()


def _restore_neighbor_order(g, data):
    """Recover native summation order only when the topology is unchanged."""
    saved = getattr(data, "neighbor_iteration_order", None)
    if saved is None or len(saved) != len(g):
        return
    if any(len(saved[u]) != len(row) or set(saved[u]) != row.keys()
           for u, row in g.adjacency()):
        return
    # Reorder the adjacency dictionaries without replacing any PyG edge data.
    # Both directions must retain the same NetworkX edge-attribute dictionary.
    for u, row in g.adjacency():
        for v in saved[u]:
            row[v] = row.pop(v)


def from_pyg(data, *, labels=True):
    """Restore a single temporal snapshot, optionally with edge targets."""
    if getattr(data, "num_graphs", 1) != 1:
        raise ValueError("Pass one graph per time point, not a batched graph.")
    n = data.num_nodes
    codes = tuple(data.node_codes)
    if len(codes) != n or (hasattr(data, "code_order_sha256")
                            and data.code_order_sha256 != _code_digest(codes)):
        raise ValueError("PyG node count or CPC order changed.")
    order = getattr(data, "node_iteration_order", range(n))
    if len(order) != n or set(order) != set(range(n)):
        raise ValueError("Invalid PyG node iteration order.")
    g = nx.Graph()
    g.add_nodes_from(order)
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
        if g.has_edge(i, j):
            if g[i][j]["weight"] != weight:
                raise ValueError("Opposite edge weights disagree.")
            if g[i][j]["years"] != list(history):
                raise ValueError("Opposite edge timestamps disagree.")
        g.add_edge(i, j, weight=float(weight), years=list(history))
    graph = Snapshot(year, g, codes, dataset_name=getattr(data, "dataset_name", None))
    _restore_neighbor_order(g, data)
    graph = _restore_attributes(data, graph)
    window = getattr(data, "label_window", None)
    idx = getattr(data, "edge_label_index", None)
    if idx is None:
        return graph
    pairs = idx.detach().cpu().numpy().T
    if labels and getattr(data, "edge_label", None) is not None:
        return Samples(graph, pairs, data.edge_label.detach().cpu().numpy(),
                       sources=_audit_array(data, "sample_sources"),
                       ties=_audit_array(data, "sample_ties"), window=window)
    return PairInput(graph, pairs, window=window)
