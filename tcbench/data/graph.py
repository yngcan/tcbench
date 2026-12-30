"""Historical snapshots and stable undirected candidate order."""
from dataclasses import dataclass, field, replace
from typing import Sequence

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Snapshot:
    """Graph available immediately before year. Nodes are indices into codes."""
    year: int
    g: nx.Graph
    codes: Sequence[str]
    node_attributes: np.ndarray | None = field(default=None, repr=False, compare=False)
    dataset_name: str | None = None

    def __post_init__(self):
        if self.g.is_directed() or self.g.is_multigraph() or nx.number_of_selfloops(self.g):
            raise ValueError("Expected an undirected simple graph without self-loops.")
        if set(self.g) != set(range(len(self.codes))) or len(set(self.codes)) != len(self.codes):
            raise ValueError("Nodes must index unique codes starting at zero.")

        if self.dataset_name is not None and (
                not isinstance(self.dataset_name, str) or not self.dataset_name.strip()):
            raise ValueError("Expected a nonempty dataset name.")
        if self.node_attributes is not None:
            x = np.asarray(self.node_attributes)
            if x.ndim != 2 or x.shape[0] != len(self.codes) or not x.shape[1] or x.dtype.kind not in "biuf":
                raise ValueError("Node attributes must be a numeric [num_nodes, features] matrix.")
            with np.errstate(over="ignore", invalid="ignore"):
                x = np.array(x, dtype=np.float32, copy=True, order="C")
            if not np.isfinite(x).all():
                raise ValueError("Node attributes must be finite in float32.")
            x.setflags(write=False)
            object.__setattr__(self, "node_attributes", x)

    def with_node_attributes(self, values, *, codes=None):
        """Attach external columns in local node order, or pass None to remove them."""
        if codes is not None and tuple(codes) != tuple(self.codes):
            raise ValueError("Node attributes use a different CPC order.")
        return replace(self, node_attributes=values)

    def to_networkx(self):
        return self.g.copy()

    def to_sparse(self, weighted=True):
        from .converters import to_sparse
        return to_sparse(self, weighted=weighted)

    def to_pyg(self):
        from .converters import to_pyg
        return to_pyg(self)


def get_edges(edges, start_year=None, end_year=None):
    from .dataset import EdgeTable
    years = edges.rows[:, 2]
    mask = np.ones(len(edges), dtype=bool)
    if start_year is not None:
        mask &= years >= start_year
    if end_year is not None:
        mask &= years <= end_year
    return EdgeTable(edges.codes, edges.rows[mask])


def build_graph(edges, weighted=True, *, start_year=None, dataset_name=None):
    """Use only rows earlier than the forecast. Never add unseen codes."""
    if start_year is None:
        start_year = int(edges.rows[:, 2].max())+1
    g = nx.Graph()
    rows = get_edges(edges, end_year=start_year-1).rows
    for u, v, year, w in rows[np.argsort(rows[:, 2], kind="stable")].tolist():
        if not g.has_edge(u, v):
            g.add_edge(u, v, weight=0, years=[])
        attr = g[u][v]
        attr["weight"] = attr["weight"] + w if weighted else 1
        attr["years"].append(year)
    active = sorted(g)
    if not active:
        raise ValueError("No historical edges at this forecast date.")
    ids = {u: i for i, u in enumerate(active)}
    return Snapshot(start_year, nx.relabel_nodes(g, ids), tuple(edges.codes[i] for i in active),
                    dataset_name=dataset_name)


def get_candidates(graph):
    """All unordered nonedges between historical nodes in a stable order."""
    u, v = np.triu_indices(len(graph.codes), 1)
    mask = nx.to_numpy_array(graph.g, nodelist=range(len(graph.codes)), weight=None, dtype=bool)
    return np.column_stack([u, v])[~mask[u, v]]
