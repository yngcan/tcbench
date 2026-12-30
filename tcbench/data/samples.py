"""Paired input and labeled sample types. Node ids are local to each graph."""
from dataclasses import dataclass, field
import numpy as np

from .graph import Snapshot


def _pairs(graph, pairs):
    p = np.asarray(pairs)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty integer array of shape (n, 2).")
    if p.min() < 0 or p.max() >= len(graph.codes) or np.any(p[:, 0] == p[:, 1]):
        raise ValueError("Unknown endpoint or self-loop.")
    return np.sort(p, axis=1).astype(np.int64, copy=False)


@dataclass(frozen=True)
class PairInput:
    graph: Snapshot
    pairs: np.ndarray
    window: tuple[int, int] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "pairs", _pairs(self.graph, self.pairs))

        if self.window is not None:
            start, end = self.window
            if start != self.graph.year or end < start:
                raise ValueError("Expected a label window starting at the snapshot cutoff.")
            object.__setattr__(self, "window", (start, end))

    @property
    def shape(self):
        return self.pairs.shape

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, indices):
        return PairInput(self.graph, np.atleast_2d(self.pairs[indices]), window=self.window)

    def to_pyg(self):
        from .converters import to_pyg
        return to_pyg(self.graph, self.pairs, window=self.window)


@dataclass(frozen=True)
class Samples(PairInput):
    labels: np.ndarray
    sources: np.ndarray | None = None
    ties: np.ndarray | None = None

    def __init__(self, graph, pairs, labels, sources=None, ties=None, window=None):
        # Retain the public six-position signature while PairInput.window is keyword-only.
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "ties", ties)
        super().__init__(graph, pairs, window=window)

    def __post_init__(self):
        super().__post_init__()
        p = self.pairs
        y = np.asarray(self.labels)
        if y.shape != (len(p),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one 0/1 label per pair.")
        if len(np.unique(p, axis=0)) != len(p) or any(self.graph.g.has_edge(u, v) for u, v in p):
            raise ValueError("Duplicate pair or historical edge.")
        object.__setattr__(self, "labels", y.astype(int, copy=False))
        for name in ("sources", "ties"):
            item = getattr(self, name)
            if item is not None:
                arr = np.asarray(item)
                if arr.shape != y.shape:
                    raise ValueError(f"Expected one {name} entry per pair.")
                if name == "sources" and (not np.isin(arr, [0, 1, 2]).all()
                                          or not np.array_equal(arr == 0, y == 1)):
                    raise ValueError("Draw provenance and labels disagree.")
                object.__setattr__(self, name, arr)

    @property
    def X(self):
        return PairInput(self.graph, self.pairs, window=self.window)

    @property
    def y(self):
        return self.labels

    @property
    def edges(self):
        return self.pairs

    def __getitem__(self, indices):
        if isinstance(indices, tuple):
            indices = indices[0]
        ids = np.atleast_1d(np.arange(len(self))[indices])
        return Samples(self.graph, self.pairs[ids], self.labels[ids],
                       None if self.sources is None else self.sources[ids],
                       None if self.ties is None else self.ties[ids], self.window)

    def to_pyg(self):
        from .converters import to_pyg
        return to_pyg(self.graph, self.pairs, self.labels, window=self.window,
                      sources=self.sources, ties=self.ties)
