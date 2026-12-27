"""Positive annual observations and graph-specific accessors."""
import csv
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import numpy as np
from .graph import build_graph, get_candidates


@dataclass(frozen=True)
class EdgeTable:
    codes: tuple
    rows: np.ndarray

    def __len__(self):
        return len(self.rows)


class Dataset:
    """Read positive observations from a directory or two EdgeTable objects."""

    def __init__(self, path, test=None, *, windows=None):
        self.windows = windows
        if isinstance(path, EdgeTable):
            if not isinstance(test, EdgeTable) or path.codes != test.codes:
                raise ValueError("Expected two edge tables with the same vocabulary.")
            self.train, self.test = path, test
        else:
            if test is not None:
                raise ValueError("Pass a directory or two EdgeTable objects.")
            folder = Path(path)
            self.train, self.test = _read(folder)
            manifest = folder.parent / "splits.json"
            if self.windows is None and manifest.is_file():
                spec = json.loads(manifest.read_text(encoding="utf-8")).get(folder.name, {})
                self.windows = spec.get("train_windows")
        if self.train.rows[:, 2].max() >= self.test.rows[:, 2].min():
            raise ValueError("Training must end before testing begins.")

    def prepare(self, *, test_sampling=None, validation="last", **options):
        from .split import prepare
        return prepare(self, test_sampling=test_sampling, validation=validation, **options)

    def test_samples(self, sampling=None, **options):
        from ..sampling import create_samples
        return create_samples(self.test_graph, self.test, sampling=sampling, role="test", **options)

    def snapshot(self, start_year):
        return build_graph(self.train, start_year=start_year)

    def to_networkx(self, start_year):
        return self.snapshot(start_year).to_networkx()

    def to_sparse(self, start_year, weighted=True):
        return self.snapshot(start_year).to_sparse(weighted)

    def to_pyg(self, start_year):
        return self.snapshot(start_year).to_pyg()

    @cached_property
    def test_graph(self):
        return build_graph(self.train, start_year=int(self.test.rows[:, 2].min()))

    @cached_property
    def test_pairs(self):
        return get_candidates(self.test_graph)

    @cached_property
    def test_labels(self):
        from ..sampling.labels import get_positive_edges, _labels
        return _labels(self.test_graph, self.test_pairs,
                       get_positive_edges(self.test_graph, self.test)).astype(np.int8)


def load_data(path):
    return Dataset(path)


def _read(path):
    folder = Path(path)
    with (folder / "nodes.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
        codes = {int(r["node_id"]): r["cpc"] for r in records}
        if len(records) != len(codes) or set(codes) != set(range(len(codes))):
            raise ValueError("Expected unique node IDs starting at zero.")
    lookup = tuple(codes[i] for i in range(len(codes)))
    if len(set(lookup)) != len(lookup):
        raise ValueError("CPC codes must be unique.")

    def read(split):
        with (folder / (split + ".csv")).open(encoding="utf-8-sig") as f:
            if next(f).strip() != "source,target,year,weight":
                raise ValueError("Expected positive annual observations only.")
            rows = np.loadtxt(f, delimiter=",", dtype=np.int64, ndmin=2)
        if not len(rows) or rows.shape[1] != 4:
            raise ValueError("Invalid annual edge table.")
        u, v, year, weight = rows.T
        if (u < 0).any() or (v >= len(lookup)).any() or (u >= v).any() or (weight <= 0).any():
            raise ValueError("Expected ordered, distinct endpoints and positive weights.")
        if len(np.unique(rows[:, :3], axis=0)) != len(rows):
            raise ValueError("Duplicate annual edge.")
        return EdgeTable(lookup, rows)

    train, test = read("train"), read("test")
    return train, test
