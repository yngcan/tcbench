"""Positive annual observations and graph-specific accessors."""
import csv
import json
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from io import StringIO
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
        self.name = None
        self._official = None
        self.windows = windows
        if isinstance(path, EdgeTable):
            if not isinstance(test, EdgeTable) or path.codes != test.codes:
                raise ValueError("Expected two edge tables with the same vocabulary.")
            self.train, self.test = path, test
        else:
            if test is not None:
                raise ValueError("Pass a directory or two EdgeTable objects.")
            folder = Path(path)
            self.name = folder.name
            self.train, self.test = _read(folder)
            manifest = folder.parent / "splits.json"
            if self.windows is None and manifest.is_file():
                spec = json.loads(manifest.read_text(encoding="utf-8")).get(folder.name, {})
                self.windows = spec.get("train_windows")
        if self.train.rows[:, 2].max() >= self.test.rows[:, 2].min():
            raise ValueError("Training must end before testing begins.")

    @property
    def is_official(self):
        """Only load_official verifies the calendar and the reference bytes."""
        return self._official is not None

    @property
    def test_window(self):
        if self.is_official:
            return tuple(self._official["test_window"])
        years = self.test.rows[:, 2]
        return int(years.min()), int(years.max())

    def prepare_history(self, *, protocol=None, validation="last", windows=None):
        """Prepare labeled history and its full validation pool without sampling the test."""
        from .split import prepare_history
        return prepare_history(self, protocol=protocol, validation=validation, windows=windows)

    def test_pool(self, stage=None):
        """Sample the test period independently, with canonical nested ratios."""
        from ..sampling import stage_pool
        return stage_pool(self.test_graph, self.test, stage, role="test", window=self.test_window)

    def prepare(self, *, test_sampling=None, validation="last", **options):
        from .split import prepare
        return prepare(self, test_sampling=test_sampling, validation=validation, **options)

    def test_samples(self, sampling=None, **options):
        from ..sampling import create_samples
        sample = create_samples(self.test_graph, self.test, sampling=sampling, role="test", **options)
        return replace(sample, window=self.test_window)

    def snapshot(self, start_year):
        return build_graph(self.train, start_year=start_year, dataset_name=self.name)

    def to_networkx(self, start_year):
        return self.snapshot(start_year).to_networkx()

    def to_sparse(self, start_year, weighted=True):
        return self.snapshot(start_year).to_sparse(weighted)

    def to_pyg(self, start_year):
        return self.snapshot(start_year).to_pyg()

    @cached_property
    def test_graph(self):
        return self.snapshot(self.test_window[0])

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


def _read(path, hashes=None):
    folder = Path(path)

    def open_csv(name):
        file = folder / name
        if hashes is None:
            return file.open(encoding="utf-8-sig")
        # Parse precisely the bytes checked against the manifest.
        raw = file.read_bytes()
        if sha256(raw).hexdigest() != hashes[name]:
            raise ValueError(f"SHA-256 mismatch for {folder.name}/{name}.")
        return StringIO(raw.decode("utf-8-sig"))

    with open_csv("nodes.csv") as f:
        records = list(csv.DictReader(f))
        codes = {int(r["node_id"]): r["cpc"] for r in records}
        if len(records) != len(codes) or set(codes) != set(range(len(codes))):
            raise ValueError("Expected unique node IDs starting at zero.")
    lookup = tuple(codes[i] for i in range(len(codes)))
    if len(set(lookup)) != len(lookup):
        raise ValueError("CPC codes must be unique.")

    def read(split):
        with open_csv(split + ".csv") as f:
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
