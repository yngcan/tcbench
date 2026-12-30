"""Reference calendars, verified inputs and first-link coverage audits."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .dataset import Dataset, _read


# Digest of the canonical JSON representation of datasets/splits.json.
# Pinning the calendar also protects against replacing a CSV and its local hash together.
MANIFEST_SHA256 = "e91e81c93164a986a45c238c0ff04a7307c00b65d6e7c077c5d6da841bd661a8"


def load_official(path):
    """Load a verified dataset directory or a separately installed TC_* reference.

    A Path or a string containing directory components always selects a local
    directory. Missing or corrupt explicit paths never fall back to a bundle.
    """
    folder = Path(path)
    if (isinstance(path, str) and path.startswith("TC_")
            and path == folder.name and "\\" not in path):
        folder = Path(__file__).resolve().parents[1] / "resources" / "datasets" / path
    manifest = folder.parent / "splits.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            "This source release does not include reference datasets. "
            "Pass a verified local dataset path with splits.json in its parent folder, "
            "or use tcbench.Dataset for custom data."
        )
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    if sha256(canonical).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Unrecognized official calendar or hashes in {manifest}.")
    if folder.name not in spec:
        raise ValueError(f"Unknown official dataset {folder.name}.")
    record = spec[folder.name]
    train, test = _read(folder, hashes=record["sha256"])
    start, end = record["test_window"]
    first_year = record["history_from"]
    train_years = train.rows[:, 2]
    test_years = test.rows[:, 2]
    if train_years.min() != first_year or train_years.max() >= start:
        raise ValueError(f"{folder.name}/train.csv violates the official history period.")
    if test_years.min() < start or test_years.max() > end:
        raise ValueError(f"{folder.name}/test.csv violates the official test period.")
    windows = tuple(map(tuple, record["train_windows"]))
    previous = first_year
    for left, right in windows:
        if not previous < left <= right < start:
            raise ValueError(f"Overlapping or invalid historical window {left}..{right}.")
        previous = right

    train.rows.setflags(write=False)
    test.rows.setflags(write=False)
    data = Dataset(train, test, windows=windows)
    data.name = folder.name
    data._official = record
    return data


def verify_dataset(path):
    """Return a JSON-ready coverage audit. Counts of edges refer to distinct CPC pairs."""
    data = load_official(path)
    graph = data.test_graph
    start, end = data.test_window
    if graph.year != start or any(max(info["years"]) >= start
                                  for _, _, info in graph.g.edges(data=True)):
        raise ValueError(f"Invalid historical snapshot for {data.name}.")
    active = set(graph.codes)
    rows = data.test.rows
    codes = data.test.codes
    pairs = np.unique(rows[:, :2], axis=0)
    new_edges = sum(codes[i] not in active or codes[j] not in active for i, j in pairs)
    positive = int(data.test_labels.sum())
    return {
        "dataset": data.name,
        "official": True,
        "sha256": dict(data._official["sha256"]),
        "manifest_sha256": MANIFEST_SHA256,
        "history_from": data._official["history_from"],
        "train_windows": [list(w) for w in data.windows],
        "test_window": [start, end],
        "historical_nodes": len(active),
        "historical_edges": graph.g.number_of_edges(),
        "test_rows": len(rows),
        "distinct_test_pairs": len(pairs),
        "new_node_edges": new_edges,
        "repeated_edges": len(pairs) - new_edges - positive,
        "test_positives": positive,
        "full_pairs": len(data.test_pairs),
    }
