"""Frozen English patent abstract features for historical CPC snapshots.

Only the optional text path reads the separate feature files. Graph edges and target
pairs remain homogeneous. The encoder's training horizon is unknown, so the
reference text study is retrospective even with strict document cutoffs.
"""
from datetime import date
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "resources" / "abstract_minilm"
DIM = 384
FEATURE = "abstract_cosine"
DEFAULT = "abstract_minilm"
_MANIFEST_SHA256 = "4ed06e5923fed2990d6ef6192ee0c0ade9d486899dd35627922575cca294b8c9"


def _history_digest(graph):
    """Fingerprint undirected edges, cumulative weights and active years."""
    edges = sorted((min(i, j), max(i, j), float(a.get("weight", 1)),
                    sorted(a.get("years", ()))) for i, j, a in graph.g.edges(data=True))
    raw = json.dumps(edges, separators=(",", ":"), default=int, allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def _verified(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return raw


@lru_cache(maxsize=1)
def _manifest():
    if not (ROOT / "manifest.json").is_file():
        raise FileNotFoundError(
            "The optional reference abstract features are absent from the public "
            "source release. Use a feature profile without reference text."
        )
    info = json.loads(_verified(ROOT / "manifest.json", _MANIFEST_SHA256))
    for name, digest in info["files"].items():
        _verified(ROOT / name, digest)
    return info


def _read(directory, dataset, year, *, official):
    entry = _manifest()["windows"][dataset][str(year)]
    meta_path = directory / "metadata.json"
    raw = _verified(meta_path, entry["metadata_sha256"]) if official else meta_path.read_bytes()
    meta = json.loads(raw)
    expected = dict(feature=DEFAULT, dataset=dataset, start_year=year, dim=DIM,
                    encoder=_manifest()["revision"], retrospective=True,
                    sha256_historical_records=entry["sha256_historical_records"])
    if any(meta.get(k) != value for k, value in expected.items()):
        raise ValueError("Unexpected abstract metadata, encoder or history")
    if date.fromisoformat(meta["latest"]).year >= year:
        raise ValueError("Abstract availability must precede the forecast")

    def array(name):
        data = _verified(directory / name, meta["files"][name])
        return np.load(BytesIO(data), allow_pickle=False)

    codes = array("codes.npy")
    nodes = array("nodes.npy")
    missing = array("mask.npy")
    counts = array("counts.npy")
    n = entry["nodes"]
    if (codes.shape != (n,) or codes.dtype.kind != "U" or len(set(codes)) != n
            or nodes.shape != (n, DIM) or nodes.dtype != np.float32
            or counts.shape != (n,) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or missing.shape != (n,) or missing.dtype != np.bool_
            or not np.array_equal(missing, counts == 0)
            or int(missing.sum()) != meta["missing"] or meta["nodes"] != n
            or not np.isfinite(nodes).all() or np.any(nodes[missing] != 0)
            or not np.allclose(np.linalg.norm(nodes[~missing], axis=1), 1, atol=2e-6, rtol=0)):
        raise ValueError("Invalid abstract matrix, counts, codes or missing mask")
    return codes, nodes, missing


@lru_cache(maxsize=22)
def _bundled(dataset, year):
    # Module cache only. Estimators do not own any embedding tables.
    return _read(ROOT / "vectors" / dataset / str(year), dataset, year, official=True)


def load_nodes(dataset, graph, root=None):
    """Load (float32 features, boolean missing mask) in snapshot-local order.

    Supply the exact official dataset name and a matching historical Snapshot.
    The default is offline and requires separately supplied reference features.
    For a trusted re-encoding, root may point to a separate vectors directory
    containing the same dataset/year layout. These files are read on every call.
    A missing node has an all-zero row and a true mask entry.
    """
    name = getattr(graph, "dataset_name", None)
    if name is not None and name != dataset:
        raise ValueError("Abstract dataset does not match the graph")
    windows = _manifest()["windows"]
    if not isinstance(dataset, str) or dataset not in windows:
        raise ValueError("Abstracts require an official dataset name")
    if not isinstance(graph.year, Integral) or str(graph.year) not in windows[dataset]:
        raise ValueError(f"No abstract features for {dataset} at forecast {graph.year}")
    year = int(graph.year)
    if root is None:
        codes, nodes, missing = _bundled(dataset, year)
    else:
        directory = Path(root) / dataset / str(year)
        codes, nodes, missing = _read(directory, dataset, year, official=False)
    if not np.array_equal(codes, graph.codes):
        raise ValueError("Abstract CPC order does not match the graph")
    # NetworkX edge data can change even inside a frozen Snapshot. Check each
    # input against the official history before handing out cached vectors.
    if _history_digest(graph) != windows[dataset][str(year)]["history_sha256"]:
        raise ValueError("Graph history does not match the official abstract window")
    return nodes.copy(), missing.copy()


def get_abstracts(graph):
    """Resolve the complete [N, 384] matrix from a named official snapshot."""
    nodes, missing = load_nodes(getattr(graph, "dataset_name", None), graph)
    if missing.any():
        raise ValueError("Missing node abstracts require an explicit imputation policy")
    return nodes


def pair_cosine(nodes, pairs, *, batch_size=8192):
    """Compute a symmetric [M, 1] cosine column in bounded memory.

    Frozen document centroids are already normalized. Keep their original
    float32 rounding and accumulate products in float64. Other matrices may
    be unnormalized. A pair touching a zero row scores zero.
    """
    x, p = np.asarray(nodes), np.asarray(pairs)
    if (x.ndim != 2 or x.shape[1] == 0 or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()):
        raise ValueError("Expected a finite real [N, D] node matrix")
    if (p.ndim != 2 or p.shape[1] != 2 or p.dtype.kind not in "iu"
            or (p.size and (p.min() < 0 or p.max() >= len(x)))):
        raise ValueError("Expected [M, 2] valid integer node indices")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    norms = np.linalg.norm(x.astype(np.float64, copy=False), axis=1)
    if not np.allclose(norms[norms > 0], 1, atol=2e-6, rtol=0):
        x = x / np.where(norms > 0, norms, 1)[:, None]
    out = np.empty((len(p), 1), dtype=np.float64)
    for start in range(0, len(p), batch_size):
        u, v = p[start:start+batch_size].T
        out[start:start+len(u), 0] = np.einsum("ij,ij->i", x[u], x[v], dtype=np.float64)
    return np.clip(out, -1, 1)

