"""Model names and lazy imports. Optional dependencies load on demand."""
from importlib import import_module

GROUPS = {
    "CN": "similarity",
    "AA": "similarity",
    "RA": "similarity",
    "Jaccard": "similarity",
    "PA": "similarity",
    "LR": "machine_learning",
    "RF": "machine_learning",
    "XGBoost": "machine_learning",
    "SVM": "machine_learning",
    "DeepWalk": "embedding",
    "node2vec": "embedding",
    "LINE": "embedding",
    "GCN": "gnn",
    "GAT": "gnn",
    "GraphSAGE": "gnn",
    "SEAL": "subgraph",
    "BUDDY": "subgraph",
    "NCN": "subgraph",
    "LP": "similarity",
    "Katz": "similarity",
    "RWR": "similarity",
    "MLP": "machine_learning",
    "NetMF": "embedding",
    "GAE": "autoencoder",
    "VGAE": "autoencoder",
    "ELPH": "subgraph",
    "NCNC": "subgraph",
    "GraphGPS": "transformer",
    "GT": "transformer"
}


def list_models(family=None, *, fusion=None):
    """Return ordered names, optionally restricted to a family."""
    if family is not None and family not in GROUPS.values():
        raise ValueError(f"Unknown family {family}")
    names = tuple(k for k, group in GROUPS.items() if family is None or family == group)
    if fusion is None:
        return names
    from .features.fusion import FUSIONS, supported_fusions
    if not isinstance(fusion, str) or fusion not in FUSIONS:
        raise ValueError(f"Unknown fusion {fusion!r}. Choose from {tuple(FUSIONS)}.")
    return tuple(k for k in names if fusion in supported_fusions(k))


def model_class(name):
    key = "node2vec" if name == "Node2Vec" else name
    if key not in GROUPS:
        raise AttributeError(name)
    module = import_module(f".models.{GROUPS[key]}.{key.lower()}", __package__)
    return getattr(module, "Node2Vec" if key == "node2vec" else key)


def get_model(name, **params):
    if name not in GROUPS and name != "Node2Vec":
        raise ValueError(f"Unknown model {name}")
    return model_class(name)(**params)
