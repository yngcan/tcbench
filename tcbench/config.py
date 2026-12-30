"""Defaults and external overrides."""
import json
from pathlib import Path
import numpy as np

from .registry import GROUPS, list_models

_DEFAULT = Path(__file__).with_name("configs")


def load_config(path=None):
    """Merge a partial JSON override without changing any on-disk defaults."""
    settings = {k: json.loads((_DEFAULT/f"{k}.json").read_text(encoding="utf-8"))
                for k in ("models", "sampling")}
    if path is not None:
        changes = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(changes, dict) or set(changes) - settings.keys():
            raise ValueError("Expected sampling and/or models configuration.")
        for group, values in changes.items():
            if not isinstance(values, dict) or set(values) - settings[group].keys():
                raise ValueError(f"Invalid {group} keys.")
            if group == "sampling":
                settings[group].update(values)
            else:
                for name, overrides in values.items():
                    settings[group][name] = update_config(name, **overrides)
    return settings


def get_config(model_name, path=None):
    if model_name not in GROUPS:
        raise ValueError(f"Unknown model {model_name}")
    return load_config(path)["models"][model_name]


def update_config(model_name, config=None, **overrides):
    from .features.fusion import expand_preset
    overrides = expand_preset(model_name, overrides)
    params = get_config(model_name, config)
    if model_name == "SEAL":
        aliases = {"num_hops": "hops", "hidden_channels": "width", "learning_rate": "lr"}
        for key, dest in aliases.items():
            if key in overrides:
                if dest in overrides:
                    raise ValueError(f"Do not specify both {key} and {dest}")
                overrides[dest] = overrides.pop(key)
    if set(overrides) - params.keys():
        raise ValueError(f"Unknown {model_name} options: {set(overrides)-params.keys()}")
    params.update(overrides)
    if "pair_features" in params:
        from .features.pair import pair_feature_names
        if params["pair_features"] != "native":
            pair_feature_names(params["pair_features"])
    if "node_text" in params and type(params["node_text"]) is not bool:
        raise ValueError("node_text must be a boolean.")
    if "node_text" in params:
        from .features.reduction import DIMENSIONS, MECHANISMS
        if type(params["node_dim"]) is not int or params["node_dim"] not in DIMENSIONS:
            raise ValueError("node_dim must be 32, 64, 128 or 384.")
        if params["node_fusion"] not in MECHANISMS:
            raise ValueError("node_fusion must be concat, projection or gated.")
        if not params["node_text"] and (params["node_dim"] != 384 or params["node_fusion"] != "concat"):
            raise ValueError("Set fusion='semantic15_node' or enable node_text to configure node inputs.")
    for key in ("projection_dim", "width", "batch_size", "epochs", "predict_batch", "walks_per_node", "dim",
                "minhash", "hll_registers", "hll_max_rank", "dim_per_order", "negatives",
                "head_width", "drnl_bins", "hash_dim", "hops", "context_size", "window", "negative_samples",
                "struct_width", "completion_batch", "layers", "heads", "rw_steps"):
        if key in params and (type(params[key]) is not int or params[key] < 1):
            raise ValueError(f"{model_name}.{key} must be a positive integer")
    for key in ("lr", "learning_rate", "C", "p", "q", "scale_floor"):
        if key in params and (not isinstance(params[key], (int, float))
                              or not np.isfinite(params[key]) or params[key] <= 0):
            raise ValueError(f"{model_name}.{key} must be positive")
    for key in ("restart", "spectral_fraction", "completion_prior"):
        if key in params and not 0 < params[key] < 1:
            raise ValueError(f"{key} must lie strictly between zero and one.")
    for key in ("kl_weight", "completion_scale", "epsilon", "rw_scale"):
        if key in params and (not np.isfinite(params[key]) or params[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative.")
    if model_name in ("GT", "GraphGPS", "GAE", "VGAE"):
        if not 0 <= params["dropout"] < 1:
            raise ValueError("Expected dropout in [0,1)")
    if model_name == "GT":
        if params["variant"] not in ("dwivedi", "legacy_083"):
            raise ValueError("Expected dwivedi or legacy_083")
        if type(params["lap_dim"]) is not int or params["lap_dim"] < 1:
            raise ValueError("Positive lap_dim required")
    if model_name == "GraphGPS":
        if params["normalization"] not in ("auto", "batch", "layer"):
            raise ValueError("GraphGPS normalization must be auto, batch or layer")
        if params["variant"] not in ("gps", "legacy_083") or type(params["local"]) is not bool:
            raise ValueError("Expected gps or legacy_083, local must be boolean")
        if type(params["pe_dim"]) is not int or params["pe_dim"] < 1 or (
            params["variant"]=="gps" and params["pe_dim"] >= params["width"]):
            raise ValueError("pe_dim must be positive and smaller than width for GPS")
    if model_name in ("GraphGPS", "GT"):
        if params["width"] % params["heads"] or params["rw_steps"] < 2:
            raise ValueError("Width must be divisible by heads and rw_steps must be at least 2.")
    if model_name in ("GCN", "GraphSAGE"):
        h = params["hidden"]
        if (not isinstance(h, (tuple, list)) or len(h) < 2 or
                any(type(v) is not int or v < 1 for v in h)):
            raise ValueError("hidden must contain at least two positive widths")
        if params["selection"] not in ("hits50", "ap"):
            raise ValueError("selection must be hits50 or ap")
        if params["negative_sampling"] not in ("form", "ogb", "supplied"):
            raise ValueError("negative_sampling must be form, ogb or supplied")
        if type(params["sampling_seed"]) is not int or not 0 <= params["sampling_seed"] < 2**63:
            raise ValueError("Expected a non-negative 63-bit sampling_seed")
        if not np.isfinite(params["clip_norm"]) or params["clip_norm"] <= 0:
            raise ValueError("Expected positive, finite clip_norm")
        if params["patience"] is not None and (type(params["patience"]) is not int or params["patience"] < 1):
            raise ValueError("patience must be None or a positive integer")
    if model_name in ("MLP", "GAT", "DeepWalk", "node2vec", "LINE", "NetMF", "GT", "GraphGPS", "GAE", "VGAE", "SEAL", "ELPH", "BUDDY", "NCN", "NCNC"):
        if params["selection"] not in ("ap", "hits20", "hits50"):
            raise ValueError("selection must be ap, hits20 or hits50")
        if "patience" in params and params["patience"] is not None and (
                type(params["patience"]) is not int or params["patience"] < 1):
            raise ValueError("patience must be None or a positive integer")
        if "operators" in params:
            ops = params["operators"]
            if (not isinstance(ops, (list, tuple)) or not ops or
                    any(op not in ("hadamard","average","l1","l2") for op in ops) or len(set(ops))!=len(ops)):
                raise ValueError("Provide a nonempty list of distinct symmetric operators")
        if model_name == "node2vec":
            factors = params["q_multipliers"]
            if (not isinstance(factors,(list,tuple)) or not factors or
                    any(type(k) not in (int,float) or not 0 < k*params["q"] < np.inf for k in factors)
                    or len(factors)!=len(set(factors))):
                raise ValueError("Expected distinct, finite positive q multipliers")
        if model_name in ("node2vec","DeepWalk"):
            if type(params["walk_length"]) is not int or params["walk_length"] < 2:
                raise ValueError("walk_length must be an integer of at least 2")
        if model_name == "LINE" and params["optimizer"] != "SGD":
            raise ValueError("LINE uses decayed SGD")
        if model_name in ("LINE","NetMF") and type(params["weighted"]) is not bool:
            raise ValueError("weighted must be boolean")
        if model_name == "GAT":
            if type(params["normalize_numeric"]) is not bool:
                raise ValueError("normalize_numeric must be boolean")
            for field in ("dropout","attention_dropout"):
                if not 0 <= params[field] < 1:
                    raise ValueError("dropout rates must be in [0,1)")
    if model_name in ("SEAL", "ELPH", "BUDDY", "NCN", "NCNC"):
        for key in ("input_dropout", "edge_dropout", "head_dropout", "dropout"):
            if key in params and not 0 <= params[key] < 1:
                raise ValueError("Dropout must lie in [0,1)")
        for key in ("use_edge_weight", "floor_sf", "use_zero_one", "use_structure",
                    "add_normed_features", "balance_loss", "use_common_neighbors"):
            if key in params and type(params[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        if params.get("hops", 1) not in (1, 2):
            raise ValueError("Expected one or two hops")
        if model_name == "SEAL":
            k = params["sort_k"]
            if (type(k) not in (float, int) or not (0 < k <= 1 or type(k) is int and k >= 10)
                    or params["drnl_bins"] < 2 or not 0 < params["ratio_per_hop"] <= 1):
                raise ValueError("Expected sort_k in (0,1] or integer >=10, valid labels and sampling ratio")
        if model_name in ("ELPH", "BUDDY") and params["hll_registers"] not in {2**p for p in range(4, 17)}:
            raise ValueError("HLL++ requires a power of two between 16 and 65536")
        if model_name in ("NCN", "NCNC"):
            if not 0 < params["decoder_lr"] < np.inf or not 0 < params.get("prob_scale", 1) < np.inf:
                raise ValueError("Invalid decoder_lr or prob_scale")
            if not np.isfinite(params.get("prob_offset", 0)):
                raise ValueError("Invalid prob_offset")
    return params
