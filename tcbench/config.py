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
    for key in ("width", "batch_size", "epochs", "predict_batch", "walks_per_node", "dim",
                "minhash", "hll_registers", "hll_max_rank", "dim_per_order", "negatives",
                "sort_k", "head_width", "drnl_bins", "hash_dim", "hops", "context_size", "window", "negative_samples",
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
    if model_name in ("GraphGPS", "GT"):
        if params["width"] % params["heads"] or params["rw_steps"] < 2:
            raise ValueError("Width must be divisible by heads and rw_steps must be at least 2.")
    if model_name == "ELPH" and params["hops"] != 2:
        raise ValueError("The eight ELPH structural features require two hops.")
    return params
