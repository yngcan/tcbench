"""Normalize supervised and label-free input without altering the sampled pairs."""
import numpy as np
from .graph import Snapshot
from .samples import PairInput, Samples
from .converters import from_pyg


def inputs(X, pairs=None):
    if isinstance(X, Snapshot):
        if pairs is None:
            raise ValueError("A snapshot requires explicit candidate pairs.")
        return PairInput(X, pairs)
    if pairs is not None:
        raise ValueError("Do not pass pairs twice.")
    if hasattr(X, "edge_label_index"):
        X = from_pyg(X, labels=False)
    if not isinstance(X, PairInput):
        raise TypeError("Expected PairInput, Samples, PyG Data or a snapshot with pairs.")
    return X


def labeled(X, y=None):
    if isinstance(X, Snapshot) and isinstance(y, Samples):
        if X is not y.graph:
            raise ValueError("Use the graph that generated the samples.")
        return y
    if hasattr(X, "edge_label_index"):
        X = from_pyg(X, labels=y is None)
    if y is None and isinstance(X, Samples):
        return X
    if isinstance(X, PairInput) and y is not None:
        return Samples(X.graph, X.pairs, y, window=X.window)
    if isinstance(X, tuple) and len(X) == 2 and isinstance(X[0], PairInput):
        return labeled(X[0], X[1])
    raise TypeError("Supply Samples, labeled PyG data, or PairInput with y.")


def training_blocks(X, y, validation):
    if isinstance(X, (tuple, list)):
        if y is not None:
            raise ValueError("Supply labels within each chronological sample block.")
        blocks = tuple(labeled(block) for block in X)
    else:
        blocks = (labeled(X, y),)
    years = [b.graph.year for b in blocks]
    if not blocks or years != sorted(set(years)):
        raise ValueError("Supply at least one training block in strictly chronological order.")
    ordered = blocks if validation is None else blocks + (validation,)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.window is not None and previous.window[1] >= current.graph.year:
            raise ValueError("Training and validation label windows must not overlap.")
    if len(np.unique(np.concatenate([b.labels for b in blocks]))) < 2:
        raise ValueError("Training requires both classes.")
    if validation is not None:
        if len(np.unique(validation.labels)) != 2:
            raise ValueError("Validation requires both classes.")
        if validation.graph.year < years[-1]:
            raise ValueError("Validation cannot precede training.")
        if validation.graph.year == years[-1]:
            def keys(sample):
                codes = sample.graph.codes
                return {frozenset((codes[a], codes[b])) for a, b in sample.pairs}
            if keys(blocks[-1]) & keys(validation):
                raise ValueError("Training and validation pairs overlap.")
    return blocks
