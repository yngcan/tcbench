"""Continuous rank metrics and shared top-k ordering for undirected pairs."""
from numbers import Integral

import numpy as np

from .classification import _checked


def _score_groups(y, z, positives):
    """Compute AP and ROC-AUC by score group, without breaking score ties."""
    ordered = np.sort(z)
    values, counts = np.unique(z[y == 1], return_counts=True)
    left = np.searchsorted(ordered, values)
    right = np.searchsorted(ordered, values, "right")
    at_or_above = np.cumsum(counts[::-1])[::-1]
    ap = float(np.dot(counts, at_or_above / (len(y) - left)) / positives)
    wins = left - (positives - at_or_above) + (right - left - counts) / 2
    auc = float(np.dot(counts, wins) / (positives * (len(y) - positives)))
    return ap, auc, ordered


def roc_auc(y_true, y_score):
    """Area under the ROC curve, with half credit for tied scores."""
    y, z = _checked(y_true, y_score)
    return _score_groups(y, z, int(y.sum()))[1]


def average_precision(y_true, y_score):
    """Non-interpolated average precision, grouped by distinct score."""
    y, z = _checked(y_true, y_score)
    return _score_groups(y, z, int(y.sum()))[0]


def _tie_keys(ties, n, *, unique=False):
    if ties is None:
        return None
    keys = np.asarray(ties)
    if keys.shape != (n,):
        raise ValueError("Tie keys must align with candidates.")
    if keys.dtype.kind not in "biufUS" or (keys.dtype.kind == "f" and not np.isfinite(keys).all()):
        raise ValueError("Tie keys must be finite real numbers or strings.")
    if unique and n:
        # Official whole-pool keys are a permutation. Subsets inherit sparse keys.
        if keys.dtype.kind in "iu" and keys.min() >= 0 and keys.max() < 4 * n:
            distinct = np.count_nonzero(np.bincount(keys.astype(np.intp, copy=False)))
        else:
            distinct = len(np.unique(keys))
        if distinct != n:
            raise ValueError("Use a distinct frozen tie key for every candidate.")
    return keys


def _top_indices(z, keys, k, ordered=None):
    """Rank descending by score, then ascending by key or original row index."""
    if not isinstance(k, Integral) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")
    k = min(int(k), len(z))
    if k == len(z):
        indices = np.arange(k)
    else:
        limit = ordered[-k] if ordered is not None else np.partition(z, -k)[-k]
        indices = np.flatnonzero(z >= limit)
    secondary = indices if keys is None else keys[indices]
    return indices[np.lexsort((secondary, -z[indices]))[:k]]


def _boundary(y, z, top):
    """Count the boundary group and average hits under uniform tie breaking."""
    limit = z[top[-1]]
    tied = z == limit
    size = int(tied.sum())
    above = top[z[top] > limit]
    slots = len(top) - len(above)
    expected = int(y[above].sum()) + slots * int(y[tied].sum()) / size
    return size, expected


def top_k_count(y_true, y_score, k, ties=None):
    """Number of positives in the first min(k, n) rows of the shared ranking."""
    y, z = _checked(y_true, y_score)
    indices = _top_indices(z, _tie_keys(ties, len(y)), k)
    return int(y[indices].sum())


def hits_at_k(y_true, y_score, k, ties=None):
    """Legacy alias for top_k_count. The evaluate hits10 field is a rate."""
    return top_k_count(y_true, y_score, k, ties)


def precision_at_k(y_true, y_score, k, ties=None):
    """Fraction of selected candidates that are positive, up to k candidates."""
    count = top_k_count(y_true, y_score, k, ties)
    return count / min(int(k), len(y_true))


def recall_at_k(y_true, y_score, k, ties=None):
    """Fraction of all positives appearing among the first k candidates."""
    count = top_k_count(y_true, y_score, k, ties)
    return count / int(np.asarray(y_true).sum())
