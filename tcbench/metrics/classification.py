"""Validation-only threshold selection."""
import numpy as np
from sklearn.metrics import precision_recall_curve


def _checked(y, z):
    y = np.asarray(y)
    z = np.asarray(z, dtype=float)
    if y.shape != z.shape or y.ndim != 1 or not np.isfinite(z).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected equal-length vectors, finite scores and both classes.")
    return y, z


def cutoff(y, z):
    """Choose the highest threshold among the validation F1 maxima."""
    y, z = _checked(y, z)
    a, b, t = precision_recall_curve(y, z)
    f = 2*a[:-1]*b[:-1]/np.maximum(a[:-1]+b[:-1], 1e-15)
    ix = np.flatnonzero(f == f.max())[-1]
    return float(t[ix]), float(f[ix])


def find_threshold(y_true, y_score):
    return cutoff(y_true, y_score)[0]
