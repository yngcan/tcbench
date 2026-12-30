"""Binary input checks, threshold selection and classification counts."""
import numpy as np


def _vectors(y, z):
    """Check the raw input separately from the availability of both classes."""
    y = np.asarray(y)
    z = np.asarray(z, dtype=float)
    if y.shape != z.shape or y.ndim != 1:
        raise ValueError("Labels and scores must be equal-length vectors.")
    if y.dtype.kind not in "biuf" or not ((y == 0) | (y == 1)).all():
        raise ValueError("Labels must be binary.")
    if not np.isfinite(z).all():
        raise ValueError("Scores must be finite.")
    return y, z


def _checked(y, z):
    y, z = _vectors(y, z)
    if not (y == 0).any() or not (y == 1).any():
        raise ValueError("Expected both classes.")
    return y, z


def _threshold(value):
    if value is None:
        return None
    if not np.isscalar(value) or not np.isrealobj(value):
        raise ValueError("The threshold must be a finite real scalar.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("The threshold must be a finite real scalar.")
    return value


def _counts(y, z, threshold, positives):
    predicted = z >= threshold
    tp = int(np.count_nonzero(predicted & (y == 1)))
    fp = int(predicted.sum()) - tp
    return dict(tp=tp, fp=fp, tn=len(y) - positives - fp, fn=positives - tp)


def _classification(y, z, threshold, positives):
    counts = _counts(y, z, threshold, positives)
    tp, fp = counts["tp"], counts["fp"]
    return dict(threshold=threshold, **counts, f1=2 * tp / (positives + tp + fp),
                precision=tp / max(1, tp + fp), recall=tp / positives,
                accuracy=(tp + counts["tn"]) / len(y))


def cutoff(y, z):
    """Choose the highest threshold among the validation F1 maxima."""
    y, z = _checked(y, z)
    # Only whole groups of equal scores are legal thresholds. F1 is
    # 2 * cumulative positives / (all positives + selected count).
    order = np.argsort(-z, kind="stable")
    scores = z[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    denominators = ends + 1 + int(tp[-1])

    # Division of exact integer counts preserves order up to rounded ties.
    # Break those ties with Python integers (no overflowing cross-products).
    # Descending score order keeps the higher threshold on an exact tie.
    ratios = tp / denominators
    contenders = np.flatnonzero(ratios == ratios.max())
    best = contenders[0]
    for i in contenders[1:]:
        if int(tp[i])*int(denominators[best]) > int(tp[best])*int(denominators[i]):
            best = i
    return float(scores[ends[best]]), 2*int(tp[best]) / int(denominators[best])


def find_threshold(y_true, y_score):
    """Select the positive decision threshold from a validation window."""
    return cutoff(y_true, y_score)[0]
