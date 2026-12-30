"""Evaluate frozen scores without fitting a model or selecting a test threshold."""
import numpy as np

from .classification import _checked, _classification, _counts, _threshold, _vectors
from .ranking import _boundary, _score_groups, _tie_keys, _top_indices

PRIMARY_METRICS = ("f1", "ap", "roc_auc", "precision_at_10", "recall_at_10")


def _top_ten(y, z, rank):
    tied, expected = _boundary(y, z, rank[:10])
    return dict(top10_count=int(y[rank[:10]].sum()), tied10=tied,
                expected_top10_count=expected)


def evaluate_protocol(y_true, y_score, threshold=None, ties=None):
    """Report the five v0.5 metrics with explicit missing values and audit counts.

    Pass the threshold fixed on independent historical data, or omit it to
    suppress F1. Pass the frozen candidate keys for reproducible tie breaking.
    Omitted keys use input order. Do not use test labels to set the threshold.

    Official comparisons require both classes. Top-10 metrics require at least
    ten distinct candidates. Missing metrics are None and their reasons are
    recorded by field. The expected hit count integrates over the boundary
    tie group only and does not replace the observed count.
    """
    y, z = _vectors(y_true, y_score)
    n, positives = len(y), int(y.sum())
    keys = _tie_keys(ties, n, unique=True)
    threshold = _threshold(threshold)
    reasons = {}
    result = dict.fromkeys(PRIMARY_METRICS)
    result.update(n=n, positives=positives, threshold=threshold,
                  tp=None, fp=None, tn=None, fn=None,
                  precision=None, recall=None, accuracy=None,
                  top10_count=None, tied10=None, expected_top10_count=None,
                  missing_reasons=reasons)
    if positives == 0 or positives == n:
        reason = "no_positives" if positives == 0 else "no_negatives"
        reasons.update(dict.fromkeys(PRIMARY_METRICS, reason if n else "empty_candidates"))
        if threshold is not None:
            result.update(_counts(y, z, threshold, positives))
        return result

    ap, auc, ordered = _score_groups(y, z, positives)
    result.update(ap=ap, roc_auc=auc)
    if threshold is None:
        reasons["f1"] = "no_threshold"
    else:
        result.update(_classification(y, z, threshold, positives))

    if n < 10:
        reasons["precision_at_10"] = reasons["recall_at_10"] = "fewer_than_10_candidates"
    else:
        rank = _top_indices(z, keys, 10, ordered)
        result.update(_top_ten(y, z, rank))
        result["precision_at_10"] = result["top10_count"] / 10
        result["recall_at_10"] = result["top10_count"] / positives
    return result


def evaluate(y, z, threshold=None, ties=None, *, return_order=False):
    """Return v0.4 metrics and an optional array of up to 100 ranked indices.

    Top-k fractions here retain the min(k, n) convention. For official
    comparisons with missing-value reporting use evaluate_protocol instead.
    The legacy hits10 and hits50 rates compare positive scores with the
    corresponding negative order statistic, independently of tie keys.
    """
    y, z = _checked(y, z)
    n, positives = len(y), int(y.sum())
    keys = _tie_keys(ties, n)
    threshold = _threshold(threshold)
    ap, auc, ordered = _score_groups(y, z, positives)
    result = dict(n=n, pos=positives, ap=ap, auc=auc)
    if threshold is not None:
        result.update(_classification(y, z, threshold, positives))

    rank = _top_indices(z, keys, 100, ordered)
    result["tied100"] = int((z == z[rank[-1]]).sum())
    for k in (10, 50, 100):
        hits = int(y[rank[:k]].sum())
        result[f"top{k}"] = hits
        result[f"p{k}"] = hits / min(k, n)
        result[f"r{k}"] = hits / positives

    negatives = z[y == 0]
    sizes = [k for k in (10, 50) if k <= len(negatives)]
    if sizes:
        negatives.partition([-k for k in sizes])
    for k in (10, 50):
        result[f"hits{k}"] = float((z[y == 1] > negatives[-k]).mean()) if k in sizes else None
    result.update(_top_ten(y, z, rank))
    return (result, rank) if return_order else result
