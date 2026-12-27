"""Rank metrics and optional thresholded classification."""
import numpy as np
from .classification import _checked


def evaluate(y, z, threshold=None, ties=None, *, return_order=False):
    """Return ranking metrics and top indices. Classification needs a supplied threshold."""
    cut = threshold
    y, z = _checked(y, z)
    ties = np.arange(len(y)) if ties is None else np.asarray(ties)
    if ties.shape != y.shape:
        raise ValueError("Tie keys must align with candidates.")
    n = len(y)
    p = int(y.sum())
    # Count all examples and positives at each distinct positive score.
    a = np.sort(z)
    v, c = np.unique(z[y == 1], return_counts=True)
    l = np.searchsorted(a, v)
    r = np.searchsorted(a, v, 'right')
    hi = np.cumsum(c[::-1])[::-1]
    ap = float(np.dot(c, hi/(n-l))/p)
    auc = float(np.dot(c, l-(p-hi)+(r-l-c)/2)/(p*(n-p)))
    d = dict(n=n, pos=p, ap=ap, auc=auc)
    if cut is not None:
        tp = int((z[y == 1] >= cut).sum())
        fp = int((z >= cut).sum())-tp
        d.update(threshold=float(cut), tp=tp, fp=fp, tn=n-p-fp, fn=p-tp,
                 f1=2*tp/(p+tp+fp), precision=tp/max(1, tp+fp), recall=tp/p, accuracy=(tp+n-p-fp)/n)
    limit = a[-min(n, 100)]
    ii = np.flatnonzero(z >= limit)
    rank = ii[np.lexsort((ties[ii], -z[ii]))[:100]]
    d['tied100'] = int((z == limit).sum())
    for k in (10, 50, 100):
        hits = int(y[rank[:k]].sum())
        d['top'+str(k)] = hits
        d['p'+str(k)] = hits/min(k, n)
        d['r'+str(k)] = hits/p
    neg = z[y == 0]
    for k in (10, 50):
        d['hits'+str(k)] = float((z[y == 1] > np.partition(neg, -k)
                                  [-k]).mean()) if len(neg) >= k else None
    return (d, rank) if return_order else d
