"""Standalone ranking metrics."""
import numpy as np
from .classification import _checked
from .evaluation import evaluate


def roc_auc(y_true, y_score):
    return evaluate(y_true, y_score)["auc"]


def average_precision(y_true, y_score):
    return evaluate(y_true, y_score)["ap"]


def hits_at_k(y_true, y_score, k):
    y, z = _checked(y_true, y_score)
    if k <= 0:
        raise ValueError("k must be positive.")
    return int(y[np.argsort(-z, kind="stable")[:k]].sum())


def precision_at_k(y_true, y_score, k):
    return hits_at_k(y_true, y_score, k)/min(k, len(y_true))


def recall_at_k(y_true, y_score, k):
    return hits_at_k(y_true, y_score, k)/sum(y_true)
