"""Common holdout protocol for the six estimators introduced in 0.82."""
from copy import deepcopy
import numpy as np
from sklearn.metrics import average_precision_score


class ValidationChoice:
    """Maximize a predeclared validation metric. Equal values retain the first candidate."""

    def __init__(self, estimator, validation, options):
        self.est = estimator
        self.metric = options["selection"]
        self.patience = options.get("patience")
        self.labels = None if validation is None else validation.labels
        self.index = 0
        self.best = None
        self.item = None
        self.history = []
        self.k = {"ap": None, "hits20": 20, "hits50": 50}[self.metric]
        if self.labels is not None and self.k and np.sum(self.labels == 0) < self.k:
            raise ValueError(f"{self.metric} requires at least {self.k} validation negatives")

    def consider(self, index, scores, candidate):
        if self.labels is None:
            raise ValueError("No validation labels were supplied")
        z = np.asarray(scores, dtype=float)
        if z.shape != self.labels.shape or not np.isfinite(z).all():
            raise ValueError("Invalid validation scores")
        item = dict(epoch=int(index), candidate=deepcopy(candidate),
                    ap=float(average_precision_score(self.labels, z)))
        if self.k:
            neg = z[self.labels == 0]
            bar = np.partition(neg, -self.k)[-self.k]
            item[self.metric] = float(np.mean(z[self.labels == 1] > bar))
        self.history.append(item)
        if self.best is None or item[self.metric] > self.best:
            self.index, self.item, self.best = int(index), item["candidate"], item[self.metric]
            return True
        return False

    def stop(self, index):
        return self.best is not None and self.patience is not None and index-self.index >= self.patience

    def finish(self, fallback, params, kind="epoch"):
        if self.labels is not None and self.best is None:
            raise RuntimeError("No validation candidate was evaluated")
        self.est.selection_ = self.metric if self.labels is not None else "fixed"
        self.est.selection_unit_ = kind
        self.est.best_validation_score_ = self.best
        self.est.best_candidate_ = deepcopy(self.item if self.best is not None else params)
        self.est.history_ = self.history
        return self.index if self.best is not None else int(fallback)
