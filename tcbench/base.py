"""Shared scikit-learn-style interface for temporal pair classification."""
from abc import ABC, abstractmethod
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from .config import update_config
from .data.validation import inputs, labeled, training_blocks
from .metrics import average_precision, cutoff
from .registry import get_model


class BasePredictor(ClassifierMixin, BaseEstimator, ABC):
    """Subclasses implement only _fit and supply their registered name."""
    name = None
    neural = False
    requires_fit = True
    probabilistic = False

    def __init__(self, config=None, **params):
        settings = update_config(self.name, config, **params)
        self._keys = tuple(settings)
        for key, value in settings.items():
            setattr(self, key, value)

    def get_params(self, deep=True):
        settings = {key: getattr(self, key) for key in self._keys}
        return deepcopy(settings) if deep else settings

    def set_params(self, **params):
        if not params:
            return self
        if self.name == "SEAL":
            for alias, key in {"num_hops": "hops", "hidden_channels": "width",
                               "learning_rate": "lr"}.items():
                if alias in params:
                    if key in params:
                        raise ValueError(f"Do not specify both {alias} and {key}")
                    params[key] = params.pop(alias)
        settings = update_config(self.name, **(self.get_params() | params))
        self._reset()
        for key, value in settings.items():
            setattr(self, key, value)
        return self

    def _reset(self):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "scorer_")

    def _context(self):
        if self.neural:
            from .nn.neural import deterministic
            return deterministic()
        return nullcontext()

    @abstractmethod
    def _fit(self, train, validation, params):
        """Return a callable (snapshot, pairs) -> scores and the selected epoch."""
        raise NotImplementedError

    def fit(self, X=None, y=None, *, validation_data=None, val_data=None, train_data=None):
        """Fit without accessing test labels. Lock the decision threshold before prediction."""
        if train_data is not None:
            if X is not None:
                raise ValueError("Pass only one training set.")
            X = train_data
        if validation_data is not None and val_data is not None:
            raise ValueError("Pass only one validation set.")
        valid = validation_data if validation_data is not None else val_data
        valid = None if valid is None else labeled(valid)
        train = training_blocks(X, y, valid)
        self._reset()
        params = update_config(self.name, **self.get_params())
        try:
            with self._context():
                self.scorer_, self.epoch_ = self._fit(train, valid, params)
            self.classes_ = np.array([0, 1])
            if valid is not None:
                self.validation_scores_ = self.decision_function(valid)
                self.threshold_, self.validation_f1_ = cutoff(
                    valid.labels, self.validation_scores_)
                self.threshold_source_ = "validation"
            else:
                # A deterministic fallback makes predict usable without a holdout.
                scores = np.concatenate([self.decision_function(s) for s in train])
                labels = np.concatenate([s.labels for s in train])
                self.threshold_, _ = cutoff(labels, scores)
                self.threshold_source_ = "training"
        except Exception:
            self._reset()
            raise
        return self

    def decision_function(self, X, pairs=None):
        """Continuous ranking scores. No data splitting or resampling occurs here."""
        data = inputs(X, pairs)
        if not self.__sklearn_is_fitted__() and not self.requires_fit:
            scorer, _ = self._fit((), None, self.get_params())
        else:
            check_is_fitted(self)
            scorer = self.scorer_
        with self._context():
            scores = np.asarray(scorer(data.graph, data.pairs), dtype=float)
        if scores.shape != (len(data),) or not np.isfinite(scores).all():
            raise ValueError("Invalid or misaligned scores.")
        return scores

    def predict(self, X, pairs=None, *, threshold=None):
        """Return integer class labels for every input form."""
        if threshold is None:
            check_is_fitted(self, attributes=["threshold_"])
            threshold = self.threshold_
        if not np.isscalar(threshold) or not np.isfinite(threshold):
            raise ValueError("A finite classification threshold is required.")
        return (self.decision_function(X, pairs) >= threshold).astype(np.int8)

    predict_labels = predict

    @available_if(lambda self: self.probabilistic)
    def predict_proba(self, X, pairs=None):
        """Return the native classifier probabilities in class order [0, 1]."""
        p = self.decision_function(X, pairs)
        return np.column_stack((1-p, p))

    def score(self, X, y=None):
        """Non-interpolated average precision on the supplied pairs."""
        data = labeled(X, y)
        return average_precision(data.labels, self.decision_function(data))

    def save(self, path):
        """Persist a fitted estimator for a trusted, matching Python environment."""
        from .persistence import save
        check_is_fitted(self)
        save(self, path)

    @classmethod
    def load(cls, path):
        from .persistence import load
        model = load(path)
        if not isinstance(model, cls):
            raise TypeError("Model type differs from the requested estimator.")
        return model


def fit(name, train, *, validation=None, config=None, **params):
    return get_model(name, config=config, **params).fit(train, validation_data=validation)


Estimator = BasePredictor
