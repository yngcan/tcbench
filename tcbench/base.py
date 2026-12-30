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
from .registry import get_model, GROUPS
from .features.pair import pair_feature_names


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

    @property
    def fusion(self):
        """Canonical name of this preset, or 'custom' for independent feature options."""
        from .features.fusion import FUSIONS
        settings = (getattr(self, 'pair_features', 'native'), getattr(self, 'node_text', False))
        return next((k for k, v in FUSIONS.items() if settings == v), 'custom')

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
        from .features.fusion import expand_preset
        params = expand_preset(self.name, params)
        if params.get("node_text") is False:
            params.setdefault("node_dim", 384)
            params.setdefault("node_fusion", "concat")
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

    def _input_info(self, graph):
        family = GROUPS.get(self.name)
        profile = getattr(self, "pair_features", "native")
        if profile == "native" and family == "machine_learning":
            profile = "standard14"
        names = () if profile == "native" else pair_feature_names(profile)
        extra = getattr(graph, "node_attributes", None)
        columns = 0 if extra is None else extra.shape[1]
        if columns and "node_text" not in self._keys:
            raise ValueError(f"{self.name} cannot consume external node attributes.")
        text = getattr(self, "node_text", False)
        if text and columns:
            raise ValueError("Choose node_text or external attributes to avoid appending text twice.")
        return dict(pair_features=profile, pair_columns=names, node_text=text,
                    text_width=self.node_dim if text else 0, external_width=columns,
                    node_fusion=self.node_fusion if text else None,
                    node_reduction=("pca_l2" if self.node_dim < 384 else "identity") if text else None,
                    adapted_width=(self.node_dim if self.node_fusion == "concat" else
                                   self.projection_dim) if text else 0,
                    text_dataset=graph.dataset_name if text or "abstract_cosine" in names else None)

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
            self.input_spec_ = self._input_info(train[0].graph)
            for block in train:
                if self._input_info(block.graph) != self.input_spec_:
                    raise ValueError("Inconsistent node attributes or text datasets across training windows.")
            if valid is not None and self._input_info(valid.graph) != self.input_spec_:
                raise ValueError("Validation inputs do not match the fitted feature configuration.")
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
        info = self._input_info(data.graph)
        if hasattr(self, "input_spec_") and self.input_spec_ != info:
            raise ValueError("Prediction inputs do not match the fitted feature configuration.")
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
