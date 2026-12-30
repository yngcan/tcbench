from ..base import BaseMachineLearning
from sklearn.ensemble import RandomForestClassifier


class RF(BaseMachineLearning):
    """RF predictor for first co-occurrence."""
    name = "RF"

    def build_classifier(self, params):
        params = {k: v for k, v in params.items() if k != 'pair_features'}
        return RandomForestClassifier(**params)
