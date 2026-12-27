from ..base import BaseMachineLearning
from sklearn.ensemble import RandomForestClassifier


class RF(BaseMachineLearning):
    """RF predictor for first co-occurrence."""
    name = "RF"

    def build_classifier(self, params):
        return RandomForestClassifier(**params)
