from ..base import BaseMachineLearning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MLP(BaseMachineLearning):
    """MLP predictor for first co-occurrence."""
    name = "MLP"

    def build_classifier(self, params):
        return make_pipeline(StandardScaler(), MLPClassifier(**params))
