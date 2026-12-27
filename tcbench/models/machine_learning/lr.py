from ..base import BaseMachineLearning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class LR(BaseMachineLearning):
    """LR predictor for first co-occurrence."""
    name = "LR"

    def build_classifier(self, params):
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
