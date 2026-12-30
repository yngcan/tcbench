from ..base import BaseMachineLearning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class LR(BaseMachineLearning):
    """LR predictor for first co-occurrence."""
    name = "LR"

    def build_classifier(self, params):
        params = {k: v for k, v in params.items() if k != 'pair_features'}
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
