from ..base import BaseMachineLearning
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class SVM(BaseMachineLearning):
    """SVM predictor for first co-occurrence."""
    name = "SVM"

    probabilistic = False

    def build_classifier(self, params):
        params = {k: v for k, v in params.items() if k != 'pair_features'}
        return make_pipeline(StandardScaler(), LinearSVC(**params))
