from ..base import BaseSimilarity
from ...features import neighborhood


def score(graph, pairs):
    return neighborhood(graph, pairs)[0]


class CN(BaseSimilarity):
    """CN predictor for first co-occurrence."""
    name = "CN"

    def _fit(self, train, validation, params):
        return score, 0
