from ..base import BaseSimilarity
from ...features import neighborhood


def score(graph, pairs):
    return neighborhood(graph, pairs)[2]


class RA(BaseSimilarity):
    """RA predictor for first co-occurrence."""
    name = "RA"

    def _fit(self, train, validation, params):
        return score, 0
