from ..base import BaseSimilarity
from ...features import degrees


def score(graph, pairs):
    i, j = pairs.T
    d = degrees(graph)
    return d[i] * d[j]


class PA(BaseSimilarity):
    """PA predictor for first co-occurrence."""
    name = "PA"

    def _fit(self, train, validation, params):
        return score, 0
