from ..base import BaseSimilarity
import numpy as np
from ...features import degrees, neighborhood


def score(graph, pairs):
    cn = neighborhood(graph, pairs)[0]
    d = degrees(graph)
    i, j = pairs.T
    union = d[i] + d[j] - cn
    return np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)


class Jaccard(BaseSimilarity):
    """Jaccard predictor for first co-occurrence."""
    name = "Jaccard"

    def _fit(self, train, validation, params):
        return score, 0
