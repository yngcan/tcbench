from ..base import BaseSimilarity
import numpy as np
from ...features import neighborhood


class AA(BaseSimilarity):
    """AA predictor for first co-occurrence."""
    name = "AA"

    def _fit(self, train, validation, params):
        def score(graph, pairs):
            aa = neighborhood(graph, pairs)[1]
            # Preserve the published tie convention after the log1p feature transform.
            return np.expm1(np.log1p(aa)).round(params["decimals"])

        return score, 0
