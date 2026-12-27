"""Symmetric random walk with restart."""
import numpy as np
from scipy.linalg import solve
from ..base import BaseSimilarity
from ...utils.matrices import adjacency, transition


class RWR(BaseSimilarity):
    name = "RWR"

    def _fit(self, train, validation, params):
        def score(graph, pairs):
            p = transition(adjacency(graph))
            restart = params["restart"]
            eye = np.eye(len(p))
            prob = solve(eye-(1-restart)*p, restart*eye)
            a, b = pairs.T
            return (prob[a, b] + prob[b, a]) / 2
        return score, 0
