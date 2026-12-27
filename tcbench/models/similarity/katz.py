"""Katz scores with snapshot-specific damping below the convergence limit."""
import numpy as np
from scipy.linalg import solve
from ..base import BaseSimilarity
from ...utils.matrices import adjacency


class Katz(BaseSimilarity):
    name = "Katz"

    def _fit(self, train, validation, params):
        def score(graph, pairs):
            a = adjacency(graph)
            radius = np.linalg.eigvalsh(a)[-1]
            if radius <= 0:
                return np.zeros(len(pairs))
            beta = params["spectral_fraction"] / radius
            eye = np.eye(len(a))
            weights = solve(eye - beta*a, eye, assume_a="pos") - eye
            return weights[tuple(pairs.T)]
        return score, 0
