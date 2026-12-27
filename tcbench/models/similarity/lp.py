"""Local Path index for undirected graphs."""
from ..base import BaseSimilarity
from ...utils.matrices import adjacency


class LP(BaseSimilarity):
    name = "LP"

    def _fit(self, train, validation, params):
        def score(graph, pairs):
            a = adjacency(graph)
            two = a @ a
            matrix = two + params["epsilon"] * (two @ a)
            return matrix[tuple(pairs.T)]
        return score, 0
