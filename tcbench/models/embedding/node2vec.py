"""Biased second-order walks with negative sampling and an external validation grid."""
from .selected import SelectedEmbedding
from ...nn.walks import skipgram


class Node2Vec(SelectedEmbedding):
    name = "node2vec"

    def variants(self, params):
        for factor in params["q_multipliers"]:
            q = float(params["q"]*factor)
            yield dict(p=params["p"], q=q), dict(params, q=q)

    def vectorizers(self, params):
        return [lambda g: skipgram(g, params, params["p"], params["q"], hs=False)]
