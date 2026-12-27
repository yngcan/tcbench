"""Biased walks with configurable return and exploration weights with skip-gram and LR."""
from ..base import BaseEmbedding
from ...nn.walks import skipgram


class Node2Vec(BaseEmbedding):
    """node2vec predictor for first co-occurrence."""
    name = "node2vec"

    def vectorizers(self, params):
        def vectors(graph):
            return skipgram(graph, params, params["p"], params["q"])

        return [vectors]
