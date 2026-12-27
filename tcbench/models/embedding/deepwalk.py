"""Unbiased walks with skip-gram and LR."""
from ..base import BaseEmbedding
from ...nn.walks import skipgram


class DeepWalk(BaseEmbedding):
    """DeepWalk predictor for first co-occurrence."""
    name = "DeepWalk"

    def vectorizers(self, params):
        def vectors(graph):
            return skipgram(graph, params, 1.0, 1.0)

        return [vectors]
