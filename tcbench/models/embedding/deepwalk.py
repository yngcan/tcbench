"""Unbiased walks with hierarchical Softmax Skip-gram."""
from .selected import SelectedEmbedding
from ...nn.walks import skipgram


class DeepWalk(SelectedEmbedding):
    name = "DeepWalk"

    def vectorizers(self, params):
        return [lambda g: skipgram(g, params, 1., 1., hs=True)]
