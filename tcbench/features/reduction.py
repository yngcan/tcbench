"""Train-only PCA shared across historical snapshots of one training fold."""
import numpy as np
from sklearn.decomposition import PCA
from .fusion import node_inputs

DIMENSIONS = (32, 64, 128, 384)
MECHANISMS = ("concat", "projection", "gated")


class TextReducer:
    """The original 384-dimensional embeddings bypass PCA."""

    def __init__(self, train, cfg):
        self.enabled = bool(cfg.get("node_text"))
        self.dim = cfg.get("node_dim", 384)
        self.pca = None
        if self.enabled and self.dim < 384:
            rows = np.concatenate([node_inputs(b.graph, cfg) for b in train], axis=0)
            if len(rows) <= self.dim:
                raise ValueError("PCA requires more training node rows than the requested width.")
            self.pca = PCA(n_components=self.dim, svd_solver="full", whiten=False)
            self.pca.fit(rows.astype(np.float64))

    def __call__(self, graph):
        x = node_inputs(graph, {"node_text": self.enabled})
        if self.pca is None:
            return x
        z = self.pca.transform(x.astype(np.float64))
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        return (z / np.where(norms > 0, norms, 1.)).astype(np.float32)

