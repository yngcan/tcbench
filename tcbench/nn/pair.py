"""Shared, train-only scaling and explicit pair inputs to neural readouts."""
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from ..features import pair_features


class PairTransform:
    """No pair branch in native mode. Fit other profiles on training windows only."""

    def __init__(self, train, cfg):
        self.profile = cfg.get("pair_features", "native")
        self.scaler = None
        if self.profile != "native":
            matrix = np.vstack([pair_features(b.graph, b.pairs, self.profile) for b in train])
            self.scaler = StandardScaler().fit(matrix)

    def attach(self, net, head):
        # Preserve all native initial weights and the global RNG state.
        if self.scaler is not None:
            net.pair_weight = nn.Parameter(torch.zeros(head[0].out_features,
                                                       self.scaler.n_features_in_))

    def __call__(self, graph, pairs):
        if self.scaler is None:
            return None
        values = self.scaler.transform(pair_features(graph, pairs, self.profile))
        return torch.from_numpy(np.asarray(values, dtype=np.float32, order="C"))

    def batches(self, graph, pairs, size, predict):
        """Compute graph statistics once and preserve row order during neural batching."""
        matrix = self(graph, pairs)
        scores = []
        for start in range(0, len(pairs), size):
            group = slice(start, start + size)
            explicit = matrix[group] if matrix is not None else None
            scores.append(predict(pairs[group], explicit).sigmoid().numpy())
        return np.concatenate(scores)


def readout(net, head, representation, explicit):
    """Concatenate via two additive linear terms before the first activation."""
    if explicit is None:
        if hasattr(net, "pair_weight"):
            raise ValueError("This readout requires the fitted pair profile.")
        return head(representation).flatten()
    hidden = head[0](representation) + F.linear(explicit, net.pair_weight)
    for layer in list(head.children())[1:]:
        hidden = layer(hidden)
    return hidden.flatten()
