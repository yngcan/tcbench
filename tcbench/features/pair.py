"""The 14 features used by the tabular model family."""
import numpy as np
from .structural import structural_features
from .node import numeric
from .taxonomy import same_prefix


def pair_features(graph, pairs):
    pairs = np.asarray(pairs)
    i, j = pairs.T
    cols = [structural_features(graph, pairs)]
    for v in numeric(graph):
        cols.extend([np.log1p(np.minimum(v[i], v[j])), np.log1p(np.maximum(v[i], v[j]))])
    cols.append(same_prefix(graph.codes, pairs))
    return np.column_stack(cols)


def training_data(train):
    return (np.vstack([pair_features(w.graph, w.pairs) for w in train]),
            np.concatenate([w.labels for w in train]))
