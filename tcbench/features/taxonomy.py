"""CPC section, class and subclass features."""
import numpy as np


def cpc_features(codes, vocabulary=None):
    """Return section, class and subclass indicators plus the fitted vocabulary."""
    rows = [[c[:j] for j in (1, 3, 4)] for c in codes]
    keys = sorted({k for row in rows for k in row}) if vocabulary is None else list(vocabulary)
    idx = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(rows), len(keys)), dtype=np.float32)
    for i, row in enumerate(rows):
        for k in row:
            if k in idx:
                out[i, idx[k]] = 1
    return out, keys


def same_prefix(codes, pairs):
    i, j = pairs.T
    cols = []
    for length in (1, 3, 4):
        prefix = np.array([c[:length] for c in codes])
        cols.append(prefix[i] == prefix[j])
    return np.column_stack(cols)
