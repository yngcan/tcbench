"""Symmetric pair inputs. All features are computed from a single historical snapshot."""
from types import MappingProxyType

import numpy as np
from .structural import structural_features
from .node import numeric
from .taxonomy import same_prefix


STRUCTURAL = ("cn", "aa", "ra", "jaccard", "pa")
NUMERIC = ("degree_min", "degree_max", "strength_min", "strength_max",
           "active_years_min", "active_years_max")
TAXONOMY = ("same_section", "same_class", "same_subclass")
COSINE = ("abstract_cosine",)
STANDARD = STRUCTURAL + NUMERIC + TAXONOMY
PAIR_PROFILES = MappingProxyType({
    "structural5": STRUCTURAL,
    "numeric6": NUMERIC,
    "taxonomy3": TAXONOMY,
    "attributes9": NUMERIC + TAXONOMY,
    "standard14": STANDARD,
    "semantic15": STANDARD + COSINE,
    "semantic1": COSINE,
})


def pair_feature_names(profile="standard14"):
    """Return column names in the exact design-matrix order."""
    if not isinstance(profile, str) or profile not in PAIR_PROFILES:
        raise ValueError(f"Unknown explicit pair profile {profile!r}. Choose from {tuple(PAIR_PROFILES)}.")
    return PAIR_PROFILES[profile]


def pair_features(graph, pairs, profile="standard14"):
    """Compute explicit pair columns, without learning any cross-window transform."""
    names = pair_feature_names(profile)
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu" or
            (pairs.size and (pairs.min() < 0 or pairs.max() >= len(graph.codes)))):
        raise ValueError("Expected local integer node indices of shape (n, 2).")
    i, j = pairs.T
    if np.any(i == j):
        raise ValueError("Self pairs are not valid technical pairs.")
    cols = []
    if STRUCTURAL[0] in names:
        cols.append(structural_features(graph, pairs))
    if NUMERIC[0] in names:
        for v in numeric(graph):
            cols.extend([np.log1p(np.minimum(v[i], v[j])), np.log1p(np.maximum(v[i], v[j]))])
    if TAXONOMY[0] in names:
        cols.append(same_prefix(graph.codes, pairs))
    if COSINE[0] in names:
        from .semantic import get_abstracts, pair_cosine
        cols.append(pair_cosine(get_abstracts(graph), pairs))
    return np.column_stack(cols).astype(float, copy=False)


def training_data(train, profile="standard14"):
    """Stack already selected chronological training samples. Never resample here."""
    return (np.vstack([pair_features(w.graph, w.pairs, profile) for w in train]),
            np.concatenate([w.labels for w in train]))
