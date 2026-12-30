"""Align snapshots in chronological order, then fit an edge classifier."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features.pair import pair_features


def align(graph, z, previous):
    z -= z.mean(0)
    z /= np.maximum(1e-10, np.linalg.norm(z, axis=1, keepdims=True))
    shared = [i for i, c in enumerate(graph.codes) if c in previous]
    if shared:
        target = np.array([previous[graph.codes[i]] for i in shared])
        u, _, vt = np.linalg.svd(z[shared].T @ target, full_matrices=False)
        z = z @ (u @ vt)
    return z


def encode(train, validation, options, methods):
    """Each order has an independent alignment. Never align backwards in time."""
    anchors = [{} for _ in methods]
    cache = {}

    def embed(graph, remember):
        outputs = []
        for i, method in enumerate(methods):
            z = align(graph, method(graph), anchors[i])
            if remember:
                anchors[i] = dict(zip(graph.codes, z))
            outputs.append(z)
        return np.column_stack(outputs)

    profile = options.get("pair_features", "native")

    def augment(graph, pairs, products):
        if profile == "native":
            return products
        return np.column_stack((products, pair_features(graph, pairs, profile)))

    x = []
    for w in train:
        z = embed(w.graph, True)
        i, j = w.pairs.T
        x.append(augment(w.graph, w.pairs, z[i]*z[j]))
    if validation is not None:
        # This graph may be used for chronological alignment, never its labels.
        cache["validation"] = embed(validation.graph, True)

    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=options["C"], max_iter=options["max_iter"], solver=options["solver"],
        penalty=options["penalty"]))
    model.fit(np.vstack(x), np.concatenate([w.labels for w in train]))

    def predict(graph, pairs):
        if validation is not None and graph is validation.graph:
            z = cache["validation"]
        else:
            z = embed(graph, False)
        extra = None if profile == "native" else pair_features(graph, pairs, profile)
        size = options["predict_batch"]
        scores = []
        for start in range(0, len(pairs), size):
            section = slice(start, start + size)
            i, j = pairs[section].T
            matrix = z[i]*z[j]
            if extra is not None:
                matrix = np.column_stack((matrix, extra[section]))
            scores.append(model.predict_proba(matrix)[:, 1])
        return np.concatenate(scores)

    return predict, 0
