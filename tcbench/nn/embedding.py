"""Align snapshots in chronological order, then fit an edge classifier."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..utils import array_batches as batch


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

    x = []
    for w in train:
        z = embed(w.graph, True)
        i, j = w.pairs.T
        x.append(z[i]*z[j])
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
        return batch(lambda p: model.predict_proba(z[p[:, 0]]*z[p[:, 1]])[:, 1],
                     pairs, options["predict_batch"])

    return predict, 0
