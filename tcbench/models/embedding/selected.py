"""Train-only edge decoders on chronologically aligned, unsupervised representations."""
from hashlib import sha256
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..base import BaseEmbedding
from ..selection import ValidationChoice
from ...features.operators import combine_embeddings
from ...features.pair import pair_features


def signature(graph):
    # A year alone does not identify a snapshot. Include the ordered node codes and edge weights.
    a = graph.to_sparse(weighted=True)
    a.sort_indices()
    h = sha256(json.dumps((int(graph.year), list(graph.codes))).encode())
    for x in (a.indptr, a.indices, a.data.astype(np.float64)):
        h.update(x.tobytes())
    return h.digest()


def project(raw, codes, previous, normalize):
    if normalize:
        raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    if previous:
        shared = [i for i, c in enumerate(codes) if c in previous]
        if shared:
            target = np.stack([previous[codes[i]] for i in shared])
            u, _, vt = np.linalg.svd(raw[shared].T @ target, full_matrices=False)
            raw = raw @ (u @ vt)
    return raw


def trajectory(methods, graphs, cfg, key, cache, normalize):
    # Predicting an earlier graph always uses that graph's own basis, never a later anchor.
    records = []

    def embed(g, remember=False):
        fingerprint = signature(g)
        for _, sig, _, z in records:
            if sig == fingerprint:
                return z
        prior = [r for r in records if r[0] < g.year]
        previous = prior[-1][2] if prior else [{} for _ in methods]
        blocks, anchors = [], []
        for i, method in enumerate(methods):
            tag = (key, i, fingerprint)
            if cache is not None and tag in cache:
                raw = cache[tag]
            else:
                raw = np.array(method(g), dtype=float, copy=True)
                if raw.ndim != 2 or len(raw) != len(g.codes) or not np.isfinite(raw).all():
                    raise ValueError("Invalid node embedding")
                if cache is not None:
                    cache[tag] = raw
            part = project(raw, g.codes, previous[i], normalize)
            blocks.append(part)
            if remember:
                anchors.append(dict(zip(g.codes, part)))
        z = np.column_stack(blocks)
        if remember:
            records.append((g.year, fingerprint, anchors, z))
        return z
    matrices = [embed(g, True) for g in graphs]
    return matrices, embed


def augment(profile, g, pairs):
    return None if profile == "native" else pair_features(g, pairs, profile)


def design(z, pairs, op, extra):
    x = combine_embeddings(z, pairs, op)
    return x if extra is None else np.column_stack((x, extra))


def predict_batches(model, z, pairs, extra, op, size):
    out = []
    for i in range(0, len(pairs), size):
        k = slice(i, i+size)
        x = design(z, pairs[k], op, None if extra is None else extra[k])
        out.append(model.predict_proba(x)[:, 1])
    return np.concatenate(out)


class SelectedEmbedding(BaseEmbedding):
    """Operator selection is downstream of unsupervised learning, labels never enter the vectors."""
    neural = False
    normalize = True

    def variants(self, params):
        yield {}, params

    def _fit(self, train, validation, params):
        choice = ValidationChoice(self, validation, params)
        labels = np.concatenate([s.labels for s in train])
        samples = list(train)+([] if validation is None else [validation])
        profile = params["pair_features"]
        extra = [augment(profile, s.graph, s.pairs) for s in samples]
        size = params["predict_batch"]
        cache = getattr(self, "_snapshot_cache", None)
        index = 0
        for variant, cfg in self.variants(params):
            key = (self.name, json.dumps(cfg, sort_keys=True))
            matrices, embed = trajectory(self.vectorizers(
                cfg), [s.graph for s in samples], cfg, key, cache, self.normalize)
            for op in params["operators"]:
                index += 1
                candidate = dict(operator=op, **variant)
                x = np.vstack([design(z, s.pairs, op, e) for s, z, e in zip(train, matrices, extra)])
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=cfg["C"], max_iter=cfg["max_iter"], solver=cfg["solver"],
                    penalty=cfg["penalty"], random_state=cfg.get("seed", 0)))
                model.fit(x, labels)
                del x
                if validation is None:
                    selected = (model, embed, op)
                    break
                val = predict_batches(model, matrices[-1], validation.pairs, extra[-1], op, size)
                if choice.consider(index, val, candidate):
                    selected = (model, embed, op)
            if validation is None:
                break
        fitted, represent, operator = selected
        self.estimator_ = fitted
        self.operator_ = operator

        def predict(graph, pairs):
            z = represent(graph)
            return predict_batches(fitted, z, pairs, augment(profile, graph, pairs), operator, size)
        return predict, choice.finish(index, candidate, "candidate")
