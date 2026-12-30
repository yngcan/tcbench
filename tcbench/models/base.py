"""Reusable training policies. Each algorithm supplies its own scoring or encoder logic."""
from ..base import BasePredictor


class BaseSimilarity(BasePredictor):
    """History-only scorers also support direct ranking without supervised fitting."""
    requires_fit = False


class BaseMachineLearning(BasePredictor):
    """Fit a tabular classifier on shared structural, numeric and CPC attributes."""
    probabilistic = True

    def _fit(self, train, validation, params):
        from ..features import training_data, pair_features

        options = params.copy()
        profile = options.pop("pair_features")
        if profile == "native":
            profile = "standard14"
        model = self.build_classifier(options)
        model.fit(*training_data(train, profile))
        self.estimator_ = model

        def predict(graph, pairs):
            x = pair_features(graph, pairs, profile)
            if hasattr(model, "predict_proba"):
                return model.predict_proba(x)[:, 1]
            return model.decision_function(x)

        return predict, 0


class BaseEmbedding(BasePredictor):
    """Align chronological embeddings and train a common edge classifier."""
    probabilistic = True
    neural = True

    def _fit(self, train, validation, params):
        from ..nn.embedding import encode
        methods = self.vectorizers(params)
        cache = getattr(self, "_snapshot_cache", None)
        if cache is not None:
            # Scoped to one immutable dataset and one fixed embedding configuration.
            def cached(index, method):
                def compute(graph):
                    key = (index, graph.year)
                    if key not in cache:
                        cache[key] = method(graph)
                    return cache[key].copy()  # alignment centers each embedding in place
                return compute
            methods = [cached(i, method) for i, method in enumerate(methods)]
        return encode(train, validation, params, methods)


class BaseGNN(BasePredictor):
    """PyG encoders trained on a chronological collection of snapshots."""
    neural = True
    joint_loss = False
    augment = None

    def _fit(self, train, validation, params):
        from ..nn.encoder import train_encoder
        return train_encoder(train, validation, params, self.build_encoder,
                             joint_loss=self.joint_loss, augment=self.augment, estimator=self)


class BaseGraphTransformer(BaseGNN):
    """Add snapshot-specific positional or structural encodings before the attention layers."""
    joint_loss = True

    @staticmethod
    def augment(x, edges, cfg):
        from ..nn.gps import augment
        return augment(x, edges, cfg)


class BaseAutoEncoder(BasePredictor):
    """Reconstruct the supplied temporal targets without implicit resampling."""
    neural = True
    variational = False

    def _fit(self, train, validation, params):
        from ..nn.autoencoder import train_autoencoder
        return train_autoencoder(train, validation, params, self.build_encoder,
                                 variational=self.variational, estimator=self)


class BaseSubgraph(BasePredictor):
    """Use deterministic neural execution and algorithm-specific structural preprocessing."""
    neural = True
