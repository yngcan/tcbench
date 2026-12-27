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

        model = self.build_classifier(params)
        model.fit(*training_data(train))
        self.estimator_ = model

        def predict(graph, pairs):
            x = pair_features(graph, pairs)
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
        return encode(train, validation, params, self.vectorizers(params))


class BaseGNN(BasePredictor):
    """PyG encoders trained on a chronological collection of snapshots."""
    neural = True
    joint_loss = False
    augment = None

    def _fit(self, train, validation, params):
        from ..nn.encoder import train_encoder
        return train_encoder(train, validation, params, self.build_encoder,
                             joint_loss=self.joint_loss, augment=self.augment)


class BaseGraphTransformer(BaseGNN):
    """Add random walk structural encodings before the attention layers."""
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
                                 variational=self.variational)


class BaseSubgraph(BasePredictor):
    """Use deterministic neural execution and algorithm-specific structural preprocessing."""
    neural = True
