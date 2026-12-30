"""Train-only preprocessing and one continuing Adam/SGD stream, external holdout."""
from copy import deepcopy
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ..base import BaseMachineLearning
from ..selection import ValidationChoice
from ...features import pair_features, training_data


class MLP(BaseMachineLearning):
    name = "MLP"

    def build_classifier(self, params):
        kwargs = {k: v for k, v in params.items() if k not in ("pair_features", "selection", "patience")}
        return make_pipeline(StandardScaler(), MLPClassifier(**kwargs))

    def _fit(self, train, validation, params):
        selector = ValidationChoice(self, validation, params)
        profile = "standard14" if params["pair_features"] == "native" else params["pair_features"]
        x, y = training_data(train, profile)
        model = self.build_classifier(params)
        if validation is None or params["solver"] == "lbfgs":
            model.fit(x, y)
            epoch = model[-1].n_iter_
            if validation is not None:
                xv = pair_features(validation.graph, validation.pairs, profile)
                selector.consider(epoch, model.predict_proba(xv)[:, 1], {"epoch": epoch})
        else:
            scaler, net = model.steps[0][1], model[-1]
            x = scaler.fit_transform(x)
            xv = scaler.transform(pair_features(validation.graph, validation.pairs, profile))
            # Preserve optimizer and shuffle state across partial_fit calls.
            net.set_params(random_state=np.random.RandomState(params["random_state"]))
            for epoch in range(1, params["max_iter"]+1):
                net.partial_fit(x, y, classes=np.array([0, 1]))
                if selector.consider(epoch, net.predict_proba(xv)[:, 1], {"epoch": epoch}):
                    best = deepcopy(net)
                if selector.stop(epoch):
                    break
            model = make_pipeline(scaler, best)
        self.estimator_ = model

        def predict(graph, pairs):
            return model.predict_proba(pair_features(graph, pairs, profile))[:, 1]

        return predict, selector.finish(epoch, {"epoch": epoch})
