"""Run XGBoost in the current Python or the environment selected by TC_XGB."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __name__ != "__main__":
    from ..base import BaseMachineLearning


def worker(root, stage):
    import xgboost as xgb

    params = json.loads((root / "params.json").read_text())
    batch = params.pop("predict_batch")
    model_path = str(root / "model.json")
    if stage == "fit":
        model = xgb.XGBClassifier(**params)
        with np.load(root / "data.npz", allow_pickle=False) as data:
            model.fit(data["x"], data["y"])
        model.get_booster().save_model(model_path)
    else:
        model = xgb.Booster(params={"nthread": params["n_jobs"]})
        model.load_model(model_path)
        model.set_param({"nthread": params["n_jobs"]})
        x = np.load(root / "pairs.npy", allow_pickle=False, mmap_mode="r")
        scores = [model.inplace_predict(x[i:i+batch]) for i in range(0, len(x), batch)]
        np.save(root / "scores.npy", np.concatenate(scores))


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
    sys.exit(0)


class XGBoost(BaseMachineLearning):
    """XGBoost predictor for first co-occurrence."""
    name = "XGBoost"

    def _fit(self, train, validation, params):
        from ...features import features, training_data

        python = os.environ.get("TC_XGB", sys.executable)
        params = params.copy()
        profile = params.pop("pair_features")
        if profile == "native":
            profile = "standard14"
        x, y = training_data(train, profile)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root/"data.npz", x=x, y=y)
            (root/"params.json").write_text(json.dumps(params))
            subprocess.run([python, "-I", __file__, str(root), "fit"], check=True)
            state = (root/"model.json").read_bytes()

        def predict(graph, pairs):
            with TemporaryDirectory() as folder:
                root = Path(folder)
                (root/"model.json").write_bytes(state)
                (root/"params.json").write_text(json.dumps(params))
                np.save(root/"pairs.npy", features(graph, pairs, profile))
                exe = os.environ.get("TC_XGB", sys.executable)
                subprocess.run([exe, "-I", __file__, str(root), "predict"], check=True)
                return np.load(root/"scores.npy", allow_pickle=False)
        return predict, 0
