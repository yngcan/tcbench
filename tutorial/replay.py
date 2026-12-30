"""Reproduce the tcbench v0.84 synthetic tutorial with the public [all] extras.

Run 'python replay.py' for all models or 'python replay.py LR RA' for a subset.
Each run creates its own output directory under the current working directory.
The material is synthetic. No patent files, graph downloads or API keys are used.
"""
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import tcbench as tc

assert tc.__version__ == "0.84"
SEED = 42


def make_data():
    codes = tuple(f"T{i // 8:02d}A{i + 1}/00" for i in range(32))
    rows = [(i, i + 1, 2020, 1) for i in range(31)]
    for start, year in enumerate((2021, 2022, 2023)):
        rows.extend((i, i + 2, year, 1) for i in range(start, 30, 3))
        rows.extend((i, i + 7, year, 1) for i in range(start, 25, 4))
    table = np.asarray(rows, dtype=np.int64)
    history = tc.EdgeTable(codes, table[table[:, 2] < 2023])
    future = tc.EdgeTable(codes, table[table[:, 2] == 2023])
    return tc.Dataset(history, future, windows=[(2021, 2021), (2022, 2022)])


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, default=lambda x: x.item()) + "\n",
                    encoding="utf-8")


def main():
    names = sys.argv[1:] or tc.list_models()
    if any(m not in tc.list_models() for m in names):
        raise ValueError(f"Choose names from {tc.list_models()}")
    folder = Path(mkdtemp(prefix="synthetic-", dir="."))
    print("Output", folder)
    ds = make_data()
    stage = tc.StageSampling(sampling="mixed", seed=SEED,
                             hard_method="distance", hard_ratio=0.1)
    hist = ds.prepare_history(protocol=tc.SamplingProtocol(train=stage, validation=stage))
    valid = hist.validation_pool.full()
    pools = [ds.test_pool(tc.StageSampling(sampling=s, ratios=(1, 3, 7), seed=SEED))
             for s in ("random", "mixed")]
    p = pools[0]
    for q in pools:
        for key in ("pairs", "labels", "ties"):
            np.testing.assert_array_equal(getattr(q, key), getattr(p, key))
    panels = {f"{q.sampling}_{r}": ix.tolist()
              for q in pools for r, ix in q.indices.items()}
    panels["full"] = list(range(len(p.labels)))
    save(folder / "pool.json", dict(indices=panels, labels=p.labels.tolist(),
        ties=p.ties.tolist(), pairs=p.pairs.tolist(), codes=list(p.graph.codes)))

    for name in names:
        params = {"sampling_seed": SEED} if name in ("GCN", "GraphSAGE") else {}
        model = tc.get_model(name, **params)
        model.fit(hist.train, validation_data=hist.validation)
        cutoff = tc.find_threshold(valid.y, model.decision_function(valid.X))
        scores = model.decision_function(p.graph, p.pairs)
        metrics = {}
        for scope, ix in panels.items():
            t = cutoff if scope == "full" else model.threshold_
            metrics[scope] = tc.evaluate_protocol(p.labels[ix], scores[ix], t, p.ties[ix])
        save(folder / f"{name}.json", dict(model=name, options={}, metrics=metrics,
            score=scores.tolist(), sampleCut=float(model.threshold_), fullCut=float(cutoff)))
        print(name, "Full AP", metrics["full"]["ap"], flush=True)


if __name__ == "__main__":
    main()
