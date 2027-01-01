"""Full-row and batch measurements for locked S/H predictors. Never reads truth."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
import tempfile
import time

import numpy as np

from .pilot import memory


class PredictionError(RuntimeError):
    """Only failure of the forecast itself may trigger the common reserve."""


def counts(name, estimator):
    """Count nodes of expanded trees including leaves. A symmetric tree stores fewer tests."""
    if name == "catboost":
        leaves = estimator.get_tree_leaf_counts()
        return dict(trees=len(leaves),nodes=int((2*leaves-1).sum()),stored_trees=len(leaves))
    if name == "lightgbm":
        info = estimator.booster_.dump_model()["tree_info"]
        return dict(trees=len(info),nodes=sum(2*t["num_leaves"]-1 for t in info),stored_trees=estimator.booster_.num_trees())
    if name == "xgboost":
        raw = estimator.get_booster().get_dump(dump_format="json")
        n = estimator.best_iteration+1
        def nodes(d):
            return 1+sum(nodes(x) for x in d.get("children",[]))
        return dict(trees=n, nodes=sum(nodes(json.loads(s)) for s in raw[:n]),stored_trees=len(raw))
    if name in ("constant","logistic"):
        return dict(trees=0,nodes=0,stored_trees=0)
    from boostpaths.consolidated._model import structure
    return structure(estimator)


def distribution(f, x):
    cases = [x[j%len(x):j%len(x)+1] for j in range(41)]
    for case in cases[:3]:
        f(case)
    runs=[]
    for _ in range(5):
        times=[]
        for case in cases:
            t=time.perf_counter_ns()
            f(case)
            times.append((time.perf_counter_ns()-t)/1e6)
        runs.append([float(a) for a in np.percentile(times,[50,95])])
    return runs


def benchmark(model, base, query, public, name):
    """Five repeated blocks of calls. Median block p95 is the primary cost."""
    if model is None:
        predict = lambda x: np.full(len(x),base)
        prepare = lambda x: x
    elif public:
        predict = model.decision_function
        prepare = model.schema_.transform
    else:
        predict = model.predict
        prepare = model.design
    try:
        y = np.asarray(predict(query), dtype="<f8")
    except (ValueError,TypeError,RuntimeError,MemoryError,ArithmeticError) as exc:
        raise PredictionError("Unable to compute the locked forecast") from exc
    if y.shape != (len(query),) or not np.isfinite(y).all():
        raise PredictionError("Invalid prediction")
    batch = []
    x = query[np.arange(1024)%len(query)]
    for _ in range(5):
        t=time.perf_counter()
        predict(x)
        batch.append(time.perf_counter()-t)
    full = distribution(predict,query)
    setup = distribution(prepare,query)
    values = np.median(full,axis=0)
    setup_median = np.median(setup,axis=0)
    result = dict(p50=float(values[0]), p95=float(values[1]), rss=memory(), batch_s=float(np.median(batch)),
                  input_p50=float(setup_median[0]), input_p95=float(setup_median[1]),
                  calls=full, preparation=setup, batch_times=batch,
                  batch_rows=1024, rows_s=float(1024/np.median(batch)))
    if model is None:
        result.update(trees=0,nodes=0,stored_trees=0,dictionary_bytes=0,serialized_bytes=8,serialization="constant")
    elif public:
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.bp"
            model.save(path)
            z=path.stat().st_size
            restored=type(model).load(path)
            np.testing.assert_array_equal(restored.decision_function(query),y)
        result.update(model.structure_)
        result.update(serialized_bytes=z,serialization="bp",
                      dictionary_bytes=len(pickle.dumps(model.schema_.maps,protocol=5))+model.lookup_bytes_)
    else:
        result.update(counts(name,model.model))
        extra=0
        if name not in ("constant","logistic","catboost","lightgbm","xgboost"):
            from boostpaths.consolidated._model import lookup_bytes
            extra=lookup_bytes(model.model)
        result.update(serialized_bytes=len(pickle.dumps(model,protocol=5)),serialization="pickle5",
                      dictionary_bytes=len(pickle.dumps(model.encoder.maps,protocol=5))+extra)
    return y,result
