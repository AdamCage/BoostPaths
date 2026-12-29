"""Audit selected 066 pilot records against public estimators, including rare classes."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from data66 import HERE, cases, unpack
from scale66 import KEY, risk
from scout66 import init

from boostpaths.signalpair import SignalPairBoost


def one(item):
    j, r = item
    x, y, test, yt, folds, seed = unpack(j)
    m = SignalPairBoost(seed=seed).fit(x, y, folds=folds)
    loss = risk(yt, m.decision_function(test))
    assert m.fallback_ == bool(r.fallback)
    assert m.active_ == bool(r.active)
    assert m.repeat_count_ == int(r["count"])
    assert len(m.approved_) == int(r.approve)
    # Newton stopping tolerance on the gradient: 1e-8 in the public model,
    # 1e-9 in the pilot. Compare both corrections as well as predictions.
    coef_error = np.abs(m.coef_[2:4] - r[["main", "interaction"]].to_numpy(float)).max()
    assert coef_error < 1e-8, (j[:4], coef_error)
    if m.fallback_:
        assert not m.paths_ and not m.replay_
        assert np.all(m.decision_function(test) == m.constant_logit_)
    error = abs(loss - r.loss)
    assert error < 1e-9, (j[:4], loss, r.loss)
    return error, coef_error


def check(stage, pool):
    frame = pd.read_csv(HERE / f"refine_{stage}.csv.gz")
    rows = frame.query("hi==1.125 and mode==3 and policy=='g2'").set_index(KEY)
    js = list(cases(stage))
    assert rows.index.is_unique and len(rows) == len(js)
    worst = np.max(list(pool.map(one, [(j, rows.loc[j[:4]]) for j in js])), axis=0)
    print(
        stage,
        len(js),
        "fallback",
        int(rows.fallback.sum()),
        "max error",
        worst,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    with ProcessPoolExecutor(p.parse_args().workers, initializer=init) as pool:
        for stage in ("pilot", "synthetic"):
            check(stage, pool)
