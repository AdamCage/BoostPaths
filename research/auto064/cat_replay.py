"""One replay of each specified 062/063 CatCVx3 reference on public B=128 data."""

import sys
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cat64
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "maxbias"))
import study


def digest(z):
    return sha256(np.asarray(z, dtype="<f8").tobytes()).hexdigest()


def run():
    old = pd.read_csv(HERE.parent / "gate062" / "dev_cat.csv")
    summary = pd.read_csv(HERE.parent / "pair063" / "bench.csv")
    wanted = ("cleveland", "ctg")
    cases = {
        j[1]: j
        for j in study.jobs("development")
        if j[1] in wanted and j[2] == 0 and j[3] == 128
    }
    for name in wanted:
        job = cases[name]
        ref = old.query("model=='CatCVx3' and repeat==0 and task==@name").squeeze()
        archived = summary.query(
            "model=='CatCVx3' and repeat==0 and task==@name"
        ).squeeze()
        for k, v in study.metadata(job).items():
            assert ref[k] == archived[k] == v
        _, _, _, _, x, y, tr, te, folds, seed = job
        with patch.object(
            cat64, "calibration_params", wraps=cat64.calibration_params
        ) as record:
            start = time.perf_counter()
            model = cat64.fit(x[tr], y[tr], folds, seed, "strong")
            seconds = time.perf_counter() - start
        assert model.fit_count_ == 21 and record.call_count == 1
        start = time.perf_counter()
        z = model.decision_function(x[te])
        inference = time.perf_counter() - start
        raw = model.raw_margin(x[te])
        hashes = [
            digest(a) == ref[k]
            for a, k in [
                (record.call_args.args[0], "oof_hash"),
                (raw, "raw_hash"),
                (z, "cal_hash"),
            ]
        ]
        diffs = []
        for prefix, margin in (("", z), ("raw_", raw)):
            for metric, score in study.metrics(y[te], margin).items():
                key = prefix + metric
                diffs.extend([abs(score - ref[key]), abs(score - archived[key])])
        print(
            name,
            "fit_s",
            round(seconds, 5),
            "predict_ms",
            round(1000 * inference, 2),
            "choice",
            model.choice_,
            ref.choice,
            "hashes",
            hashes,
            "metric_diff",
            max(diffs),
            flush=True,
        )
        assert model.choice_ == ref.choice
        np.testing.assert_allclose(
            model.losses_, [ref[f"oof{i}"] for i in range(4)], atol=1.0e-12, rtol=0
        )
        np.testing.assert_allclose(
            model.coef_, [ref.slope, ref.intercept], atol=1.0e-12, rtol=0
        )
        assert all(hashes) and max(diffs) < 1.0e-12


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
