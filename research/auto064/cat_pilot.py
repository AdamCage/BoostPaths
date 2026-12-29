"""Paired CPU smoke test on two known public development tasks. 16 CatBoost fits."""

import sys
import time
from pathlib import Path

import numpy as np
from cat64 import fit
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maxbias"))
import study


def run():
    dev = {
        j[1]: j
        for j in study.jobs("development")
        if j[2] == 0 and j[1] in {"ctg", "cleveland"}
    }
    count = 0
    for name, b, profiles in [
        ("ctg", 64, ("full", "fast")),
        ("cleveland", 128, ("fast", "full")),
    ]:
        _, _, _, _, x, y, tr, te, folds, seed = dev[name]
        train = tr[:b]
        if b == 64:
            folds = list(
                StratifiedKFold(3, shuffle=True, random_state=seed).split(
                    x[train], y[train]
                )
            )
        for profile in profiles:
            start = time.perf_counter()
            model = fit(x[train], y[train], folds, seed, profile)
            elapsed = time.perf_counter() - start
            count += model.fit_count_
            assert model.fit_count_ == 4 and is_classifier(model)
            assert clone(model).get_params() == {"seed": seed, "profile": profile}
            start = time.perf_counter()
            z = model.decision_function(x[te])
            prediction = time.perf_counter() - start
            np.testing.assert_allclose(
                model.predict_proba(x[te])[:, 1], expit(z), rtol=0, atol=1.0e-12
            )
            np.testing.assert_array_equal(model.predict(x[te]), z > 0)
            print(
                name,
                b,
                profile,
                "fit_ms",
                round(1000 * elapsed, 2),
                "predict_ms",
                round(1000 * prediction, 2),
                "trees",
                model.iterations_,
                "logloss",
                round(study.metrics(y[te], z)["loss"], 6),
            )
    assert count == 16


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
