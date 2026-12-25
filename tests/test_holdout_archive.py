"""Independent replay of 028 from stored losses and logits. Never downloads data."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import log_expit
from sklearn.model_selection import StratifiedKFold

from boostpaths import holdout_data as hd


ROOT = Path("results/028")
METHODS = ("history", "zero", "standard", "shuffle", "lightgbm")


def table(filename):
    with (ROOT/filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_external_contrasts_and_selection():
    rows = table("tasks.csv")
    choices = table("choices.csv")
    summary = json.loads((ROOT/"summary.json").read_bytes())
    assert len(choices) == 550
    assert [r["task"] for r in rows] == list(hd.TASKS)
    assert sum(int(r["n"]) for r in rows) == 30993
    with np.load(ROOT/"panel.npz", allow_pickle=False) as data:
        for i, record in enumerate(choices):
            task, rem = divmod(i, 25)
            f, m = divmod(rem, 5)
            name = hd.TASKS[task]
            assert (record["task"], int(record["fold"]), record["method"]) == (name, f, METHODS[m])
            scores = data[f"{name}_{f}_inner"][m]
            assert scores.shape == (24, 16)
            assert np.isfinite(scores).all()
            score, p, k = min((v, a, b) for (a, b), v in np.ndenumerate(scores))
            assert (score, p, 8*(k+1)) == (float(record["inner"]), int(record["profile"]),
                                           int(record["rounds"]))
    for method in METHODS:
        means = []
        for row in rows:
            folds = [c for c in choices if c["task"] == row["task"] and c["method"] == method]
            assert sum(int(c["n"]) for c in folds) == int(row["n"])
            means.append(sum(float(c["test"])*int(c["n"]) for c in folds)/int(row["n"]))
        np.testing.assert_allclose(means, [float(r[method]) for r in rows], atol=1e-14, rtol=0)
        if method != "history":
            diff = np.array([float(r["history"]) for r in rows])-means
            boot = np.random.default_rng(28001).choice(diff, size=(20000, 22)).mean(axis=1)
            ref = summary["contrasts"][method]
            np.testing.assert_allclose([diff.mean(), *np.percentile(boot, [2.5, 97.5])],
                                       [ref["mean"], ref["low"], ref["high"]], atol=1e-14, rtol=0)


def test_logit_replay_with_cached_sources(monkeypatch):
    if any(not (hd._CACHE/f"{src.uci_id}.csv").exists() for src in hd._SOURCES.values()):
        pytest.skip("Cache the 22 UCI tasks with python -m boostpaths.holdout_data first")
    monkeypatch.setattr(hd, "urlopen", lambda *a, **k: pytest.fail("Unexpected network access"))
    with np.load(ROOT/"panel.npz", allow_pickle=False) as data:
        for i, row in enumerate(table("tasks.csv")):
            name = row["task"]
            X, y = hd.load_task(name)
            z = np.full((len(METHODS), len(y)), np.nan)
            cv = StratifiedKFold(5, shuffle=True, random_state=28000000+1000*i)
            for f, (_, test) in enumerate(cv.split(X, y)):
                z[:, test] = data[f"{name}_{f}_logits"]
            assert np.isfinite(z).all()
            # Log probability of the observed class, independent of the study's loss function.
            values = -log_expit(z*(2*y-1)).mean(axis=1)
            np.testing.assert_allclose(values, [float(row[m]) for m in METHODS], atol=1e-14, rtol=0)
