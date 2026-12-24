"""Independent checks for public-data experiment 014."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss

from boostpaths import cohorts
from boostpaths.cli import sha

ROOT = Path("results/014")
CFG = json.loads(Path("experiments/014.json").read_text(encoding="utf-8"))


def load(name):
    with (ROOT/name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_disjoint_samples_and_overlap():
    outcome = json.loads((ROOT/"manifest.json").read_text())["outcome"]
    with np.load(ROOT/"panels.npz", allow_pickle=False) as data:
        parts = [data[k] for k in ("train", "validation", "calibration", "test")]
        assert [x.shape for x in parts] == [(96, 550), (96, 150), (96, 150), (96, 150)]
        flipped = data["flipped_positions"]
        assert flipped.shape == (96, 110)
        for i, d in enumerate(CFG["datasets"]):
            X, _ = cohorts.load(d)
            for k in range(i*24, (i+1)*24):
                idx = np.concatenate([segment[k] for segment in parts])
                assert len(set(idx)) == 1000 and min(idx) >= 0 and max(idx) < len(X)
                assert np.unique(X[idx], axis=0).shape[0] == 1000
                assert len(set(flipped[k])) == 110 and min(flipped[k]) >= 0 and max(flipped[k]) < 550
            tests = parts[-1][24*i:24*(i+1)]
            counts = np.bincount(tests.ravel(), minlength=len(X))
            report = outcome["test_overlap"][d]
            assert report["ever_test"] == np.count_nonzero(counts)
            assert report["mean"] == pytest.approx((counts*(counts-1)).sum()/24/23)


def test_all_trials_and_calibrated_predictions():
    scores = load("metrics.csv")
    trials = load("tuning.csv")
    assert len(trials) == len(scores) == 2304
    with np.load(ROOT/"panels.npz", allow_pickle=False) as data:
        valid, cal, test = [data[k] for k in ("validation", "calibration", "test")]
        cv, chosen = data["validation_logits"], data["selected_logits"]
        assert cv.shape == (96, 24, 150) and chosen.shape == (96, 4, 300)
    for k, dataset in enumerate(CFG["datasets"]):
        _, y = cohorts.load(dataset)
        for n in range(24*k, 24*(k+1)):
            for combo in range(4):
                first = 24*n+6*combo
                losses = [log_loss(y[valid[n]], expit(v), labels=[0, 1])
                          for v in cv[n, 6*combo:6*(combo+1)]]
                assert losses == pytest.approx([float(t["val_loss"]) for t in trials[first:first+6]])
                for i, budget in enumerate(CFG["budgets"]):
                    row = scores[first+i]
                    assert row["dataset"] == dataset and int(row["replicate"]) == n % 24
                    assert row["method"] == CFG["methods"][combo % 2]
                    assert row["noise"] == list(CFG["flips"])[combo//2]
                    assert int(row["trial"]) == np.argmin(losses)
                    assert int(row["budget"]) == budget
                    present = np.unique(y[cal[n, :budget]])
                    assert row["calibration"] == ["uncalibrated", "one_class", "platt"][len(present)]
                    slope, offset = float(row["slope"]), float(row["intercept"])
                    if len(present) < 2:
                        assert (slope, offset) == (1., 0.)
                    p = expit(slope*chosen[n, combo, 150:]+offset)
                    assert float(row["log_loss"]) == pytest.approx(log_loss(y[test[n]], p, labels=[0, 1]))


def test_paired_tables_by_regime_and_budget():
    doc = json.loads((ROOT/"manifest.json").read_text())
    for name, value in doc["files"].items():
        assert value == sha(ROOT/name)
    paired = load("paired.csv")
    assert len(paired) == 1152
    for noise in CFG["flips"]:
        for budget in CFG["budgets"]:
            matches = [r for r in paired if r["noise"] == noise and int(r["budget"]) == budget]
            assert len({(r["dataset"], int(r["replicate"])) for r in matches}) == len(matches) == 96
            delta = [float(r["length"])-float(r["standard"]) for r in matches]
            summary = doc["outcome"]["comparisons"][noise][str(budget)]
            assert summary["mean"] == pytest.approx(np.mean(delta))
            assert summary["lower"] == sum(x < 0 for x in delta)
            assert summary["fallback_pairs"] == sum(int(r["fallback"]) for r in matches)
    assert doc["outcome"]["primary"] == doc["outcome"]["comparisons"]["symmetric"]["50"]


def test_single_class_keeps_logits_and_split_guards():
    pytest.importorskip("numba")
    pytest.importorskip("xgboost")
    from boostpaths import public_calibration as pc
    for k, reason in ((0, "uncalibrated"), (9, "one_class")):
        assert pc.platt(CFG, np.arange(k), np.ones(k)) == (1., 0., reason)
    sample = pc.split(CFG, "german", 0, 1000)
    with np.load(ROOT/"panels.npz", allow_pickle=False) as actual:
        for name, array in sample.items():
            np.testing.assert_array_equal(array, actual[name][0])
    with pytest.raises(ValueError, match="Too few unique rows"):
        pc.split(CFG, "german", 0, 999)
    with pytest.raises(ValueError, match="Incomplete panel"):
        pc.contrast(CFG, [])
