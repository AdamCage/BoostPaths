"""Design checks for 030 and independent replay of losses and task bootstrap."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import log_expit
from sklearn.model_selection import StratifiedKFold

pytest.importorskip("lightgbm")
pytest.importorskip("numba")

from boostpaths import holdout as h, holdout_data as hd, shuffle_repeats as sr


ROOT = Path("results/030")


def test_folds_and_seeds():
    y = np.arange(600) % 2
    names = ("wdbc", "diabetes")
    for name in names:
        i = hd.TASKS.index(name)
        old = h.split_info(name, y, 4)
        seen = set()
        for mode, repeats in (("same", 4), ("fresh", 3)):
            for r in range(repeats):
                train, test, inner, seed = sr.plan(mode, r, name, 4, y)
                assert set(train).isdisjoint(test)
                assert not seen.intersection(range(seed+1, seed+5))
                seen.update(range(seed+1, seed+5))
                if mode == "same":
                    np.testing.assert_array_equal(train, old[0])
                    np.testing.assert_array_equal(test, old[1])
                    assert inner == old[2] and seed == 30_000_500 + 100_000*r + 1000*i
                else:
                    assert inner == seed == 31_000_500 + 100_000*r + 1000*i
                    assert not np.array_equal(test, old[1])


def test_shuffle_rerun_reproduces_028_grid():
    rng = np.random.default_rng(535)
    X = rng.normal(size=(90, 4))
    y = rng.integers(2, size=len(X))
    seed = 28_000_100
    original = h.tune(X, y, seed)[sr.SHUFFLE]
    same = sr.retune(X, y, seed, seed, original[::3])
    np.testing.assert_array_equal(same, original)
    changed = sr.retune(X, y, seed, 30_000_100, original[::3])
    np.testing.assert_array_equal(changed[::3], same[::3])
    assert not np.array_equal(changed, same)


@pytest.mark.parametrize("mode", ["same", "fresh"])
def test_tuning_only_sees_outer_training_rows(monkeypatch, mode):
    X = np.arange(100)[:, None]
    y = X[:, 0] % 2
    train, test, inner, seed = sr.plan(mode, 0, "wdbc", 0, y)
    monkeypatch.setattr(h, "load_task", lambda _: (X, y))
    observed = []

    def tune(A, target, split_seed, *args):
        np.testing.assert_array_equal(A[:, 0], train)
        np.testing.assert_array_equal(target, y[train])
        assert split_seed == inner
        observed.append("tuned")
        return np.ones((24, 16) if mode == "same" else (5, 24, 16))

    def refit(A, target, V, state, selected):
        assert observed == ["tuned"] and state == seed
        assert selected == ((0, 0) if mode == "same" else [(0, 0)] * 5)
        np.testing.assert_array_equal(A[:, 0], train)
        np.testing.assert_array_equal(V[:, 0], test)
        observed.append("refitted")
        return np.zeros(len(test) if mode == "same" else (5, len(test)))

    monkeypatch.setattr(sr, "retune", tune)
    monkeypatch.setattr(h, "tune", tune)
    monkeypatch.setattr(sr, "refit_shuffle", refit)
    monkeypatch.setattr(h, "refit", refit)
    sr.train_fold((mode, 0, "wdbc", 0, None))
    assert observed == ["tuned", "refitted"]


def test_guards_and_tie_break():
    scores = np.ones((24, 16))
    scores[4, 3:] = scores[5, 0] = 0.
    assert sr.choose_shuffle(scores) == (4, 3)
    scores[1, 0] = np.nan
    with pytest.raises(ValueError):
        sr.choose_shuffle(scores)
    with pytest.raises(ValueError):
        sr.analyze({}, {})


def test_paired_resampling_keeps_repeats_together():
    # Every task averages to zero, despite widely separated repeat losses.
    values = np.vstack((np.arange(22), -np.arange(22)))
    draws = np.random.default_rng(30001).integers(22, size=(100, 22))
    c = sr.contrast(values, draws)
    assert c["high"] == c["low"] == c["mean"] == c["without_diabetes"] == 0.
    assert c["ties"] == 22
    with pytest.raises(ValueError):
        sr.contrast(values[:, :21], draws)


def test_replay_archived_decisions_and_log_losses(monkeypatch):
    """Rebuild from the NPZ using independent split, negative log probability and selection code."""
    if not (ROOT/"manifest.json").exists():
        pytest.skip("030 has not finished")
    if any(not (hd._CACHE/f"{src.uci_id}.csv").exists() for src in hd._SOURCES.values()):
        pytest.skip("Populate pinned 028 source cache to check individual predictions")
    monkeypatch.setattr(hd, "urlopen", lambda *a, **k: pytest.fail("Unexpected network access"))
    methods = ("history", "zero", "standard", "shuffle", "lightgbm")
    runs = list(csv.DictReader((ROOT/"runs.csv").open(encoding="utf-8")))
    choices = list(csv.DictReader((ROOT/"choices.csv").open(encoding="utf-8")))
    assert len(choices) == 2090 and len(runs) == 154
    runs = {(r["mode"], int(r["repeat"]), r["task"]): r for r in runs}
    choices = {(r["mode"], int(r["repeat"]), r["task"], int(r["fold"]), r["method"]): r
               for r in choices}
    means = []
    with (np.load(ROOT/"panel.npz", allow_pickle=False) as data,
          np.load("results/028/panel.npz", allow_pickle=False) as old):
        for i, name in enumerate(hd.TASKS):
            X, y = hd.load_task(name)
            differences = []
            for mode, count in (("same", 4), ("fresh", 3)):
                for r in range(count):
                    seed = (28_000_000 if mode == "same" else 31_000_000 + 100_000*r) + 1000*i
                    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                    pred = np.full((5, len(y)), np.nan)
                    for f, (_, test) in enumerate(cv.split(X, y)):
                        key = f"{mode}_{r}_{name}_{f}"
                        scores = data[key+"_inner"]
                        if mode == "same":
                            pred[:, test] = old[f"{name}_{f}_logits"]
                            pred[3, test] = data[key+"_logits"]
                            np.testing.assert_array_equal(scores[::3], old[f"{name}_{f}_inner"][3, ::3])
                            active = [("shuffle", scores)]
                        else:
                            pred[:, test] = data[key+"_logits"]
                            active = zip(methods, scores, strict=True)
                        for method, matrix in active:
                            minimum = min((v, p, 8*(j+1)) for (p, j), v in np.ndenumerate(matrix))
                            c = choices[mode, r, name, f, method]
                            assert (float(c["inner"]), int(c["profile"]), int(c["rounds"])) == minimum
                    observed = -log_expit(pred*(2*y-1)).mean(axis=1)
                    expected = [float(runs[mode, r, name][m]) for m in methods]
                    np.testing.assert_allclose(observed, expected, rtol=0., atol=1e-14)
                    if mode == "fresh":
                        differences.append(observed[3] - observed[4])
            means.append(np.mean(differences))
    draws = np.random.default_rng(30001).choice(means, (20_000, 22)).mean(axis=1)
    summary = json.loads((ROOT/"summary.json").read_bytes())["primary"]
    values = [np.mean(means), *np.percentile(draws, (2.5, 97.5)),
              np.mean(np.delete(means, hd.TASKS.index("diabetes")))]
    np.testing.assert_allclose(values, [summary[k] for k in ("mean", "low", "high", "without_diabetes")],
                               atol=1e-14, rtol=0.)
