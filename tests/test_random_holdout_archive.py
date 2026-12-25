"""Replay 033 without importing the training driver or making network requests."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import log_expit
from sklearn.model_selection import StratifiedKFold

from boostpaths import random_sources as sources


ROOT = Path("results/033")
TUNED = ("shuffle", "lightgbm", "standard", "zero", "gaussian", "moment")
FIXED = ("gaussian", "expected", "zero", "standard", "shuffle", "moment")
FAMILIES = (("tuned", TUNED, 3), ("fixed", FIXED, 8))
AUDIT = ("shuffle", "gaussian", "moment", "zero")
DERIVED = {"cars", "cleveland", "ctg", "vertebral", "hcv", "dropout"}
SYNTHETIC = {"cars", "chess", "mushroom", "grid", "maintenance", "auction"}


def records(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)


def test_all_inner_decisions_and_audits():
    """Reconstruct profile and prefix by explicit lexicographic minimization."""
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    assert tuple(manifest["tuned"]) == TUNED and tuple(manifest["fixed"]) == FIXED
    assert tuple(manifest["audit"]) == AUDIT
    assert manifest["panel_sha256"] == sources.PANEL_SHA256
    choices = records("choices.csv")
    events = records("events.csv")
    assert len(choices) == 20*5*3*6 and len(events) == 20*4
    counts = np.zeros((20, 4, 4), dtype=np.int64)
    with np.load(ROOT / "panel.npz", allow_pickle=False) as archive:
        assert len(archive.files) == 20*5*4
        for i, name in enumerate(sources.TASKS):
            for f in range(5):
                inner = archive[f"{name}_{f}_inner"]
                assert inner.shape == (3, 6, 24, 16)
                assert np.isfinite(inner).all() and (inner >= 0).all()
                for r, m in np.ndindex(3, 6):
                    c = choices[((i*5 + f)*3 + r)*6 + m]
                    assert (c["task"], int(c["fold"]), int(c["repeat"]), c["method"]) == (
                        name, f, r, TUNED[m])
                    candidate = min((value, p, 8*(k+1))
                                    for (p, k), value in np.ndenumerate(inner[r, m]))
                    assert (float(c["inner"]), int(c["profile"]), int(c["trees"])) == candidate
                    if TUNED[m] != "lightgbm":
                        np.testing.assert_array_equal(inner[r, m, ::3], inner[0, 0, ::3])
                hits = archive[f"{name}_{f}_events"]
                assert hits.shape == (8, 4, 4) and (hits >= 0).all()
                assert not hits[1:, 3].any()
                # All random controls see the same standard decisions as the zero control.
                base = hits[0, 3].sum()
                assert 0 < base <= 63*7
                assert np.all(hits[:, :3].sum(axis=-1) == base)
                counts[i] += hits.sum(axis=0)
    summary = json.loads((ROOT / "summary.json").read_bytes())
    for i, m in np.ndindex(20, 4):
        entry = events[4*i+m]
        assert (entry["task"], entry["method"]) == (sources.TASKS[i], AUDIT[m])
        assert [int(entry[k]) for k in ("same", "split", "branch", "stop")] == counts[i, m].tolist()
        assert int(entry["total"]) == counts[i, m].sum()
        assert int(entry["changed"]) == counts[i, m, 1:].sum()
    for m, method in enumerate(AUDIT):
        rate = counts[:, m, 1:].sum(axis=1)/counts[:, m].sum(axis=1)
        close(summary["changed"][method], rate.mean())


def check_primary(family, differences, summary):
    """A bootstrap observation is a whole task, never an outer fold or seed."""
    d = np.asarray(differences)
    assert d.shape == (20,)
    report = summary["primary"][family]
    assert report["level"] == .975
    pair = ("shuffle", "lightgbm") if family == "tuned" else ("gaussian", "expected")
    assert (report["first"], report["second"]) == tuple(f"{family}_{m}" for m in pair)
    draws = np.random.default_rng(33001).choice(d, (40_000, 20), replace=True).mean(axis=1)
    close([report["mean"], report["low"], report["high"]],
          [d.mean(), *np.percentile(draws, (1.25, 98.75))])
    for i, name in enumerate(sources.TASKS):
        close(report["loo"][name], np.delete(d, i).mean())
    for key, excluded in (("native", DERIVED), ("observed", SYNTHETIC),
                          ("native_observed", DERIVED | SYNTHETIC)):
        retained = [v for name, v in zip(sources.TASKS, d, strict=True) if name not in excluded]
        close(report[key], np.mean(retained))


def test_equal_task_weights_and_both_primary_intervals():
    """Without cached CSVs, check row weights within folds and repeat weights within tasks."""
    tasks, choices, runs = (records(file) for file in ("tasks.csv", "choices.csv", "repeats.csv"))
    assert [r["task"] for r in tasks] == list(sources.TASKS)
    summary = json.loads((ROOT / "summary.json").read_bytes())
    assert len(tasks) == summary["tasks"] == 20
    assert sum(int(r["n"]) for r in tasks) == summary["n"] == 28_454
    assert len(runs) == 20*(3+8)
    for family, methods, repeat_count in FAMILIES:
        differences = []
        for task in tasks:
            name, n = task["task"], int(task["n"])
            selected = [r for r in runs if r["task"] == name and r["family"] == family]
            assert [int(r["repeat"]) for r in selected] == list(range(repeat_count))
            values = np.array([[float(r[m]) for m in methods] for r in selected])
            if family == "tuned":
                folds = [c for c in choices if c["task"] == name]
                for r, m in np.ndindex(values.shape):
                    rows = [c for c in folds if int(c["repeat"]) == r and c["method"] == methods[m]]
                    assert len(rows) == 5 and sum(int(c["n"]) for c in rows) == n
                    close(values[r, m], sum(int(c["n"])*float(c["test"]) for c in rows)/n)
            close(values.mean(axis=0), [float(task[f"{family}_{m}"]) for m in methods])
            differences.append(np.mean(values[:, 0] - values[:, 1]))
        for m in methods:
            key = f"{family}_{m}"
            close(summary["mean"][key], np.mean([float(r[key]) for r in tasks]))
        check_primary(family, differences, summary)


def test_logit_replay_with_all_cached_sources(monkeypatch):
    """Independently split every task and score the observed class from raw logits."""
    monkeypatch.setattr(sources, "urlopen", lambda *a, **k: pytest.fail("No downloads in tests"))
    if any(not (sources._CACHE / f"{s.uci_id}.csv").is_file() for s in sources._SOURCES.values()):
        pytest.skip("Logit verification requires all 20 pinned CSVs in the 033 cache")
    summary = json.loads((ROOT / "summary.json").read_bytes())
    runs = {(c["task"], c["family"], int(c["repeat"])): c for c in records("repeats.csv")}
    choices = {(c["task"], int(c["fold"]), int(c["repeat"]), c["method"]): c
               for c in records("choices.csv")}
    effects = {"tuned": [], "fixed": []}
    with np.load(ROOT / "panel.npz", allow_pickle=False) as archive:
        for i, name in enumerate(sources.TASKS):
            X, y = sources.load_task(name)
            cv = StratifiedKFold(5, shuffle=True, random_state=33_000_000 + 10_000*i)
            folds = list(cv.split(X, y))
            for family, methods, n_repeats in FAMILIES:
                costs = np.full((n_repeats, len(methods), len(y)), np.nan)
                for f, (_, test) in enumerate(folds):
                    z = archive[f"{name}_{f}_{family}"]
                    assert z.shape == (n_repeats, 6, len(test)) and np.isfinite(z).all()
                    assert np.isnan(costs[:, :, test]).all()
                    observed = -log_expit(z*(2*y[test]-1))
                    costs[:, :, test] = observed
                    if family == "tuned":
                        for r, m in np.ndindex(n_repeats, 6):
                            c = choices[name, f, r, methods[m]]
                            assert int(c["n"]) == len(test)
                            close(float(c["test"]), observed[r, m].mean())
                    else:
                        for m in (1, 2, 3):
                            assert (z[:, m] == z[0, m]).all()
                assert np.isfinite(costs).all()
                losses = costs.mean(axis=2)
                for r, scores in enumerate(losses):
                    close(scores, [float(runs[name, family, r][m]) for m in methods])
                effects[family].append((losses[:, 0] - losses[:, 1]).mean())
    for family, differences in effects.items():
        check_primary(family, differences, summary)
