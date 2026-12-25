"""Audit 034 against earlier archives without importing any fitting or analysis code."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from boostpaths import holdout_data, random_sources

ROOT = Path("results")
METHODS = ("one", "avg16", "avg64", "mean", "zero")
PANEL = ROOT / "034/panel.npz"


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14, equal_nan=False)


def _sizes(stage):
    with (ROOT / stage / "tasks.csv").open(encoding="utf-8", newline="") as stream:
        return {r["task"]: int(r["n"]) for r in csv.DictReader(stream)}


def test_archived_repetitions_even_without_external_data():
    """Compare every baseline draw. Pooled fold multisets do not require the labels."""
    sizes_028, sizes_033 = _sizes("028"), _sizes("033")
    assert tuple(sizes_028) == holdout_data.TASKS
    assert tuple(sizes_033) == random_sources.TASKS
    expected = {f"{p}_{task}": n for p in ("S", "Z") for task, n in sizes_028.items()}
    expected.update({f"F_{task}": n for task, n in sizes_033.items()})
    with (
        np.load(PANEL, allow_pickle=False) as panel,
        np.load(ROOT / "028/panel.npz", allow_pickle=False) as original,
        np.load(ROOT / "029/logits.npz", allow_pickle=False) as repeated,
        np.load(ROOT / "029/crossed.npz", allow_pickle=False) as crossed,
        np.load(ROOT / "033/panel.npz", allow_pickle=False) as independent,
    ):
        assert len(panel.files) == len(expected) == 64 and set(panel.files) == set(expected)
        for key, n in expected.items():
            group, task = key.split("_", 1)
            logits = panel[key]
            assert logits.shape == (len(METHODS), 8, n) and np.isfinite(logits).all(), key
            one, _, _, mean, zero = logits
            for deterministic in (mean, zero):
                _close(deterministic, np.broadcast_to(deterministic[0], deterministic.shape))
            if group == "S":
                # 029 stores 64 shuffle draws, 64 LightGBM draws, zero, then unpenalized.
                draws = repeated[task]
                assert draws.shape == (130, n)
                _close(one, draws[:8])
                _close(zero, np.broadcast_to(draws[-2], zero.shape))
            elif group == "Z":
                _close(one, crossed[task][:8])
                ref = np.concatenate([original[f"{task}_{f}_logits"][1] for f in range(5)])
                _close(np.sort(zero[0]), np.sort(ref))
            else:
                fixed = np.concatenate([independent[f"{task}_{f}_fixed"] for f in range(5)], axis=-1)
                assert fixed.shape == (8, 6, n)
                _close(np.sort(one), np.sort(fixed[:, 4]))
                _close(np.sort(zero), np.sort(fixed[:, 2]))


def _replay_old(panel, previous, task, folds):
    s, z = panel["S_" + task], panel["Z_" + task]
    for f, (_, test) in enumerate(folds):
        ref = previous[f"{task}_{f}_logits"]
        _close(z[4][:, test], np.broadcast_to(ref[1], (8, len(test))))
        inner = previous[f"{task}_{f}_inner"]
        for method, result in ((3, s), (1, z)):
            # Every third profile is lambda=0, hence all five methods must coincide.
            profile, _ = np.unravel_index(inner[method].argmin(), (24, 16))
            if profile % 3 == 0:
                _close(result[:, :, test], np.broadcast_to(ref[method], (5, 8, len(test))))
    return s, z


def _replay_new(panel, previous, task, folds):
    logits = panel["F_" + task]
    for f, (_, test) in enumerate(folds):
        fixed = previous[f"{task}_{f}_fixed"]
        _close(logits[0][:, test], fixed[:, 4])
        _close(logits[4][:, test], fixed[:, 2])
    return (logits,)


@pytest.mark.parametrize("group,sources,stage,base,step,seed,replay", [
    ("old", holdout_data, "028", 28_000_000, 1_000, 34_001, _replay_old),
    ("new", random_sources, "033", 33_000_000, 10_000, 34_002, _replay_new),
])
def test_cached_row_alignment_and_primary_contrast(group, sources, stage, base, step,
                                                   seed, replay, monkeypatch):
    """Independently restore out-of-fold order and average costs before resampling tasks."""
    monkeypatch.setattr(sources, "urlopen", lambda *a, **k: pytest.fail("No downloads in tests"))
    if any(not (sources._CACHE / f"{s.uci_id}.csv").is_file() for s in sources._SOURCES.values()):
        pytest.skip(f"Exact row alignment needs the pinned {stage} CSVs")
    scores = []
    with (
        np.load(PANEL, allow_pickle=False) as panel,
        np.load(ROOT / stage / "panel.npz", allow_pickle=False) as previous,
    ):
        for i, task in enumerate(sources.TASKS):
            X, y = sources.load_task(task)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=base + step*i)
            blocks = replay(panel, previous, task, cv.split(X, y))
            # The first panel averages the two profiles equally, after scoring each run.
            loss = np.logaddexp(0., np.stack(blocks) * (1. - 2.*y))
            scores.append(loss.mean(axis=-1).mean(axis=0))
    scores = np.stack(scores)
    assert scores.shape == (len(sources.TASKS), 5, 8)
    report = json.loads((ROOT / "034/summary.json").read_bytes())[group]
    _close(scores.mean(axis=(0, 2)), [report["means"][m] for m in METHODS])
    differences = scores[:, 0] - scores[:, 2]
    _close(report["by_seed"], differences.mean(axis=0))
    per_task = differences.mean(axis=1)
    primary = report["primary"]
    assert primary["level"] == .975
    assert primary["wins"] == np.count_nonzero(per_task < -1e-14)
    assert primary["ties"] == np.count_nonzero(abs(per_task) <= 1e-14)
    assert primary["losses"] == np.count_nonzero(per_task > 1e-14)
    draws = np.random.default_rng(seed).choice(per_task, (40_000, len(per_task))).mean(axis=1)
    _close([primary["mean"], primary["low"], primary["high"]],
           [per_task.mean(), *np.percentile(draws, (1.25, 98.75))])
    assert set(primary["loo"]) == set(sources.TASKS)
    for i, task in enumerate(sources.TASKS):
        _close(primary["loo"][task], np.delete(per_task, i).mean())
