"""Use artificial level records only. No estimator fitting or 148 registration."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research.prune148 import run


@pytest.mark.parametrize("arm", run.ARMS)
def test_setting(arm):
    p = run.estimator(arm, 131011)
    assert (p.random_state, p.n_estimators, p.depth, p.patience) == (131011, 160, 4, 30)
    assert p.pilot_size is None
    expected = "profile" if arm in ("axis", "stop") else arm.removesuffix("_stop")
    assert p.selection == expected
    assert p.mode == ("axis" if arm == "axis" else "single")
    assert p.stop == (arm in ("stop", "fixed_stop", "dictionary_stop"))


def tree(kinds, both=True):
    kind = np.asarray(kinds, dtype=int)
    scores = np.zeros((len(kind), 4))
    for i, flag in enumerate(kind):
        scores[i, :2] = .25 if both else -np.inf
        scores[i, int(flag > 1)] = 1.
        scores[i, 2] = 1.
    return SimpleNamespace(kind=kind, scores=scores)


def test_ragged_trees_and_continuation():
    structures = [tree([1, 2, 1, 5]), tree([5, 3, 1]), tree([]), tree([1, 1], both=False)]
    out = run.structure(structures)
    assert out["levels"] == 9 and out["multi"] == 4 and out["continued"] == 3
    assert out["trees_multi"] == out["trees_continued"] == 2
    assert out["empty"] == 1 and out["short"] == 3 and out["unfilled"] == 7
    assert out["one_nominee"] == 2 and out["two_nominees"] == 7
    assert out["per_level"][3] == [1, 1, 0, 1, 0]
    assert out["per_level"][1] == [3, 2, 2, 2, 0]


def test_reject_inconsistent_scores():
    obj = tree([2])
    obj.scores[0, 0] = 2.
    with pytest.raises(ValueError, match="accepted"):
        run.structure([obj])


def example(key):
    task, seed, name = key
    structural = np.where(name == "axis", 1, 4).item()
    trees = [tree([1, structural], both=name != "axis"), tree([])]
    d = .01*int(task[-1]) if name == "profile" else 0
    return dict(task=task, seed=seed, model=name, evaluated=32, rounds=2, error=0.,
                cpu=.5, predict=.02, explain=.01, brier=.15, auc=.5, logloss=.6-d,
                **{k: "a"*64 for k in run.HASHES if k != "structure_hash"}, **run.structure(trees))


def test_data_order_counts_and_task_unit(monkeypatch):
    tasks = ["toy1", "toy2", "toy3"]
    cfg = dict(tasks=tasks, splits={t: {str(s): dict(task=t, seed=s) for s in run.SEEDS} for t in tasks})
    keys = [(t, s, m) for t in tasks for s in run.SEEDS for m in run.ARMS]
    monkeypatch.setattr(run, "config", lambda: cfg)
    monkeypatch.setattr(run, "jobs", lambda: keys)
    rows = list(map(example, keys))
    result = run.tables(rows)
    assert len(result["tasks"]) == 24 and len(result["means"]) == 8
    assert len(result["levels"]) == 4*len(rows)
    checks = result["effects"]
    assert list(zip(checks.model, checks.reference)) == list(run.COMPARISONS)
    assert len(checks) == 6 and (checks.tasks == 3).all()
    assert checks.iloc[0].delta == pytest.approx(-.02)
    assert checks.iloc[0].wins == 3 and checks.iloc[-1].losses == 3
    assert checks.iloc[0].adjusted_high > checks.iloc[0].high
    with pytest.raises(ValueError, match="Incomplete|Missing"):
        run.tables(rows[1:])


def test_reject_invalid_stop_or_axis():
    meta = dict(task="toy1", seed=131011)
    row = example(("toy1", 131011, "stop"))
    run.validate(row, meta)
    with pytest.raises(ValueError, match="Invalid design"):
        run.validate(dict(row, error=1e-5), meta)
    with pytest.raises(ValueError, match="Invalid design"):
        run.validate(dict(row, evaluated=30), meta)
    with pytest.raises(ValueError, match="Inconsistent"):
        run.validate(dict(row, model="axis"), meta)
    row["nonpositive"] = 1
    row["per_level"][0][4] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        run.validate(row, meta)
    run.validate(dict(row, model="fixed"), meta)
