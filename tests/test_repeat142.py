"""Use synthetic records to check both slot identities and archived first fits."""
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research.repeat142 import run


@pytest.fixture(scope="module")
def inputs():
    cfg, _ = run.bench.locked(False)
    reg = {str(s): {t: run.dataset(t, s, cfg)[0] for t in cfg["tasks"]} for s in run.OUTERS}
    first = {(r["task"], r["seed"], r["model"]): r
             for r in run.controls.old.read(run.bench.ROOT/"runs.jsonl.gz")
             if r["model"] in run.LIBS and r["seed"] in run.OUTERS}
    return cfg, reg, first


def example(key, inputs):
    task, outer, seed, name = key
    meta = inputs[1][str(outer)][task]
    ref = inputs[2][task, outer, name]
    scores = {k: ref[k] for k in (*run.controls.old.CHECK, *run.METRICS)}
    parts = [dict(scores, seed=j, split_hash=meta["splits"][str(j)]) for j in run.seeds(seed)]
    n = meta["n"]
    e = dict(method=name, seed=seed, n=n, eligible=True, groups=meta["groups"],
             design_hash=meta["design_hash"], raw_hash=scores["raw_hash"], scores_hash="1"*64,
             mask_hash="2"*64, size_sum=n, active=n, top=[[1, 2, 3]]*n, error=0.,
             mask_points=64*n, mask_change=1., random_change=1., half_hits=3*n)
    return dict(task=task, outer=outer, seed=seed, model=name, **{k: meta[k] for k in run.SHARED},
                components=parts, cpu=1., explain=e, explain_hash=sha256(run.encode(e)).hexdigest(),
                **dict(scores, split_hash=parts[0]["split_hash"]))


def test_both_outer_splits(inputs, monkeypatch):
    monkeypatch.setattr(run, "settings", lambda: inputs)
    rows = [example(k, inputs) for k in run.jobs()]
    assert len(rows) == 240
    result = run.tables(rows)
    assert len(result["tasks"]) == 120 and len(result["means"]) == 6
    for outer in run.OUTERS:
        part = result["tasks"].query("outer == @outer")
        assert len(part) == 60 and part.task.nunique() == 20
        assert (part.top3 == 1).all() and (part.mask_win == .5).all()
        assert set(part.model) == set(run.LIBS)
    with pytest.raises(ValueError, match="Missing"):
        run.tables(rows[:-1])


@pytest.mark.parametrize("outer", run.OUTERS)
def test_slot_identity(inputs, outer):
    task = next(iter(inputs[1][str(outer)]))
    name = run.LIBS[0]
    meta = inputs[1][str(outer)][task]
    ref = inputs[2][task, outer, name]
    for s in (outer, outer+3):
        row = example((task, outer, s, name), inputs)
        run.validate(row, meta, ref)
        changed = deepcopy(row)
        changed["components"][0]["curves_hash"] = "0"*64
        if s == outer:
            with pytest.raises(ValueError, match="131"):
                run.validate(changed, meta, ref)
        else:
            run.validate(changed, meta, ref)
        for field in ("split_hash", "design_hash", "data_hash", "groups_hash", "explain_hash"):
            with pytest.raises(ValueError):
                run.validate(dict(row, **{field: "1"*64}), meta, ref)
        row["components"][2]["seed"] = s+1000
        with pytest.raises(ValueError, match="six-path"):
            run.validate(row, meta, ref)


def test_slot_labels_are_internal(monkeypatch, inputs):
    cfg, reg, _ = inputs
    seen = []

    class Model:
        def decision_function(self, x):
            return np.zeros(len(x))

    def collect(task, slot, name, *args):
        seen.append((task, slot, name))
        return dict(seed=slot, method=name)

    monkeypatch.setattr(run.match, "collect", collect)
    monkeypatch.setattr(run.bench, "fit", lambda *args: (Model(), {}))
    for s in run.OUTERS:
        task = next(iter(reg[str(s)]))
        meta, data = run.dataset(task, s, cfg)
        for i, seed in enumerate(run.slots(s)):
            r = run.measure((task, s, seed, "catboost"), data, meta)
            assert seen[-1] == (task, run.match.SEEDS[i], "catboost")
            assert r["explain"]["seed"] == seed == r["seed"]
            assert [v["seed"] for v in r["components"]] == [seed, seed+1000, seed+2000]
