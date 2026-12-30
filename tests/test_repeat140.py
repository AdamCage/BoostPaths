"""Recreate the control with three copies of each frozen 132 component."""
from hashlib import sha256

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research.repeat140 import run


class Logit:
    def __init__(self, value):
        self.value = value

    def decision_function(self, x):
        return x[:, 0]*self.value


def test_logit():
    x = np.array([[1.], [2.]])
    f = run.Average([Logit(-2), Logit(1), Logit(10)])
    np.testing.assert_array_equal(f.decision_function(x), [3., 6.])
    with pytest.raises(ValueError):
        run.Average([Logit(1)])
    assert run.seeds(131014) == (131014, 132014, 133014)


@pytest.fixture(scope="module")
def inputs():
    cfg, registry, _, _ = run.audit.locked(False)
    splits = {t: {str(j): meta["splits"][str(s)] for s in run.SEEDS for j in run.seeds(s)}
              for t, meta in registry.items()}
    first = {(r["task"], r["seed"], r["model"]): r
             for r in run.old.read(run.audit.ROOT/"runs.jsonl.gz") if r["model"] in run.LIBS}
    return cfg, registry, splits, first


def example(ref):
    p = {k: ref[k] for k in run.old.CHECK}
    scores = dict(logloss=.5, auc=.5, brier=.25)
    components = [dict(p, **scores, seed=j) for j in run.seeds(ref["seed"])]
    return dict(ref, **scores, components=components, cpu=1.,
                explain_hash=sha256(run.encode(ref["explain"])).hexdigest())


def test_pairing(inputs, monkeypatch):
    monkeypatch.setattr(run, "settings", lambda: inputs)
    rows = [example(inputs[-1][k]) for k in run.jobs()]
    result = run.tables(rows)
    assert len(result["tasks"]) == 60 and len(result["means"]) == 3
    expected = run.pd.read_csv(run.audit.ROOT/"tasks.csv")
    keys = ["task", "model"]
    expected = expected[expected.model.isin(run.LIBS)].sort_values(keys)
    observed = result["tasks"].sort_values(keys)
    np.testing.assert_allclose(observed[list(run.match.HARM)], expected[list(run.match.HARM)])
    with pytest.raises(ValueError, match="Missing"):
        run.tables(rows[:-1])


@pytest.mark.parametrize("change", ["explain", "first", "extra"])
def test_broken_measurement(inputs, change):
    _, registry, splits, first = inputs
    key = next(iter(first))
    r = example(first[key])
    if change == "explain":
        r["explain"] = dict(r["explain"], error=1e-10)
    elif change == "first":
        r["components"][0]["curves_hash"] = "0"*64
    else:
        r["components"][2]["seed"] += 1
    with pytest.raises(ValueError):
        run.validate(r, registry[key[0]], splits[key[0]], first[key])
