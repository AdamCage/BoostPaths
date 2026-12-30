import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from research.confirm143 import stats as s


def panel():
    return pd.DataFrame([
        dict(task=f"task{i}", model=m, logloss=.4 if m == s.bench.OWN else .41+i/5000,
             fraction90=.56, top3=.75, mask_win=.76)
        for i in range(10) for m in s.bench.METHODS
    ])


def test_comparison_and_critical_values():
    df = panel()
    rival = s.bench.LIBS[1]
    d = np.linspace(.002, .046, 10)
    df.loc[df.model == rival, "mask_win"] += d
    df.loc[df.model == rival, "fraction90"] += d
    pred, attr = s.compare(df)
    assert pred.passed.all()
    expected = -.01-np.arange(10)/5000
    assert np.allclose(pred.high, expected.mean()+t.ppf(1-.05/6, 9)*expected.std(ddof=1)/np.sqrt(10))
    assert np.allclose(pred.loo_high, expected[:-1].mean())
    assert attr.passed.sum() == 8
    pos = attr[(attr.rival == rival) & (attr.metric == "mask_win")].iloc[0]
    assert pos.delta == pytest.approx(.024)
    assert pos.upper == pytest.approx(.024+t.ppf(1-.05/9, 9)*d.std(ddof=1)/np.sqrt(10))
    assert not pos.below_3pp and pos.below_5pp
    assert attr.loc[(attr.rival == rival) & (attr.metric == "fraction90"), "delta"].item() < 0


def test_decision_is_conjunctive():
    p, e = s.compare(panel())
    splits = pd.DataFrame(dict(model=list(s.bench.METHODS)*30, eligible=True,
                               max_error=1e-14, group_error=1e-14))
    checks = pd.DataFrame(dict(error=[1e-14, np.nan]*60))

    def result():
        return s.decision(10, p, e, splits, checks)

    assert result()["joint"] and result()["oracle_checks"] == 60
    e.loc[0, "passed"] = False
    assert not result()["joint"]
    e.loc[0, "passed"] = True
    p.loc[1, "passed"] = False
    assert not result()["joint"]
    p.loc[1, "passed"] = True
    splits.loc[0, "group_error"] = 1.01e-8
    assert not result()["joint"]
    splits.loc[0, "group_error"] = 1e-14
    checks = checks.iloc[1:]
    assert not result()["joint"]


def test_fail_closed_and_ties():
    df = panel()
    with pytest.raises(ValueError):
        s.compare(df.iloc[1:])
    with pytest.raises(ValueError):
        s.compare(pd.concat([df, df]))
    df["logloss"] = .4
    pred, effects = s.compare(df)
    assert not pred.passed.any() and (pred.ties == 10).all()
    assert effects.passed.all() and not effects.below_0pp.any()
    with pytest.raises(ValueError):
        s.combine([], ["t1", "t2"])


def test_all_stages(monkeypatch):
    labels = [f"source{i}" for i in range(4)]
    def pair(a, b):
        assert a["seed"]+3 == b["seed"]
        return dict(task=a["task"], model=a["model"], eligible=True, fraction90=.6,
                    top3=.5, mask_win=.65, max_error=1e-15, group_error=1e-14)
    monkeypatch.setattr(s.bench, "pair", pair)
    oracle = {"columns": {"changed": 11}, "groups": {"changed": 7, "error": 1e-14}}
    rows = [dict(task=t, outer=o, seed=j, model=m, part="a" if t == labels[0] else "b",
                 n=32, categorical=0, eligible=True, n_train=800, n_test=200, keep=[1., .9],
                 logloss=.3+(m != s.bench.OWN)*.02+(j-143011)/1000, auc=.91, brier=.12,
                 explain={"oracle": oracle}, components=[{"evaluated": [5]*6}]*3,
                 **dict.fromkeys(s.bench.TIMES, .1))
            for t, o, j, m in s.bench.keys(dict(tasks=labels))]
    tables = s.tables(rows[::-1], labels)
    assert tables["decision"].joint.item()
    assert len(tables["tasks"]) == 16 and len(tables["splits"]) == 48
    assert tables["means"].iloc[0].logloss == pytest.approx(.3025)
    assert (tables["means"].steps == 90).all()
    assert tables["strata"].query("stratum == 'a'").low.isna().all()
    with pytest.raises(ValueError):
        s.tables(rows+[rows[0]], labels)
