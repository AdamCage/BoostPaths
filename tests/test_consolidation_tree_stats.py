"""Audit matching and equal-family weighting without reading any task files."""
import pytest

from research.consolidation import tree_controls as tc
from research.consolidation import tree_controls_stats as st


def fixture():
    models = {}
    for arm in tc.ARMS:
        models[arm] = dict(rounds=64, splits=20, max_depth=6, magnitude=1., cpu_raw=.2, cpu=.3,
                           wall_raw=.21, wall=.35, target=20, actual=20, rule_hash=arm,
                           profile=dict(total_cpu=.5))
    models["local248_nodes"]["actual"] = 21
    models["local248_cpu"]["actual"] = 22
    return models


def test_strict_matching():
    models = fixture()
    assert st.matching(models, "nodes")["close"]
    assert not st.matching(models, "cpu")["close"]
    models["local248_cpu"]["actual"] = 20
    assert st.matching(models, "cpu")["close"]
    models["local248"]["profile"]["total_cpu"] = .01
    assert not st.matching(models, "cpu")["close"]
    models["local248_nodes"]["max_depth"] = 5
    assert not st.matching(models, "nodes")["close"]


def test_balance_families_and_reject_corrupt_scores():
    folds, records, ledger = [], [], []
    for task, family, i in [("a", "small", 0), ("b", "big", 0), ("b", "big", 1), ("c", "big", 0)]:
        row = dict(task=task, family=family, fold=i)
        records.append(dict(row, models=fixture(), sha256=task))
        for a in tc.ARMS:
            for suffix in tc.SUFFIXES:
                r = dict(row, method=a+"_"+suffix, cpu=.2, sha256=a, entry=task, status="ok")
                loss = int(a == "jump245" and family == "small")
                folds.append(dict(r, loss=loss))
                ledger.append(r)
    result = st.summaries(folds, records, ledger)
    assert len(result["controls"]) == 20
    assert result["controls"][0]["mean"] == .5
    assert len(result["matching"]) == 8
    for row in result["controls"]:
        if row["subset"] == "close" and row["candidate"].endswith("_cpu"):
            assert row["families"] == 0
    folds[0]["sha256"] = "invalid"
    with pytest.raises(ValueError):
        st.summaries(folds, records, ledger)
