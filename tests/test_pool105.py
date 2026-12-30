"""Reproduce the 105 task-level contrasts independently of the training code."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest, ttest_1samp, ttest_ind

from research.pool105 import run


@pytest.fixture(scope="module")
def data():
    frames, protocols, _ = run.sources()
    return frames, protocols, run.collect(frames, protocols)


def test_coverage_and_sample_size_from_088(data):
    frames, _, tasks = data
    assert len(tasks) == tasks.index.nunique() == 62
    assert tasks.splits.value_counts().to_dict() == {3: 56, 1: 6}
    old = frames["088"]
    prior = old[(old.stage == "first") & (old.model == "compact")].set_index("task")
    old6 = frames["090"].query("model == 'compact'").set_index("task")
    np.testing.assert_array_equal(tasks.loc[prior.index, "n_train"], prior.n_train)
    np.testing.assert_array_equal(tasks.loc[old6.index, run.COMPACT], old6.six)
    assert tasks[run.NATIVE].notna().sum() == 23
    expected = tasks.n_train <= 2000
    np.testing.assert_array_equal(expected, tasks.group == "small")
    assert tasks[expected].panel.value_counts().to_dict() == {"090": 19, "100": 11}


def test_all_aggregations_equal_task_weight(data):
    tasks = data[2]
    stats = run.summarize(tasks)
    assert len(stats["effects"]) == 40
    assert len(stats["contrasts"]) == 12
    for r in stats["effects"].itertuples():
        subset = tasks[tasks.panel.isin(run.POOLS[r.panel])]
        if r.group == "categorical":
            subset = subset[subset[run.NATIVE].notna()]
        elif r.group != "all":
            subset = subset[subset.group == r.group]
        d = subset[run.COMPACT]-subset[r.reference]
        assert r.delta == pytest.approx(sum(d)/len(d))
        assert r.tasks == len(d)
        loo = [d.drop(i).mean() for i in d.index]
        assert r.loo_low == pytest.approx(min(loo))
        assert r.loo_high == pytest.approx(max(loo))
        test = ttest_1samp(d, 0)
        assert r.t_p == pytest.approx(test.pvalue)
        assert r.high == pytest.approx(test.confidence_interval(r.level).high)
        assert r.low52 == pytest.approx(test.confidence_interval(1-.05/52).low)
        assert r.sign_p == pytest.approx(binomtest(r.wins, r.wins+r.losses).pvalue)
        assert r.sign_bonf40 == pytest.approx(min(1., r.sign_p*40))


def test_welch_and_stratum_mixture(data):
    tasks = data[2]
    stats = run.summarize(tasks)
    for r in stats["contrasts"].itertuples():
        part = tasks[tasks.panel.isin(run.POOLS[r.panel])]
        d = part[run.COMPACT] - part[r.reference]
        test = ttest_ind(d[part.group == "small"], d[part.group == "large"], equal_var=False)
        assert r.df == pytest.approx(test.df)
        assert r.delta == pytest.approx(r.small-r.large)
        assert r.t_bonf52 == pytest.approx(min(1., 52*test.pvalue))
        assert r.low == pytest.approx(test.confidence_interval(1-.05/3).low)
        assert r.high52 == pytest.approx(test.confidence_interval(1-.05/52).high)
        e = stats["effects"]
        rows = e[(e.panel == r.panel) & (e.reference == r.reference) & (e.group != "all")]
        assert rows.contribution.sum() == pytest.approx(d.mean())
        assert rows.share.sum() == pytest.approx(1.)


@pytest.mark.parametrize("error", ["duplicate", "omission", "size", "splits", "loss", "native"])
def test_damaged_table_rejected(data, error):
    frames, protocols = deepcopy(data[:2])
    if error == "duplicate":
        f = frames["090"]
        frames["090"] = pd.concat([f, f[f.model == "compact"].iloc[:1]])
    elif error == "omission":
        frames["100"] = frames["100"].query("model != 'lightgbm'")
    elif error == "size":
        frames["088"].loc[frames["088"].model == "compact", "n_train"] = 10
    elif error == "splits":
        frames["100"]["splits"] = 2
    elif error == "loss":
        frames["102"].loc[frames["102"].model == "xgboost", "logloss"] = np.nan
    else:
        protocols["100"]["categorical_tasks"].pop()
    with pytest.raises(ValueError):
        run.collect(frames, protocols)


def test_ties_and_bounds():
    table = pd.DataFrame({"delta_catboost": np.zeros(3), run.COMPACT: .2, "catboost": .2})
    row = run.effect(table, "catboost", 3)
    assert row["ties"] == 3 and row["sign_p"] == row["t_p"] == 1.
    assert row["low"] == row["high52"] == 0.


def test_tables_are_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    run.report(True)
    run.report(False)
    (tmp_path/"effects.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Different table"):
        run.report(False)
