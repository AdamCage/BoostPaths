"""Protocol and arithmetic tests for isolated, paired large-table fits."""
import numpy as np
import pytest

from research.large102 import run


def synthetic():
    tasks = ["a", "b"]
    meta = dict(data_hash="0"*64, split_hash="1"*64, n_train=25_000,
                n_test=3000, n_inner=20_000, features=12)
    settings = dict(setup=dict(tasks=tasks), data={t: meta.copy() for t in tasks})
    rows = [dict(task=t, model=m, logloss=.2+.01*i+.1*j, brier=.1, auc=.8,
                 rounds=[4]*6, evaluated=[6]*6, weights=[1/6]*6,
                 curves_hash="2"*64, raw_hash="3"*64, pred_hash="4"*64,
                 tail_hash="5"*64, gap=.003, iterations=10, **meta,
                 **dict.fromkeys(run.TIMING, 1.))
            for j, t in enumerate(tasks) for i, m in enumerate(run.bench.METHODS)]
    return rows, settings


def test_sign_rank_and_pairing():
    rows, settings = synthetic()
    summary = run.tables(rows[::-1], settings)
    means = summary["means"].set_index("model")
    assert len(means) == 5
    assert len(summary["tasks"]) == 10
    for i, m in enumerate(run.bench.METHODS):
        assert means.loc[m, "rank"] == i+1
        assert np.isclose(means.loc[m, "delta"], -.01*i)
        assert np.isclose(means.loc[m, "logloss"], .25+.01*i)
    for broken in (rows[1:], rows+[rows[-1]]):
        with pytest.raises(ValueError):
            run.audit(broken, settings)


@pytest.mark.parametrize("key,value", [
    ("data_hash", "f"*64), ("split_hash", "f"*64), ("n_inner", 10_000),
    ("cpu", np.nan), ("seconds", -1.), ("rounds", [7]*6), ("gap", -1.),
    ("pred_hash", ""), ("auc", np.inf), ("weights", [.2]*6)])
def test_bad_row(key, value):
    rows, settings = synthetic()
    rows[0][key] = value
    with pytest.raises(ValueError):
        run.audit(rows, settings)
