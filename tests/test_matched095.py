"""Matched six-path explanations, identity of the two-path prefix, and harm bounds."""
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")

from research.explain079 import run as initial
from research.matched095 import run


@pytest.mark.parametrize("name", run.LIBS)
def test_six_paths_reproduce_original_two_also_on_grouped_inputs(name, monkeypatch):
    task, seed = "mammography", 71031
    rng = np.random.default_rng(9521)
    n = 152
    data = np.column_stack((rng.normal(size=n), np.eye(4)[rng.integers(4, size=n)],
                            np.eye(5)[rng.integers(5, size=n)], rng.normal(size=n)))
    labels = (data[:, 0] + .4*data[:, 1] + .5*data[:, -1] > 0).astype(np.int8)
    x, y, test, yt = data[:100], labels[:100], data[100:], labels[100:]
    sample = test[:32]
    d = run.a.make_design(task, x, sample)
    tr, val = initial.source.inner_split(x, seed)
    common = dict(task=task, n_train=len(y), n_test=len(yt), width=x.shape[1], groups=4,
                  data_hash="a", full_hash="b", sample_y=yt[:32].tolist())
    monkeypatch.setattr(run.old, "inputs", lambda _: ((x, y, test, yt, d), common))
    control = initial.measure(name, seed, x, y, tr, val, sample, d)
    expected = dict(**common, inner_hash=initial.source.digest(tr, val), weights=control["weights"],
                    rounds=control["rounds"], pair_hash=run.digest(*(control[k] for k in (
                        "f", "base", "halves", "changes"))))
    actual = run.measure((task, seed, name), expected, "synthetic")
    assert len(actual["weights"]) == len(actual["rounds"]) == 6
    assert actual["rounds"][:2] == expected["rounds"]
    assert actual["prior_weights"] == expected["weights"]
    assert actual["pair_hash"] == expected["pair_hash"]
    assert np.shape(actual["halves"]) == (32, 2, 4)
    assert np.shape(actual["changes"]) == (32, 4, 17)
    with pytest.raises(ValueError, match="Mismatched"):
        run.validate(dict(actual, pair_hash="edited"), expected, "synthetic")
    with pytest.raises(ValueError, match="Invalid six"):
        run.validate(dict(actual, weights=actual["weights"][:2]), expected, "synthetic")
    with pytest.raises(ValueError, match="decomposition"):
        altered = deepcopy(actual)
        altered["halves"][0][1][0] += .1
        run.validate(altered, expected, "synthetic")


def test_nine_one_sided_bounds_use_tasks_and_reverse_two_metrics():
    rows = []
    gaps = np.linspace(-.02, .04, 20)
    for i, method in product(range(20), (run.six.MODEL, *run.LIBS)):
        delta = gaps[i] if method == run.six.MODEL else 0
        rows.append(dict(task=str(i), model=method, active90=32, top3_rows=32,
                         fraction90=.45 + delta, top3=.75 - delta, mask_win=.73 - delta))
    panel = pd.DataFrame(rows)
    result = run.bounds(panel)
    assert len(result) == 9
    assert result.pass_3pp.all() and not result.pass_1pp.any()
    np.testing.assert_allclose(result.harm, gaps.mean(), atol=1e-12)
    upper = gaps.mean() + t.ppf(1-.05/9, 19)*gaps.std(ddof=1)/np.sqrt(20)
    np.testing.assert_allclose(result.upper, upper, atol=1e-12)
    panel.loc[0, "top3_rows"] = 31
    alt = run.bounds(panel)
    assert not alt.loc[alt.metric == "top3", "pass_3pp"].any()
    assert alt.loc[alt.metric == "mask_win", "pass_3pp"].all()
    with pytest.raises(ValueError, match="Incomplete"):
        run.bounds(panel.iloc[1:])


def test_replay_excludes_only_timing():
    ref = dict(task="toy", seed=1, model="xgboost", fit_cpu=1., mask_wall=2., f=[.1])
    run.repeat([dict(ref, fit_cpu=9., mask_wall=7.)], [ref])
    with pytest.raises(ValueError, match="Different refit"):
        run.repeat([dict(ref, f=[.101])], [ref])
