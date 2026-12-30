"""Exhaustive grouped and ungrouped games, archived pairing, and simultaneous bounds."""
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.compact093 import run


def test_eight_distinct_threshold_bits_and_six_path_aggregation():
    rng = np.random.default_rng(93113)
    x = rng.normal(size=(300, 8))
    y = (x[:, 0]*x[:, 1]+x[:, 4] > 0).astype(int)
    model = run.compact_six.CompactBoostSix(n_estimators=5, random_state=93).fit(x, y)
    path = model.estimators_[2]
    assert path.depth == 8 and not path.hybrid
    # Explicit stress case. Learned trees can repeat a column, so force all eight
    # distinct address bits to change and use a fully non-additive leaf table.
    tree = path.steps_[0].tree
    tree.columns = np.arange(8)
    tree.cuts = np.zeros(8)
    tree.values = rng.normal(size=256)
    model.weights_ = np.arange(1, 7) / 21
    ref, point = -np.ones(8), np.ones(8)
    for estimator, groups in product((path, model), (None, np.arange(8)//2)):
        result = run.old.oracle(estimator, point, ref, groups)
        assert result["changed"] == (8 if groups is None else 4)
        np.testing.assert_allclose(result["estimate"], result["exact"], atol=1e-12, rtol=0)
        base, phi = estimator.explain(np.stack((point, ref)), reference=ref, groups=groups)
        np.testing.assert_allclose(phi[1], 0, atol=1e-12)
        np.testing.assert_allclose(base + phi.sum(axis=1),
                                   estimator.decision_function(np.stack((point, ref))),
                                   rtol=0, atol=1e-12)


def test_real_six_paths_against_all_coalitions():
    rng = np.random.default_rng(93114)
    x = rng.normal(size=(800, 8))
    y = (np.sign(x[:, 0]) * np.sign(x[:, 1]) * np.sign(x[:, 2]) > 0).astype(int)
    model = run.compact_six.CompactBoostSix(n_estimators=12, random_state=123).fit(x, y)
    assert any(step.challenger is not None for path in model.estimators_ for step in path.steps_)
    for groups in (None, np.array([3, 0, 3, 2, 1, 1, 3, 2])):
        check = run.old.oracle(model, x[11], x[17], groups)
        np.testing.assert_allclose(check["estimate"], check["exact"], rtol=0, atol=1e-12)


def test_bounds_use_tasks_and_orientation_and_full_coverage():
    rows = []
    harms = np.linspace(-.02, .04, 20)
    for i, method in product(range(20), (run.MODEL, *run.CONTROLS)):
        delta = harms[i] if method == run.MODEL else 0
        rows.append(dict(task=str(i), model=method, active90=32, top3_rows=32,
                         fraction90=.45 + delta, top3=.75 - delta, mask_win=.73 - delta))
    table = pd.DataFrame(rows)
    result = run.bounds(table)
    assert len(result) == 18
    assert result.pass_3pp.all()
    np.testing.assert_allclose(result.harm, harms.mean(), atol=1e-12)
    se = harms.std(ddof=1)/np.sqrt(20)
    np.testing.assert_allclose(result.upper, harms.mean() + t.ppf(1-.05/18, 19)*se)
    assert result.upper15.count() == 15
    np.testing.assert_allclose(result.upper15.dropna(), harms.mean() + t.ppf(1-.05/15, 19)*se)
    table.loc[0, "active90"] = 31
    alt = run.bounds(table)
    assert not alt.loc[alt.metric == "fraction90", "pass_3pp"].any()
    assert alt.loc[alt.metric == "top3", "pass_3pp"].all()
    with pytest.raises(ValueError, match="Incomplete"):
        run.bounds(table.iloc[:-1])


def test_control_identity_rejects_modified_first_pair():
    row = dict(task="toy", seed=1, model=run.MODEL, rounds=[1]*6, max_depth=8, hashes={},
               pair_weights=[.4, .6], pair_hash=run.old.source.digest(np.array([1., 2.])),
               n_test=2, sample_y=[0, 1])
    controls = {("toy", 1): dict(rounds=[1, 1], weights=[.4, .6], hashes={},
                               test_logits=[1., 2.], n_test=2, sample_y=[0, 1])}
    run.verify_pairs([row], controls)
    for k, v in (("rounds", [2]*6), ("pair_hash", "0"*64), ("pair_weights", [.5, .5]),
                 ("sample_y", [1, 0]), ("max_depth", 9)):
        wrong = deepcopy(row)
        wrong[k] = v
        with pytest.raises(ValueError, match="Inconsistent"):
            run.verify_pairs([wrong], controls)
