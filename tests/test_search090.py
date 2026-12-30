"""Synthetic checks of the exploratory six-path procedure and its comparator."""
from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.search090 import run as wider


def test_inherited_paths_and_fixed_expansion():
    paths = wider.compact_paths(127)
    model = wider.CompactBoost(random_state=127)
    assert [p.get_params() for p in paths[:2]] == [model._path(i, 768).get_params() for i in (0, 1)]
    assert [p.hybrid for p in paths] == [False, True, False, True, True, False]
    assert [p.depth for p in paths] == [6, 4, 8, 3, 5, 7]
    assert [p.l2 for p in paths] == [3., 6., 6., 1., 12., 3.]
    assert [p.learning_rate for p in paths] == [.07, .07, .05, .1, .04, .12]
    assert [p.penalty for p in paths if p.hybrid] == [.5, .5, 2.04]
    for path in paths:
        assert path.refine and not path.pool and path.extra == 1 and path.drift == 2.2
        assert path.n_estimators == 768 and path.random_state == 127


@pytest.fixture(scope="module")
def synthetic_rows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(130, 6))
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-x[:, 0] + x[:, 2]*x[:, 1]))).astype(np.int8)
    split = x[:100], y[:100], x[100:], y[100:]
    rows, prior = [], {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(wider.panel, "load_split", lambda task, seed: split)
        for name in wider.MODELS:
            job = ("synthetic", 521, name)
            raw, attempt = wider.bench.member(name, 521, *split[:3])
            prior[job] = dict(data_hash=wider.bench.run.digest(*split), attempt=attempt,
                              first=wider.bench.metrics(raw, split[3]))
            rows.append(wider.measure(job, prior[job], "stamp", replay=True))
    return rows, prior


def test_actual_two_path_forecasts_and_horizons(synthetic_rows):
    rows, prior = synthetic_rows
    wider.audit(rows, prior, "stamp")
    assert len(rows) == 5
    assert len({r["split_hash"] for r in rows}) == 1
    for row in rows:
        baseline = prior[row["task"], row["seed"], row["model"]]
        assert row["prior_raw_hash"] == baseline["attempt"]["raw_hash"]
        assert row["first"] == baseline["first"]
        assert len(row["weights"]) == len(row["rounds"]) == len(row["evaluated"]) == 6
        # Both path priors are equal, so adding paths only rescales their mass.
        pair = np.array(row["weights"][:2])
        assert pair / pair.sum() == pytest.approx(row["prior_weights"])


@pytest.mark.parametrize("changed", [
    {"split_hash": "0"*64}, {"prior_raw_hash": "1"*64}, {"prior_weights": [1., 0.]},
    {"weights": [.25]*4}, {"rounds": [0]*6}, {"stamp": "invalid"}, {"auc": 1.1},
])
def test_reject_tampering(changed, synthetic_rows):
    rows, prior = synthetic_rows
    edited = deepcopy(rows)
    edited[0].update(changed)
    with pytest.raises(ValueError):
        wider.audit(edited, prior, "stamp")


def test_audit_complete_panel(synthetic_rows):
    rows, prior = synthetic_rows
    with pytest.raises(ValueError, match="Missing"):
        wider.audit(rows[1:], prior, "stamp")
    with pytest.raises(ValueError, match="Duplicate"):
        wider.audit(rows + rows[:1], prior, "stamp")


def test_oriented_comparisons_and_equal_task_weights():
    rows = []
    gaps = np.array([-.02, -.01, .01, -.03])
    for i, j, name in product(range(len(gaps)), (-1, 0, 1), wider.MODELS):
        two = .4 + (gaps[i] if name == "compact" else 0.)
        six = two - (.005 if name == "compact" else .01)
        rows.append(dict(task=str(i), model=name, first=dict(logloss=two, auc=.5, brier=.1),
                         logloss=six + .001*j, auc=.6, brier=.1, cpu=2., prior_cpu=1.,
                         weights=[.25, .25, .25, 0., 0., .25]))
    tables = wider.summarize(rows)
    assert len(tables["tasks"]) == 20
    assert (tables["means"].extra_weight == .5).all()
    effects = tables["effects"].set_index(["scheme", "reference"])
    assert len(effects) == 17
    for scheme, delta in (("2v2", 0.), ("2v6", .01), ("6v6", .005)):
        target = effects.loc[(scheme, "catboost"), :]
        assert target.delta == pytest.approx(gaps.mean() + delta)
        assert target.high == pytest.approx(
            gaps.mean() + delta + t.ppf(1 - .05/6, 3) * gaps.std(ddof=1) / 2)
        assert effects.loc[(scheme, "pulse"), "level"] == pytest.approx(.95)
    assert effects.loc[("2v6", "lightgbm"), "ties"] == 1
    assert effects.loc[("expanded", "compact"), "delta"] == pytest.approx(-.005)
    assert effects.loc[("expanded", "xgboost"), "level"] == pytest.approx(.99)
