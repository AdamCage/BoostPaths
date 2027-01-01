"""Estimator contract, exact attribution, nested controls and evidence checks."""
from itertools import combinations
import math

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.energy_paths import EnergyBoost
from boostpaths.energy_paths.ensemble import EnergyBoostEnsemble
from boostpaths.cycle_paths import CycleBoost
from research.energy255 import ledger, tables, run


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 7))
    y = (x[:, 0]*x[:, 1]+x[:, 3]+rng.normal(size=len(x)) > .2).astype(int)
    return x, y


def test_six_path_predictor_is_the_registered_procedure():
    x, y = sample()
    groups = [0, 0, 1, 2, 2, 3, 4]
    configs = run.grid("energy", 350)
    m = EnergyBoostEnsemble(n_estimators=10).fit(
        x[:350], y[:350], groups=groups, eval_set=(x[350:450], y[350:450]))
    assert [a.get_params() for a in m.estimators_] == [dict(p, n_estimators=10) for p in configs]
    raw = m.decision_function(x[450:])
    base, phi = m.explain(x[450:], reference=x[:4])
    assert phi.shape == (50, 5)
    np.testing.assert_allclose(base+phi.sum(1), raw, atol=1.e-12)
    np.testing.assert_allclose(base, m.decision_function(x[:4]).mean(), atol=1.e-12)
    np.testing.assert_allclose(m.predict_proba(x[450:])[:, 1], 1./(1.+np.exp(-raw)))
    np.testing.assert_array_equal(m.predict(x[450:]), raw > 0.)
    with pytest.raises(ValueError):
        clone(m).fit(x, y, eval_set=None)


def test_zero_penalty_recovers_the_existing_axis_algorithm():
    x, y = sample()
    options = dict(max_depth=6, n_estimators=20, max_bins=63)
    a = EnergyBoost(**options, strength=0., feature_fraction=1.).fit(x, y)
    b = CycleBoost(**options, mode="axis").fit(x, y)
    np.testing.assert_array_equal(a.rules_, b.rules_)
    np.testing.assert_array_equal(a.values_, b.values_)
    np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))


@pytest.mark.parametrize("penalty", ["energy", "fee", "fresh"])
def test_retention_and_history(penalty):
    x, y = sample()
    groups = [0, 0, 1, 2, 2, 3, 4]
    fitted = EnergyBoost(n_estimators=80, patience=6, penalty=penalty).fit(
        x, y, eval_set=(x, 1-y), groups=groups)
    assert fitted.n_estimators_ == 1 and fitted.evaluated_ == 7
    replay = clone(fitted).set_params(n_estimators=1).fit(x, y, groups=groups)
    np.testing.assert_array_equal(fitted.energy_, replay.energy_)
    np.testing.assert_array_equal(fitted.levels_, replay.levels_)
    assert run.structure(fitted) == run.structure(replay)
    assert np.count_nonzero(fitted.energy_) == run.structure(fitted)["fields"]
    assert np.isclose(fitted.energy_.sum(), fitted.levels_[:, :, 7].sum())
    assert np.isclose(fitted.validation_curve_[0],
                      np.logaddexp(0., (2*y-1)*fitted.decision_function(x)).mean())


def test_explain_matches_exact_group_game_by_enumeration():
    x, y = sample()
    groups = np.array([0, 0, 1, 2, 2, 3, 3])
    model = EnergyBoost(n_estimators=20, max_depth=5).fit(
        x, np.where(y, "yes", "no"), groups=groups)
    base, phi = model.explain(x[:7], reference=x[99])
    def game(fields):
        return model.decision_function(np.where(np.isin(groups, fields), x[:7], x[99]))
    np.testing.assert_allclose(base, game([]), atol=1.e-12)
    for j in range(4):
        others = sorted(set(range(4))-{j})
        value = sum((game(s+(j,))-game(s))/(4*math.comb(3, k))
                    for k in range(4) for s in combinations(others, k))
        np.testing.assert_allclose(phi[:, j], value, atol=1.e-12)
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(x[:7]), atol=1.e-12)


@pytest.mark.parametrize("kw", [dict(strength=-1.), dict(penalty="none"),
                               dict(feature_fraction=0.), dict(random_state=True),
                               dict(logit_l2=np.nan), dict(l2=0.), dict(max_bins=257)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        EnergyBoost(**kw).fit(*sample())


def test_groups_and_constant_inputs():
    x, y = sample()
    model = EnergyBoost(n_estimators=3)
    with pytest.raises(ValueError):
        model.fit(x, y, groups=[1]*7)
    model.fit(np.ones_like(x), y)
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], y.mean())
    assert not model.energy_.any()


def test_paired_statistics_and_prefix_budget():
    assert tables.sign_p(0, 0) == 1.
    assert tables.sign_p(18, 0) == 2**-17
    assert tables.holm({"x": .03, "y": .01, "z": .031}) == {"x": .06, "y": .03, "z": .06}
    r = tables.compare([-1., -2., 1.e-14, 8.])
    assert r["ties"] == 1 and r["high1"] == pytest.approx(7/3)
    rows = {m: dict(paths=[dict(best=v) for v in (4, 3, 2, 2, 1, 1)],
                    clocks=[[1]*6, [1]*6]) for m in ledger.MODES}
    rows["energy"]["clocks"][0] = [2]*6
    result = ledger.choose(rows)
    assert result["cap"] == 4 and result["modes"]["energy"]["cpu"] == [0, 1]
    assert result["modes"]["catboost"]["cpu_best"] == [2]
    assert result["modes"]["energy"]["best"] == [4]
