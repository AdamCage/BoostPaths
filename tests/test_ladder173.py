"""Regression checks for the fixed six-path ladder."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

pytest.importorskip("numba")
from boostpaths.fork_table import ForkTableBoost, PATHS
from boostpaths.ladder_fork import LadderForkBoost, settings


def test_settings_are_nested():
    assert settings("original") == PATHS
    rate, ladder, local = map(settings, ("rate", "ladder", "local"))
    for j in (0, 1, 5):
        assert PATHS[j] == rate[j] == ladder[j] == local[j]
    for j in (2, 3, 4):
        assert rate[j][:2] == PATHS[j][:2] and rate[j][3:] == PATHS[j][3:]
        assert rate[j][1:] == ladder[j][1:]
        assert ladder[j][:4] == local[j][:4] and ladder[j][5:] == local[j][5:]
        assert local[j][4] is False
    assert [int(np.prod(p[0])) for p in ladder[2:5]] == [4, 16, 32]


def test_original_and_shared_paths():
    rng = np.random.default_rng(814)
    x = rng.normal(size=(1300, 7))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(int)
    valid = np.arange(124)
    m = ForkTableBoost(n_estimators=7, random_state=27).fit(x, y, validation_indices=valid)
    for name in ("original", "rate", "ladder", "local"):
        model = clone(LadderForkBoost(profile=name, n_estimators=7, random_state=27))
        with pytest.raises(NotFittedError):
            model.predict(x[:2])
        model.fit(x, y, validation_indices=valid)
        for k in (0, 1, 5):
            np.testing.assert_array_equal(m.validation_curves_[k], model.validation_curves_[k])
        if name == "original":
            np.testing.assert_array_equal(m.decision_function(x), model.decision_function(x))
        bias, group = model.explain(x[:11], reference=x[22], groups=np.arange(7) % 4)
        np.testing.assert_allclose(bias+group.sum(axis=1), model.decision_function(x[:11]), atol=1e-12)


@pytest.mark.parametrize("kw", [dict(n_estimators=0), dict(profile="invalid"), dict(random_state=False)])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        LadderForkBoost(**kw).fit(np.zeros((10, 4)), np.arange(10) % 2)
