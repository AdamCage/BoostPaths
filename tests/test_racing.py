"""Prediction, prefix and workload invariants of the large-table classifier."""
from types import SimpleNamespace
import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.paired import PairedTableBoost
from boostpaths.racing import RacingTableBoost, _promotion


def test_small_is_paired_with_original_labels():
    x = np.random.default_rng(42).normal(size=(140, 5))
    y = np.where(x[:, 0] > x[:, 1], "A", "B")
    racing = RacingTableBoost(n_estimators=5, pilot=2)
    model = clone(racing).fit(x, y)
    control = PairedTableBoost(n_estimators=5).fit(x, y)
    assert not model.local_ and model.index_ is None
    np.testing.assert_array_equal(model.predict_proba(x), control.predict_proba(x))
    np.testing.assert_array_equal(model.predict(x), control.predict(x))
    for k in (0, -2, True, 2.5):
        with pytest.raises(ValueError, match="pilot"):
            racing.set_params(pilot=k).fit(x, y)


def test_promotion_ignores_anchor_tail_and_charges_for_uncertainty():
    paths = [SimpleNamespace(validation_loss_=np.array([.6,.5,.1])) for _ in range(6)]
    paths[4].validation_loss_[1] = .499
    assert _promotion(paths, 2, 10) is None
    assert _promotion(paths, 2, 1000) == 4


def test_racing_curves_and_exact_local_game():
    x = np.random.default_rng(42).random((21000, 5))
    y = ((x[:,0]*15).astype(int)+(x[:,1]*15).astype(int)) % 2
    v = np.arange(17000,21000)
    model = RacingTableBoost(n_estimators=6, pilot=3, random_state=8).fit(x,y,validation_indices=v)
    control = PairedTableBoost(random_state=8)
    for i, curve in enumerate(model.validation_curves_):
        expected = control._path(i, len(curve), 17000, x[:17000], y[:17000], (x[v],y[v]))
        np.testing.assert_array_equal(curve, expected)
    assert model.local_ and model.choice_["pair"] == (0,1)
    assert model.n_pairs_ == 6 and model.promoted_ is None
    np.testing.assert_array_equal(model.evaluated_, [6,3,3,3,3,6])
    np.testing.assert_array_equal(model.rounds_ > 0, model.weights_ > 0)
    assert model.weights_.sum() == pytest.approx(1.)
    z = x[:9].copy() + .00001
    ref = x[543]
    groups = np.array([0,1,1,0,1])
    start, phi = model.explain(z, groups=groups, reference=ref)
    logits = model.decision_function(z)
    a = model.decision_function(np.where(groups==0,z,ref))
    b = model.decision_function(np.where(groups==1,z,ref))
    np.testing.assert_allclose(start, model.decision_function(ref[None])[0], atol=1e-10)
    np.testing.assert_allclose(phi[:,0], (a-b+logits-start)/2, atol=1e-10)
    np.testing.assert_allclose(phi[:,1], (b-a+logits-start)/2, atol=1e-10)
    assert np.max(abs(logits-model.base_.decision_function(z))) > .2
    model.fit(x[:180], y[:180])
    assert not model.local_ and model.radii_ is None and model.choice_ is None


def test_parity_can_win_on_large_data_without_an_index():
    rng = np.random.default_rng(53)
    x = 2*rng.integers(0,2,(21000,8))-1
    # Center explicitly at zero so each sign split represents one bit.
    x[8500:17000] = -x[:8500]
    x[19000:] = -x[17000:19000]
    y = (np.prod(x, axis=1)>0).astype(int)
    model = RacingTableBoost(n_estimators=6, pilot=3, random_state=8)
    model.fit(x,y,validation_indices=np.arange(17000,21000))
    assert not model.local_ and model.n_pairs_==0
    assert model.promoted_==2 and model.evaluated_[2]==9
    assert model.weights_[2]>.99
    np.testing.assert_array_equal(model.predict(x),y)
    np.testing.assert_array_equal(model.decision_function(x),model.base_.decision_function(x))
