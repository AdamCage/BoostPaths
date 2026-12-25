"""Run with PYTHONPATH set to outputs/lgb-path after native/build.py."""
import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")
from boostpaths.penalty_oracle import has_patch
from boostpaths.penalty_engines import fit_paths

pytestmark = pytest.mark.skipif(not has_patch(), reason="requires BoostPaths ABI 1")


def fit(**settings):
    rng = np.random.default_rng(5151)
    X = rng.normal(size=(500, 7))
    y = (rng.uniform(size=500) < .24).astype(int)
    params = dict(objective="binary", verbosity=-1, learning_rate=.07, lambda_l2=3.,
                  num_threads=1, force_col_wise=True, use_missing=False, zero_as_missing=False,
                  is_enable_sparse=False, enable_bundle=False, trajectory_penalty=.5)
    params.update(settings)
    return X, y, lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=12)


def test_save_and_read(tmp_path):
    X, _, m = fit()
    path = tmp_path / "model.txt"
    m.save_model(str(path))
    assert "[trajectory_penalty: 0.5]" in path.read_text()
    m2 = lgb.Booster(model_file=str(path))
    np.testing.assert_array_equal(m.predict(X, num_threads=1), m2.predict(X, num_threads=1))


@pytest.mark.parametrize("p", [dict(use_missing=True), dict(is_enable_sparse=True),
                                dict(enable_bundle=True), dict(lambda_l1=3.0),
                                dict(bagging_freq=1, bagging_fraction=.5), dict(path_smooth=1.),
                                dict(objective="regression"), dict(trajectory_penalty=-1),
                                dict(trajectory_history=3)])
def test_mode_rejected(p):
    with pytest.raises(lgb.basic.LightGBMError):
        fit(**p)


def test_permutations_reproducible():
    X, y, _ = fit()
    def f(seed):
        return fit_paths("lightgbm", X, y, X, penalty=.5, history="shuffle", seed=seed, rounds=16)
    np.testing.assert_array_equal(f(1), f(1))
    assert not np.array_equal(f(1), f(2))


def test_explicit_zero_has_no_effect():
    _, _, a = fit(trajectory_penalty=0.)
    X, y, _ = fit()
    b = lgb.train(dict(objective="binary", verbosity=-1, learning_rate=.07, lambda_l2=3.,
                       num_threads=1, force_col_wise=True, use_missing=False, zero_as_missing=False,
                       is_enable_sparse=False, enable_bundle=False), lgb.Dataset(X, label=y),
                  num_boost_round=12)
    assert a.dump_model()["tree_info"] == b.dump_model()["tree_info"]
