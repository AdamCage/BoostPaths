import numpy as np
import pytest

from research.matched164 import run as controls


@pytest.mark.parametrize("library", controls.match.LIBS)
def test_recording_path_losses_preserves_original_predictor(library):
    rng = np.random.default_rng(164)
    x = rng.standard_normal((500, 7))
    y = (rng.random(500) < .5+.2*np.sign(x[:, 1]*x[:, 3])).astype(int)
    args = library, 164011, x, y, np.arange(100, 500), np.arange(100), 6
    m, info, losses = controls.train(*args)
    reference, expected = controls.old.train(*args)
    assert info == expected
    np.testing.assert_array_equal(m.decision_function(x), reference.decision_function(x))
    settings = controls.old.bench.configs(library, 400, 164011)
    for config, length, value in zip(settings, expected["rounds"], losses, strict=True):
        _, curve = controls.old.bench.baselines._train(library, config, x[100:], y[100:], 6, (x[:100], y[:100]))
        assert curve[length-1] == value
    m.weights = controls.entropy_weights(losses, controls.SLACK)
    assert np.dot(m.weights, losses) <= min(losses)+controls.SLACK+1e-12
    assert np.all(np.isfinite(m.decision_function(x)))
