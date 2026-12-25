"""057 rejects incomplete or incompatible inputs even without training a model."""

import pytest
import numpy as np

from boostpaths import adaptive_analysis as a, adaptive_run as run


def test_names_and_seeds():
    run.design()
    assert len(set(run.METHODS)) == 17
    assert len(set(run.base.grid())) == 384
    seeds = {
        run.CFG[k] + 100 * i + r
        for k in ("sample_seed", "model_seed")
        for i in range(len(run.w.WORLDS))
        for r in range(run.w.REPS)
    }
    assert len(seeds) == 768 and min(seeds) > 56_900_000


def test_empty_block():
    with pytest.raises(ValueError):
        a.validate([])
    with pytest.raises(ValueError, match="history"):
        a.validate([dict(world="null", repeat=0, rows=[], warnings=[])])


def test_changes_limited_by_training_balance():
    for k in (0, 1, 7, 32, 64):
        y = np.arange(128) < k
        _, eps, tau = run.adaptive.settings(y, "adaptive")
        u = 1.0 - (1.0 - 2.0 * k / 128) ** 2
        assert eps == pytest.approx(0.1 + 0.75 * u * u)
        assert tau == pytest.approx(0.25 + 0.75 * u)
    assert a.GATE["right"] == run.base.CONFIG["primary"]["right"]
    assert a.GATE["rare_margin"] == 0.001
