"""Reproduce the deployed six-path estimator, including the encoding step."""
import numpy as np
import pytest

from boostpaths.loom_paths import LoomBoostEnsemble
from research.guarded247 import audit
from research.loom257 import data, ledger as l


@pytest.mark.skipif(not data.META.exists() or not l.FITS.exists(), reason="Needs data and evaluation")
@pytest.mark.parametrize("task", ["churn", "campaign", "amazon"])
def test_published_predictor(task):
    j = 0
    info = l.plan()["meta"][task][j]
    train, valid = [data.part(task, j, z, info) for z in range(2)]
    m = LoomBoostEnsemble().fit(*train, eval_set=valid, groups=info["groups_x"], cats=info["cats"])
    assert all(bool(est.encoder_.pairs_) == (task != "campaign") for est in m.estimators_)
    x, y = data.part(task, j, 2, info)
    expected = l.read(l.FITS)[task, j, "loom"]["results"]["mean"]
    score = audit.score(y, m.decision_function(x))
    for k in ("loss", "brier", "auc"):
        assert abs(score[k]-expected["score"][k]) < 1.e-12
    design = audit.match.design(task, train[0], x[:32], info["groups_x"])
    base, phi = m.explain(x[:32], reference=train[0][design.background])
    assert phi.shape == (32, len(set(info["groups_x"])))
    assert audit.match.compactness(phi)[0] == expected["display"]["size"]
    np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x[:32]), atol=1.e-10)
