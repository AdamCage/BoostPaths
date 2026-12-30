"""Audit addresses computed in Python against the compiled predictors."""
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.mixed_subtree import MixedSubtreeBoost
from boostpaths.partition_table import _encode
from boostpaths.subtree_trace import trace


@pytest.mark.parametrize("schedule", ("half", "plain", "mixed"))
@pytest.mark.parametrize("constant", (False,True))
def test_addresses(schedule,constant):
    rng = np.random.default_rng(187)
    x = rng.normal(size=(500,7)) if not constant else np.zeros((500,7))
    m = MixedSubtreeBoost(n_estimators=6,schedule=schedule).fit(x,np.arange(len(x))%2)
    for row in x[:3]:
        bias, parts = trace(m,row)
        assert len(parts)==sum(m.rounds_)
        assert bias+sum(t.contribution for t in parts) == pytest.approx(m.decision_function(row[None])[0],abs=1e-12)
        for t in parts:
            _,cuts,_,trees = m.estimators_[t.path]
            tree = trees[t.tree]
            grid = _encode(row[None],cuts)
            assert t.address == tree.indices(grid)[0]
            assert t.increment == tree.values[t.address]
            assert all(0 <= d.branch < d.arity and len(d.bins)==len(d.columns) for d in t.decisions)
            if constant:
                assert not t.decisions and not t.continues


def test_bad_row():
    m = MixedSubtreeBoost(n_estimators=1)
    with pytest.raises(NotFittedError):
        trace(m,[1.])
    m.fit(np.ones((10,2)),np.arange(10)%2)
    for row in ([1.],[np.nan,1.],[[1.,2.]]):
        with pytest.raises(ValueError):
            trace(m,row)
