"""Node competition, branch continuation, six-path integration and exact witness."""
from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.compact_six import CompactBoostSix
from boostpaths.geometry import GeometryBoost, _supports
from boostpaths.geometry_six import GeometryBoostSix
from research.geometry110 import panel


@pytest.mark.parametrize("task", ["nested_xor", "branches"])
def test_continue_after_geometry_and_select_separate_children(task):
    seed = 110011
    x,y,*_ = panel.load_split(task,seed)
    active = panel.active_columns(task,seed)
    m = GeometryBoost(n_estimators=1,random_state=seed).fit(x,y)
    tree = m.estimators_[0]
    if task == "nested_xor":
        assert tree.kind[0] in (4,5)
        assert set(tree.columns[0,:2]) == set(active[:2])
        assert set(tree.columns[1:3,0]) == set(active[2:])
        terminal = clone(m).set_params(terminal=True).fit(x,y).estimators_[0]
        np.testing.assert_array_equal(terminal.kind[1:],0)
    else:
        np.testing.assert_array_equal(tree.kind[:3], [1,2,3])
        assert tree.columns[0,0] == active[0]
        assert set(tree.columns[1,:2]) == set(active[3:])
        assert set(tree.columns[2,:2]) == set(active[1:3])


@pytest.mark.parametrize("support,depth", [(3,3),(4,3),(5,5),(8,4)])
def test_support_cap_and_ordinary_thresholds(support, depth):
    x,y,*_ = panel.load_split("nested_xor",110012)
    model = GeometryBoost(depth=depth,support=support,n_estimators=3).fit(x,y)
    for t in model.estimators_:
        for i in np.flatnonzero(t.kind):
            cols = set()
            while True:
                cols.update(t.columns[i,:t.arity[i]])
                if i == 0:
                    break
                i = (i-1)//2
            assert len(cols) <= support
    a, phi = model.explain(x[:9], reference=x[31])
    np.testing.assert_allclose(a+phi.sum(1), model.decision_function(x[:9]), atol=1e-12)


def test_support_sampling_without_enumerating_high_dimensions():
    active = np.arange(1200)
    candidates = _supports(active, np.random.default_rng(42), 150)
    assert candidates.shape == (396,4)
    assert len(set(map(tuple,candidates))) == 396
    for v in candidates:
        assert np.all(np.diff(v[v!=-1])>0)


def test_checked_validation_and_single_model_prefix():
    x,y,*_ = panel.load_split("circle",110011)
    m = GeometryBoost(n_estimators=7,random_state=5,patience=2)
    with pytest.raises(NotFittedError):
        m.decision_function(x[:3])
    val = np.arange(500)
    m.fit(x,y,validation_indices=val)
    assert m.rounds_ == int(np.argmin(m.validation_loss_))+1
    fresh = clone(m).set_params(n_estimators=m.rounds_).fit(x,y)
    np.testing.assert_array_equal(m.decision_function(x[:24]),fresh.decision_function(x[:24]))
    for v in ([0,0],[1.5],[-3],[len(y)]):
        with pytest.raises(ValueError):
            clone(m).fit(x,y,validation_indices=v)


@pytest.mark.parametrize("bad", [dict(depth=9),dict(depth=4,support=3),dict(penalty=-1),
                                  dict(guard=1),dict(families="invalid"),dict(limit=0)])
def test_geometry_bad_parameters(bad):
    with pytest.raises(ValueError):
        GeometryBoost(**bad).fit([[1.],[2.],[3.],[4.]], [0,1,1,0])


def test_six_paths_match_other_five_and_brute_force_grouped_game():
    x,y,*_ = panel.load_split("branches",110011)
    x,y = x[:400],np.where(y[:400],"A","B")
    v = np.arange(75)
    new = GeometryBoostSix(n_estimators=8, random_state=11).fit(x,y,validation_indices=v)
    old = CompactBoostSix(n_estimators=8, random_state=11).fit(x,y,validation_indices=v)
    for j in (0,1,2,4,5):
        np.testing.assert_array_equal(new.validation_curves_[j], old.validation_curves_[j])
        np.testing.assert_array_equal(new.estimators_[j].decision_function(x),
                                      old.estimators_[j].decision_function(x))
    assert isinstance(new.estimators_[3], GeometryBoost)
    groups = np.arange(x.shape[1])%3
    q, ref = x[:6], x[8]
    base, phi = new.explain(q,reference=ref,groups=groups)
    brute = np.zeros_like(phi)
    for order in permutations(range(3)):
        raw = np.tile(ref,(len(q),1))
        pred = new.decision_function(raw)
        for j in order:
            raw[:,groups==j] = q[:,groups==j]
            nxt = new.decision_function(raw)
            brute[:,j] += (nxt-pred)/6
            pred = nxt
    np.testing.assert_allclose(phi,brute,atol=1e-12)
    np.testing.assert_allclose(base+phi.sum(1),new.decision_function(q),atol=1e-12)
    assert set(new.predict(q)).issubset({"A","B"})
