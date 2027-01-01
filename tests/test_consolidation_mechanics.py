"""Mechanistic diagnostics on synthetic model records only."""
import numpy as np
import pytest

pytest.importorskip("numba")
from research.consolidation import mechanism_checks as mech


def test_nested_weights_and_missing_cell():
    rows = [dict(task="A",family="a",n=1.),dict(task="A",family="a",n=3.),
            dict(task="B",family="a",n=6.),dict(task="C",family="c",n=8.)]
    assert mech.average(rows,"n")==6.
    rows[0]["n"]=None
    assert mech.average(rows,"n") is None


def test_first_separation_of_structure_and_amplitude():
    base=dict(fill=np.zeros(2),cuts=np.array([.5, .5]),ends=[1,2],start=.1,
              features=np.array([[0,-1,-1]]*4),borders=np.array([[0,-1,-1]]*4),
              values=np.array([[0.,-.1,.2]]*4))
    a={k:np.copy(v) for k,v in base.items()}
    a["features"][2,0]=1
    a["values"][2,2]=.3
    assert mech.common_prefix(a,base)["first_amplitude"] is None
    a["values"][1,2]=.3
    d=mech.common_prefix(a,base)
    assert d==dict(initial_delta=0.,prefix=2,first_amplitude=2,equal_structures=3,total=4)
    a["cuts"][0]=.6
    with pytest.raises(ValueError,match="cuts"):
        mech.common_prefix(a,base)


def test_expression_count_and_pair_invariants():
    r=dict(fold=0,family="toy",task="toy",cpu=.2,wall=.3,method="local-4",decision={},
           structure=dict(rounds=2,tried=3,splits=5,arities=[1,2,1,1],arithmetic_roots=1))
    v=mech.structural(r)
    assert v["per_tree"]==2.5 and v["four"]==1 and v["paired"] is None
    with pytest.raises(ValueError,match="arity"):
        mech.structural(dict(r,method="local-2"))
    r.update(method="axis252",structure=dict(rounds=1,splits=3,paired=2))
    with pytest.raises(ValueError,match="pair"):
        mech.structural(r)
    assert mech.structural(dict(r,method="common252"))["paired"]==2


def test_synthetic_oblique_applicability():
    base=dict(n=5,formula=.3,axis=.5,linear_grid=.4)
    ros=dict(base,law="ros",oblique=.3,mismatch=0,shift_mismatch=0)
    radial=dict(base,law="radial",segment=[True,True,False])
    a,b=mech.geometry([ros,ros,radial])
    assert a["oblique"]==.3 and a["n"]==10 and a["segment_checks"] is None
    assert b["oblique"] is None and b["segment_checks"]==1 and b["mismatch"] is None


def _grid():
    # Exact cancellation of all one-variable effects for the sign of a product.
    a = np.r_[np.arange(-6,0),np.arange(1,7)]
    return np.array(np.meshgrid(a,a,[-2.,2.])).reshape(3,-1).T


def _stump(x,y,mode):
    return mech.ix.ExpressionBoost(mode=mode,n_estimators=1,max_depth=1,seed=mech.ix.SEED
        ).fit(x,y,eligible=mech.ix.eligibility(x))


def test_noise_and_duplicates():
    x=np.repeat(_grid(),2,axis=0)
    y=np.arange(len(x))%2
    for mode in ("axis-local","local-2"):
        model=_stump(x,y,mode)
        assert model.trees_[0,0]==-1
        np.testing.assert_array_equal(model.decision_function(x),0.)
    for arm in ("standard","length","curvature","adaptive","shrink","prior"):
        start,model=mech.tr.fit_model(arm,x,y)
        assert start==0. and (model.features==-1).all()
        np.testing.assert_array_equal(model.margin(x),0.)


def test_one_cut_irrelevant_fields_and_scale():
    x=_grid()
    y=(x[:,0]>0.).astype(int)
    model=_stump(x,y,"local-2")
    assert tuple(model.trees_[0,:2])==(0,0)
    np.testing.assert_array_equal(model.decision_function(x)>0,y)
    scaled=x*np.array([1024.,.125,2.])
    for arm in ("standard","length","curvature","adaptive","shrink","prior"):
        start,original=mech.tr.fit_model(arm,x,y)
        after,changed=mech.tr.fit_model(arm,scaled,y)
        assert start==after
        np.testing.assert_array_equal(original.features,changed.features)
        np.testing.assert_array_equal(original.margin(x),changed.margin(scaled))


def test_interaction_without_marginal_signal():
    x=_grid()
    y=(x[:,0]*x[:,1]>0.).astype(int)
    np.testing.assert_array_equal(_stump(x,y,"axis-local").decision_function(x),0.)
    model=_stump(x,y,"local-2")
    # A product and a ratio have identical sign here, so one must not require
    # a specific operation or call successful classification formula recovery.
    assert model.trees_[0,0]>0
    np.testing.assert_array_equal(model.decision_function(x)>0,y)
    np.testing.assert_array_equal(x[:,0]/x[:,1]>0,y)
    with pytest.raises(ValueError,match="positive"):
        mech.ix.ratio_identity(x[:,:2],0.)


def test_same_newton_jump_at_identical_stump():
    x=_grid()
    y=(x[:,0]>0.).astype(int)
    args=dict(mech.ix.CONFIG,max_depth=1,n_estimators=1)
    local=mech.ix.ExpressionBoost(mode="axis-local",**args).fit(x,y)
    for mode in ("axis","common","cycle"):
        level=mech.ix.CycleBoost(mode=mode,**args).fit(x,y)
        assert level.levels_[0,0,8]==1 and level.levels_[0,0,9]==0
        np.testing.assert_allclose(local.decision_function(x),level.decision_function(x),
                                   atol=1e-12,rtol=0.)


def test_anchor_tie_and_robust_veto():
    x=_grid()
    y=(x[:,0]*x[:,1]>0.).astype(int)
    args=dict(mech.ix.CONFIG,max_depth=1,n_estimators=1)
    nominal=mech.ix.CycleBoost(mode="common",**args).fit(x,y)
    robust=mech.ix.CycleBoost(mode="cycle",**args).fit(x,y)
    a,b=nominal.levels_[0,0],robust.levels_[0,0]
    np.testing.assert_array_equal(a[[1,2,11,12,13,21,22]],b[[1,2,11,12,13,21,22]])
    assert a[6]==0. and a[11]==6 and a[9]==1 and b[9]==0
    assert 0.<b[13]<nominal.fee_<b[12]
    # All marginal gains tie. The first anchor is now unrelated to the pair.
    u=x[:,[2,0,1]]
    reordered=mech.ix.CycleBoost(mode="common",**args).fit(u,y)
    assert reordered.levels_[0,0,8]==0
    np.testing.assert_array_equal(reordered.decision_function(u),0.)


def test_fixed_and_free_fit_summaries():
    row=dict(fold=0,family="toy",task="toy",cpu=.2,wall=.3)
    base=dict(row,method="axis238",detail=dict(structure="a"))
    paths=[dict(occupied=8,accepted=7,saved=.3),dict(occupied=12,accepted=5,saved=.7)]
    fixed=dict(row,method="frozen238",detail=dict(structure="a",paths=paths))
    free=dict(row,method="shrink238",detail=dict(structure="b",paths=paths))
    a,b,c=mech.field_rows([base,fixed,free])
    assert a["accepted"] is None and a["changed"] is None
    assert b["changed"]==0 and c["changed"]==1
    assert b["occupied"]==20 and b["accepted"]==12 and b["saved"]==1.
