"""Direct first-profile calls for all eligible D procedures on the synthetic pilot fixture."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS",
             "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"

from collections import Counter
import csv
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.symmetric import SymmetricBoost
from boostpaths.maxbias import MaxBiasBoost
from boostpaths.compact_six import CompactBoostSix
from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.lattice_paths import LatticePathBoost
from boostpaths.refit_paths import RefitPathBoost
from boostpaths.angle_paths.model import AnglePath
from boostpaths.shared_paths import SharedBoost
from boostpaths.cycle_paths import CycleBoost
from boostpaths.expression_paths import ExpressionBoost
from boostpaths.strand_paths import StrandBoost
from boostpaths.weave_paths import WeaveBoost

from .. import adapters
from ..pilot import fixture

SEED, ATOL = 266011, 1e-9
HERE = Path(__file__).resolve().parent
CAT = (1,3)
MIX = dict(n_estimators=192, random_state=SEED)
LEVEL = dict(n_estimators=512, max_depth=8, learning_rate=.05, l2=6.,
             max_bins=128, min_leaf=8, patience=50)
TABLE = dict(n_estimators=256, patience=50, random_state=SEED,
             strength=.2, feature_fraction=.8, min_leaf=3)
# Explicit reference calls, independent of adapters' model lookup and defaults.
SPECS = {
    "symmetric060":(SymmetricBoost,dict(seed=SEED,members=3,mode="base",adaptive=True)),
    "maxbias061":(MaxBiasBoost,dict(seed=SEED,rounds=256,calibrate=False,mode="max",
                                   fixed3=False,permutations=8)),
    "compact090":(CompactBoostSix,dict(**MIX,patience=50)),
    "adaptive131":(AdaptiveTableBoost,dict(**MIX,patience=50,mode="single")),
    "axis131":(AdaptiveTableBoost,dict(**MIX,patience=50,mode="axis")),
    "aligned198":(AlignedRouteBoost,dict(**MIX,alignment="refine")),
    "off198":(AlignedRouteBoost,dict(**MIX,alignment="off")),
    "pure231":(LatticePathBoost,dict(**MIX,mode="pure")),
    "axis237":(RefitPathBoost,dict(**MIX,mode="axis")),
    "refit238":(RefitPathBoost,dict(**MIX,mode="shrink")),
    "flat245":(AnglePath,dict(**LEVEL,mode="flat")),
    "shared249":(SharedBoost,dict(**LEVEL,mode="shared")),
    "axis252":(CycleBoost,dict(**LEVEL,mode="axis")),
    "common252":(CycleBoost,dict(**LEVEL,mode="common")),
    "cycle252":(CycleBoost,dict(**LEVEL,mode="cycle")),
    "clip252":(CycleBoost,dict(**LEVEL,mode="clip")),
    "local-4":(ExpressionBoost,dict(LEVEL,n_estimators=96,patience=24,max_depth=6,
                                  learning_rate=.10,seed=SEED,mode="local-4")),
    "strand261":(StrandBoost,dict(**TABLE,policy="strand")),
    "tree261":(StrandBoost,dict(**TABLE,policy="tree")),
    "weave262":(WeaveBoost,dict(**TABLE,policy="strand",kappa=.45,defer=True)),
    "bare262":(WeaveBoost,dict(**TABLE,policy="tree",kappa=.45,defer=True)),
}


def encode(train,rows):
    z=rows.copy()
    for j,col in enumerate(train.T):
        if j in CAT:
            counts=Counter(col)
            rank={v:i+1 for i,v in enumerate(sorted(counts,key=lambda v:(-counts[v],v)))}
            z[:,j]=[rank.get(v,0) for v in rows[:,j]]
        elif np.isnan(col).any():
            z[np.isnan(rows[:,j]),j]=np.nanmedian(col)
    return z


def calibrate(y,raw):
    def loss(p):
        a,b=p
        logits=a*raw+b
        d=expit(logits)-y
        value=np.sum(np.logaddexp(0.,logits)-y*logits)+2*((a-1)**2+b*b)
        return value,np.array([d@raw+4*(a-1),np.sum(d)+4*b])
    result=minimize(loss,[1.,0.],jac=True,method="L-BFGS-B",bounds=((0.,5.),(-5.,5.)))
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def reference(name,train,valid,x,v,stop):
    cls,params=SPECS[name]
    model=cls(**params)
    y,z=train["y"],valid["y"]
    if cls in (SymmetricBoost,MaxBiasBoost):
        model.fit(x,y)
    elif cls in (CompactBoostSix,AdaptiveTableBoost,AlignedRouteBoost,LatticePathBoost,RefitPathBoost):
        end=len(x)+int(stop.sum())
        model.fit(np.concatenate((x,v[stop])),np.concatenate((y,z[stop])),
                  validation_indices=np.arange(len(x),end))
    elif cls in (StrandBoost,WeaveBoost):
        model.fit(x,y,eval_set=(v,z),cats=CAT,entities=train["g"],validation_entities=valid["g"])
        return model,np.array([1.,0.])
    elif cls is ExpressionBoost:
        mask=np.ones(x.shape[1],dtype=bool)
        mask[list(CAT)]=False
        model.fit(x,y,eval_set=(v[stop],z[stop]),eligible=mask)
    else:
        model.fit(x,y,eval_set=(v[stop],z[stop]))
    return model,calibrate(z[~stop],model.decision_function(v[~stop]))


def prefix(model):
    if hasattr(model,"calibration_") and isinstance(model,(StrandBoost,WeaveBoost)):
        return [[int(path["kept"]) for path in side["paths"]] for side in model.calibration_]
    if hasattr(model,"rounds_"):
        return list(map(int,model.rounds_))
    if hasattr(model,"paths_"):
        return [len(p.values) for p in model.paths_]
    if isinstance(model,ExpressionBoost):
        return [model.best_iteration]
    return [int(model.n_estimators_)]


def check(name,profile):
    meta,train,valid,q=fixture()
    assert tuple(meta["cats"])==CAT
    x,v,test=[encode(train["x"],m) for m in (train["x"],valid["x"],q)]
    groups=np.unique(valid["g"])
    order=np.random.default_rng([SEED,260,0]).permutation(groups.size)
    early=set(groups[order%2==0])
    stop=np.array([k in early for k in valid["g"]])
    assert not np.any(test[:,1]) and stop.sum()==44
    model,coeff=reference(name,train,valid,x,v,stop)
    rounds,patience,j=profile
    actual=adapters.fit_one(name,meta,train,valid,rounds,patience,SEED,j)
    assert type(model) is type(actual.model) is SPECS[name][0]
    for k,value in SPECS[name][1].items():
        assert getattr(actual.model,k)==value,(name,k)
    np.testing.assert_array_equal(model.classes_,[0,1])
    np.testing.assert_array_equal(actual.model.classes_,[0,1])
    for key in ("n_features_in_","rounds_","weights_","best_iteration","n_estimators_",
                "validation_fold_","rules_","roots_","trees_","values_","thresholds_"):
        if hasattr(model,key):
            a,b=getattr(model,key),getattr(actual.model,key)
            if isinstance(a,(list,tuple)):
                for s,t in zip(a,b,strict=True):
                    np.testing.assert_array_equal(s,t)
            else:
                np.testing.assert_array_equal(a,b)
    lengths=prefix(model)
    assert lengths==prefix(actual.model)
    np.testing.assert_allclose(coeff,[actual.slope,actual.intercept],rtol=0.,atol=ATOL)
    raw_gap,final_gap,prob_gap=0.,0.,0.
    for source,prepared in ((train["x"],x),(valid["x"],v),(q,test)):
        np.testing.assert_array_equal(actual.design(source),prepared)
        raw=model.decision_function(prepared)
        measured=actual.model.decision_function(prepared)
        expected=raw*coeff[0]+coeff[1]
        forecast=actual.predict(source)
        np.testing.assert_allclose(measured,raw,rtol=0.,atol=ATOL)
        np.testing.assert_allclose(forecast,expected,rtol=0.,atol=ATOL)
        raw_gap=max(raw_gap,float(np.max(np.abs(raw-measured))))
        final_gap=max(final_gap,float(np.max(np.abs(expected-forecast))))
        p=expit(raw)
        if hasattr(model,"predict_proba"):
            scores=model.predict_proba(prepared)
            np.testing.assert_allclose(scores,np.c_[1-p,p],rtol=0.,atol=ATOL)
            np.testing.assert_allclose(scores,actual.model.predict_proba(prepared),rtol=0.,atol=ATOL)
            prob_gap=max(prob_gap,float(np.max(abs(scores[:,1]-p))))
    return dict(method=name,estimator=type(model).__name__,profile=json.dumps(profile),
                rows=len(x)+len(v)+len(q),prefix=json.dumps(lengths),
                input="exact",classes="exact",raw_max=raw_gap,calibrated_max=final_gap,
                probability_max=prob_gap if hasattr(model,"predict_proba") else None)


def main():
    before=time.process_time()
    cfg=json.loads((HERE.parent/"candidates.json").read_bytes())
    first={r["id"]:r["profiles"][0] for r in cfg["candidates"] if r["eligible"]}
    assert first.keys()==SPECS.keys() and len(first)==21
    with threadpool_limits(limits=1):
        rows=[check(name,first[name]) for name in SPECS]
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out=HERE/"direct.csv"
    data=stream.getvalue().encode()
    if out.exists():
        np.testing.assert_equal(out.read_bytes(),data)
    else:
        out.write_bytes(data)
    print("Independent first-profile checks",len(rows),"CPU",time.process_time()-before)


if __name__=="__main__":
    main()
