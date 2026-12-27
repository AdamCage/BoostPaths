"""Independent public API replays for the locked development study, no experiment import."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from hashlib import sha256
from pathlib import Path
import pickle
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from boostpaths.symmetric import CalibratedSymmetricBoost, SymmetricBoost, Profile
from boostpaths.direction_calibration import refine
import fresh_data

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"direction"))
import real_data

# family, table, repeat, adaptive branch, separate manual OOF/refine replay
CASES=(
    ("base","adult",0,False,True),
    ("base","tictactoe",5,True,True),
    ("base","cleveland",7,True,False),
    ("base","sonar",1,False,False),
    ("fresh","mammography",0,False,False),
    ("fresh","votes",2,True,False),
    ("fresh","wdbc",1,False,False),
    ("fresh","maintenance",3,True,False),
)
MODES=("base","penalty","matched","angle","shuffle")
REPORT=HERE/"public_check.csv"
VALUES=["raw_ll","cal_ll","raw_brier","cal_brier","raw_auc","cal_auc"]
ERRORS=["score_error","coef_error","manual_score_error","manual_coef_error","manual_logit_error"]
KEY=["series","task","repeat","adaptive","mode"]


def digest(indices):
    return sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()


def profile(x,adaptive):
    binary=adaptive and all(len(set(col))<=2 for col in x.T)
    return Profile(7,12,1.,512,.04,True) if binary else Profile(3,3,1.,512,.04,True)


def cases():
    targets={s[:3] for s in CASES}
    data={}
    for source in (real_data,fresh_data):
        for j in source.jobs():
            if j[:3] not in targets:
                continue
            assert j[:3] not in data
            data[j[:3]]=j
    assert set(data)==targets and len(data)==8
    for s,t,r,adapt,manual in CASES:
        _,_,_,B,x,y,a,b,folds,seed=data[(s,t,r)]
        assert len(a)==B==128 and len(b)>=32 and not np.intersect1d(a,b).size
        assert bool(folds)==(np.bincount(y[a],minlength=2).min()>=3)
        if folds:
            assert len(folds)==3
            np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(B))
            for u,v in folds:
                np.testing.assert_array_equal(np.sort(np.r_[u,v]),np.arange(B))
        yield s,t,r,adapt,manual,x[a],y[a],x[b],y[b],folds,seed,digest(a),digest(b)


def raw_ensemble(paths,x):
    """Traverse each member directly, independent of the public margin implementation."""
    assert len(paths)==3
    predictions=[]
    for path in paths:
        z=np.full(len(x),path.init)
        assert len(path.splits)==512
        for cols,cuts,values in zip(path.splits,path.cuts,path.values,strict=True):
            use=(cols>=0)
            n=int(use.sum())
            assert use[:n].all()
            right=x[:,cols[use]]>cuts[use]
            leaf=right @ (1 << np.arange(n))
            z+=values[leaf]
        predictions.append(z)
    return np.mean(predictions,axis=0)


def scores(y,z,zc):
    p,q=expit(z),expit(zc)
    return np.array([log_loss(y,p,labels=[0,1]),log_loss(y,q,labels=[0,1]),
                     brier_score_loss(y,p),brier_score_loss(y,q),
                     roc_auc_score(y,z),roc_auc_score(y,zc)])


def manual_check(x,y,xt,yt,folds,seed,adaptive,mode,z,zc,coef,expected):
    """Build the four uncalibrated ensembles separately, without the wrapper."""
    oof=np.full(len(y),np.nan)
    for k,(a,v) in enumerate([*folds,(np.arange(len(y)),None)]):
        # Reconstruct the binary routing rule here and force the resulting fixed profile.
        fitted=SymmetricBoost(seed=seed+8192*k,profile=profile(x[a],adaptive),
                              mode=mode,members=3).fit(x[a],y[a])
        query=x[v] if v is not None else xt
        raw=raw_ensemble(fitted.paths_,query)
        np.testing.assert_allclose(raw,fitted.decision_function(query),atol=1.e-12,rtol=0.)
        if v is not None:
            oof[v]=raw
    assert np.isfinite(oof).all()
    np.testing.assert_allclose(raw,z,atol=1.e-12,rtol=0.)
    a,b=refine(oof,y)
    oracle=a*raw+b
    errors=(np.max(abs(scores(yt,raw,oracle)-expected)),
            np.max(abs(coef-[a,b])),np.max(abs(zc-oracle)))
    assert np.isfinite(errors).all() and errors[0]<1.e-7 and max(errors[1:])<1.e-6
    return errors


def measure(case,mode):
    series,task,r,adaptive,manual,x,y,xt,yt,folds,seed,train_hash,test_hash=case
    model=CalibratedSymmetricBoost(mode=mode,seed=seed,adaptive=adaptive)
    t0=perf_counter()
    model.fit(x,y,folds=folds)
    fit_s=perf_counter()-t0
    assert model.profile_==profile(x,adaptive)
    assert model.fallback_==bool(not folds)
    zc=model.decision_function(xt)
    proba=model.predict_proba(xt)
    np.testing.assert_allclose(proba[:,1],expit(zc),atol=1.e-14,rtol=0.)
    np.testing.assert_array_equal(model.predict(xt),zc>0)
    if folds:
        assert len(model.paths_)==3
        z=np.mean([p.margins(xt,[512])[:,0] for p in model.paths_],axis=0)
        np.testing.assert_allclose(model.coef_[0]*z+model.coef_[1],zc,atol=1.e-12,rtol=0.)
    else:
        z=np.full(len(xt),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        assert not model.paths_
        np.testing.assert_allclose(zc,z,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(proba[:,1],(y.sum()+.5)/129.,atol=1.e-14,rtol=0.)
    packed=pickle.dumps(model,protocol=5)
    np.testing.assert_array_equal(pickle.loads(packed).decision_function(xt),zc)
    query=xt[:32]
    times=[]
    for _ in range(11):
        t0=perf_counter()
        model.predict_proba(query)
        times.append(1000*(perf_counter()-t0))
    return dict(series=series,task=task,repeat=r,adaptive=adaptive,manual=manual,mode=mode,
                train_hash=train_hash,test_hash=test_hash,seed=seed,n_positive=int(y.sum()),
                n_eval=len(yt),fallback=int(not folds),depth=model.profile_.depth,
                slope=model.coef_[0],offset=model.coef_[1],
                fit_s=fit_s,predict32_ms=np.median(times),pickle_bytes=len(packed),
                **dict(zip(VALUES,scores(yt,z,zc),strict=True))),z,zc,model.coef_


def read_tables():
    frames=[]
    for family,n in (("base",336),("fresh",168)):
        frame=pd.read_csv(HERE/(family+"_runs.csv"),keep_default_na=False,na_values=[""])
        assert len(frame)==n and (frame.series==family).all() and (frame.B==128).all()
        frames.append(frame)
    ref=pd.concat(frames).set_index(["series","task","repeat"])
    assert ref.index.is_unique
    return ref


def compare(row,ref):
    target=ref.loc[(row["series"],row["task"],row["repeat"])]
    for k in ("seed","n_positive","n_eval","train_hash","test_hash","fallback"):
        assert target[k]==row[k]
    name=("adapt_" if row["adaptive"] else "")+row["mode"]
    if not row["fallback"]:
        if row["adaptive"]:
            assert (row["depth"]==7)==bool(target.binary)
        dcoef=max(abs(target["slope_"+name]-row["slope"]),
                  abs(target["offset_"+name]-row["offset"]))
    else:
        assert row["slope"]==1. and row["offset"]==0.
        dcoef=0.
    expected=np.array([target[k+name] for k in ("","cal_","bs_","bs_cal_","auc_","auc_cal_")])
    error=np.max(abs(expected-np.array([row[k] for k in VALUES])))
    assert error<1.e-10 and dcoef<1.e-10
    return expected,error,dcoef


def collect(ref):
    batch=list(cases())
    _,_,_,_,_,x,y,xt,_,folds,seed,*_=batch[0]
    with threadpool_limits(limits=1):
        for mode in MODES:
            CalibratedSymmetricBoost(seed=seed,mode=mode).fit(x,y,folds=folds).predict_proba(xt[:32])
        for i,case in enumerate(batch):
            for mode in np.roll(MODES,i):
                row,z,zc,coef=measure(case,mode)
                expected,error,dcoef=compare(row,ref)
                errors=(np.nan,)*3
                if row["manual"]:
                    errors=manual_check(*case[5:11],case[3],mode,z,zc,coef,expected)
                row.update(dict(zip(ERRORS,[error,dcoef,*errors],strict=True)))
                yield row
            print("Checked",case[:3],flush=True)


def audit(frame,ref):
    assert len(frame)==40 and not frame.duplicated(KEY).any()
    assert set(frame[KEY].itertuples(index=False,name=None))=={
        (*case[:4],mode) for case in CASES for mode in MODES}
    assert frame.manual.sum()==10 and frame.fallback.sum()==5
    assert (frame.depth==7).sum()==10
    assert frame.loc[frame.manual,ERRORS].notna().all().all()
    assert frame.loc[~frame.manual,ERRORS[2:]].isna().all().all()
    for row in frame.to_dict("records"):
        _,err,dcoef=compare(row,ref)
        assert abs(err-row["score_error"])<1.e-14 and abs(dcoef-row["coef_error"])<1.e-14
    assert frame.manual_score_error.max()<1.e-7 and frame.manual_logit_error.max()<1.e-6
    assert frame.manual_coef_error.max()<1.e-6
    print(frame[ERRORS].max().to_string())
    print(frame[(frame.fallback==0)&(frame.depth==3)].groupby("mode")[
        ["fit_s","predict32_ms","pickle_bytes"]].median().round(6).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--save",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args=p.parse_args()
    ref=read_tables()
    if args.save or args.replay:
        out=pd.DataFrame(collect(ref))
        audit(out,ref)
        if args.save:
            out.to_csv(REPORT,index=False,lineterminator="\n")
        else:
            old=pd.read_csv(REPORT)
            for k in VALUES+["offset","slope"]:
                np.testing.assert_allclose(out.set_index(KEY)[k].sort_index(),
                                           old.set_index(KEY)[k].sort_index(),rtol=0.,atol=1.e-10)
    else:
        audit(pd.read_csv(REPORT),ref)
