"""Frozen mechanism trial. See simulation_plan.md. Run from repository root."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
from boostpaths.maxbias import MaxBiasBoost

HERE = Path(__file__).resolve().parent
LAWS = ("null","linear","interaction")
REPEATS = 64
MODES = ("fb","gate","max")
WINDOWS = {"first":slice(0,1), "early":slice(1,128), "middle":slice(128,384),
           "late":slice(384,512), "all":slice(0,512)}
PARTS = {"root":slice(0,1), "deeper":slice(1,3)}


def draw(law, repeat):
    def rng(stream):
        return np.random.default_rng([610933,LAWS.index(law),repeat,stream])
    def logits(x):
        if law == "null":
            return np.zeros(len(x))
        if law == "linear":
            return 1.2*x[:,0]+.9*x[:,1]
        return 1.5*np.where((x[:,0]>0)==(x[:,1]>0),1.,-1.)
    x=rng(0).standard_normal((128,12))
    y=(rng(1).random(len(x))<expit(logits(x))).astype(np.int64)
    xt=rng(2).standard_normal((2048,12))
    seed=int(rng(3).integers(1<<30))
    return x,y,xt,logits(xt),seed


def fit(x,y,mode,seed):
    return MaxBiasBoost(mode=mode, seed=seed, rounds=512, calibrate=False).fit(x,y)


def summaries(trace):
    assert trace.shape==(3,512,3,5) and np.isfinite(trace).all()
    result=[]
    for window,trees in WINDOWS.items():
        for part,levels in PARTS.items():
            w=trace[:,trees,levels,:].reshape(-1,5)
            v=w[w[:,3]>0.]
            assert len(v)>0
            m,b,a,k,se=v.T
            assert np.all((k>=1)&(k<=3)) and np.all(se>=0.)
            if part=="root":
                assert len(w)==len(v) and np.all(k==3)
            alpha=np.maximum(0.,1.-np.divide(b,m,out=np.zeros_like(b),where=m>1.e-12))
            alpha[m<=1.e-12]=0.
            np.testing.assert_allclose(a,alpha,atol=1.e-10,rtol=0.)
            result.append(dict(window=window,part=part,used=len(v),mean_candidates=k.mean(),
                               M=m.mean(),b=b.mean(),corrected=(m-b).mean(),mean_alpha=a.mean(),
                               zero=np.mean(a==0),gate_zero_here=np.mean(m<=1.e-12),
                               extra_zero=np.mean((a==0)&(m>1.e-12)),mean_mc_se=se.mean()))
    return result


def one(key):
    law,repeat=key
    x,y,xt,truth,seed=draw(law,repeat)
    assert np.ptp(y)==1
    key=dict(law=law,repeat=repeat,seed=seed)
    digest=sha256(x.astype("<f8").tobytes()+y.astype("i1").tobytes()
                  +xt.astype("<f8").tobytes()+truth.astype("<f8").tobytes()).hexdigest()
    p=expit(truth)
    def loss(z):
        return float(np.mean(np.logaddexp(0.,z)-p*z))
    stats=dict(**key,sha256=digest,positives=int(y.sum()),bayes=loss(truth))
    traces=[]
    for mode in MODES:
        model=fit(x,y,mode,seed)
        z=model.raw_margin(xt)
        assert np.isfinite(z).all() and z.shape==truth.shape
        stats["loss_"+mode]=loss(z)
        stats["excess_"+mode]=loss(z)-stats["bayes"]
        stats["brier_"+mode]=np.mean((expit(z)-p)**2+p*(1.-p))
        training=model.raw_margin(x)
        stats["train_"+mode]=np.mean(np.logaddexp(0.,training)-y*training)
        tr=model.trace_
        valid=tr[:,:,:,3]>0
        stats["zero_"+mode]=np.mean(tr[:,:,:,2][valid]==0.)
        if mode=="fb":
            first=tr[:,0,0,0].copy()
        else:
            np.testing.assert_allclose(tr[:,0,0,0],first,atol=1.e-12,rtol=0.)
        if mode=="max":
            traces=[dict(**key,**row) for row in summaries(model.trace_)]
            if repeat<4:
                # A power-of-two change of units preserves the proposed gaps exactly.
                scale=np.exp2(np.arange(12)-6)
                other=fit(x*scale,y,mode,seed)
                shift=float(np.max(abs(other.raw_margin(xt*scale)-z)))
                gap=float(np.max(abs(model.trace_-other.trace_)))
                assert max(shift,gap)<1.e-10
                stats.update(invariance_margin=shift,invariance_trace=gap)
    for metric in ("loss","brier","train"):
        for ref in ("fb","gate"):
            stats[metric+"_max_minus_"+ref]=stats[metric+"_max"]-stats[metric+"_"+ref]
    return stats,traces


def aggregate(runs,trace):
    assert len(runs)==3*REPEATS and len(trace)==len(runs)*len(WINDOWS)*len(PARTS)
    assert runs.sha256.nunique()==len(runs)
    assert not trace.duplicated(["law","repeat","window","part"]).any()
    rows=[]
    def record(law,window,part,metric,values):
        a=np.asarray(values,dtype=float)
        assert len(a)==REPEATS and np.isfinite(a).all()
        se=a.std(ddof=1)/np.sqrt(len(a))
        width=t.ppf(.975,len(a)-1)*se
        rows.append(dict(law=law,window=window,part=part,metric=metric,n=len(a),
                         mean=a.mean(),se=se,low=a.mean()-width,high=a.mean()+width))
    for law in LAWS:
        sub=runs[runs.law==law]
        assert set(sub["repeat"])==set(range(REPEATS))
        for col in ("invariance_margin","invariance_trace"):
            f=sub[sub["repeat"]<4][col]
            assert len(f)==4 and np.isfinite(f).all() and f.max()<1.e-10
        for metric in sub:
            if metric.startswith(("loss_","brier_","excess_","train_","zero_")) or metric=="bayes":
                record(law,"final","ensemble",metric,sub[metric])
        u=trace[trace.law==law]
        for window in WINDOWS:
            for part in PARTS:
                v=u[(u.window==window)&(u.part==part)]
                assert set(v["repeat"])==set(range(REPEATS))
                np.testing.assert_allclose(v.M-v.b,v.corrected,atol=1.e-12)
                np.testing.assert_allclose(v.gate_zero_here+v.extra_zero,v.zero,atol=1.e-12)
                for col in ("used","mean_candidates","M","b","corrected","mean_alpha","zero",
                            "gate_zero_here","extra_zero","mean_mc_se"):
                    record(law,window,part,col,v[col])
        z=u[u.part=="root"].pivot(index="repeat",columns="window",values="corrected")
        record(law,"late_minus_first","root","corrected",z.late-z["first"])
    return pd.DataFrame(rows)


def main(workers,check):
    paths=[HERE/("simulation_"+suffix+".csv") for suffix in ("runs","trace","summary")]
    if check:
        runs,trace,summary=[pd.read_csv(p,keep_default_na=False,na_values=[""]) for p in paths]
        pd.testing.assert_frame_equal(aggregate(runs,trace),summary,check_exact=False,
                                      atol=1.e-12,rtol=1.e-12)
        for row in runs.itertuples():
            x,y,xt,truth,seed=draw(row.law,row.repeat)
            assert seed==row.seed and y.sum()==row.positives
            assert row.sha256==sha256(x.astype("<f8").tobytes()+y.astype("i1").tobytes()
                               +xt.astype("<f8").tobytes()+truth.astype("<f8").tobytes()).hexdigest()
    else:
        keys=[(law,j) for law in LAWS for j in range(REPEATS)]
        with ProcessPoolExecutor(workers) as pool:
            result=list(pool.map(one,keys))
        runs=pd.DataFrame([s for s,_ in result])
        trace=pd.DataFrame([r for _,block in result for r in block])
        summary=aggregate(runs,trace)
        for data,path in zip((runs,trace,summary),paths):
            data.to_csv(path,index=False,lineterminator="\n")
    print(summary[((summary.metric=="corrected")&(summary.part=="root"))|
                  summary.metric.str.startswith("loss_max_minus_")].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    main(args.workers,args.check)
