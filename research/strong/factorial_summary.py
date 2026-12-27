"""Verify and summarize factorial.py. Use --write only when regenerating outputs."""
import argparse
from itertools import combinations, permutations
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student

from factorial import HERE, OLD, RUNS, META, CELLS, one, provenance, real_data

KEY=["task","repeat","B","seed","train_hash","test_hash"]
FACTORS="DLHS"
CODES=["x"+"".join(map(str,c)) for c in CELLS]


def checked(replay):
    assert json.loads(META.read_text(encoding="utf-8"))==provenance()
    data=pd.read_csv(RUNS)
    assert len(data)==5376 and not data.duplicated(KEY+["cell"]).any()
    assert np.isfinite(data.select_dtypes("number")).all().all()
    assert (data.slope>=0).all() and (data.B==128).all()
    for c,code in zip(CELLS,CODES):
        s=data[data.cell==code]
        assert len(s)==336 and (s[list(FACTORS)].values==np.array(c)).all()
    assert data.groupby(["task","repeat"]).size().eq(16).all()
    assert data.groupby(["task","cell"]).size().eq(8).all()
    prev=pd.read_csv(OLD/"real_runs.csv").query('series=="base"')
    cat=pd.read_csv(OLD/"real_cat_runs.csv").query('series=="base"')
    assert len(prev)==len(cat)==336
    base=data[data.cell=="x0000"].merge(prev,on=KEY,validate="1:1")
    assert len(base)==336
    for a,b,tol in [("raw","zero",1.e-12),("cal","cal_zero",1.e-8),
                    ("brier_raw","bs_zero",1.e-12),("brier_cal","bs_cal_zero",1.e-8),
                    ("splits","splits_zero",0.)]:
        err=(base[a]-base[b]).abs().max()
        print("anchor",a,err)
        assert err<=tol
    q=data.merge(cat[KEY+["std_full","std_cal"]],on=KEY,validate="m:1")
    assert len(q)==len(data)
    checks=0
    cardinalities={}
    for job in real_data.jobs():
        if job[0]!="base":
            continue
        _,task,r,B,x,y,tr,te,folds,seed=job
        if r==0:
            cardinalities[task]=max(len(np.unique(v)) for v in x.T)
        row=base[(base.task==task)&(base["repeat"]==r)].iloc[0]
        assert (row.seed==seed and row.B==B and real_data.index_hash(tr)==row.train_hash
                and real_data.index_hash(te)==row.test_hash)
        checks+=1
        if replay and (task,r) in {("adult",6),("wdbc",0),("thyroid",1),("mushroom",0)}:
            subset=data[(data.task==task)&(data["repeat"]==r)]
            fresh=pd.DataFrame(one(job))
            pd.testing.assert_frame_equal(fresh,subset.reset_index(drop=True),rtol=0.,atol=1.e-10)
            print("replay",task,r)
    assert checks==336
    print("calibration refinements",data.refined.sum())
    # Post hoc descriptive grouping. The estimator never reads this field.
    q["max_levels"]=q.task.map(cardinalities)
    assert q.max_levels.notna().all()
    return q


def paired(values):
    z=np.asarray(values,dtype=float)
    n=len(z)
    assert z.shape==(42,) and np.isfinite(z).all()
    mean=z.mean()
    se=z.std(ddof=1)/np.sqrt(n)
    half=student.ppf(.975,n-1)*se
    return dict(n=n,delta=mean,se=se,lo=mean-half,hi=mean+half,median=np.median(z),
                wins=int((z < -1.e-12).sum()),ties=int((abs(z)<=1.e-12).sum()),
                harm01=int((z>.01).sum()))


def contrasts(values):
    """values[i,j] is mean risk of study task i under DLHS binary code j."""
    n=values.shape[0]
    assert values.shape==(n,16)
    out={}
    for k in range(1,5):
        for factors in combinations(range(4),k):
            label="".join(FACTORS[j] for j in factors)
            weight=np.prod(2*np.array(CELLS)[:,factors]-1,axis=1)
            out[("contrast",label)]=values@weight/(2**(4-k))
    for j,key in enumerate(FACTORS):
        index=1<<(3-j)
        out[("first",key)]=values[:,index]-values[:,0]
        out[("last",key)]=values[:,15]-values[:,15-index]
        out[("shapley",key)]=np.zeros(n)
    for order in permutations(range(4)):
        mask=0
        for j in order:
            updated=mask|(1<<(3-j))
            out[("shapley",FACTORS[j])]+=(values[:,updated]-values[:,mask])/24.
            mask=updated
    out[("total","DLHS")]=values[:,15]-values[:,0]
    np.testing.assert_allclose(sum(out["shapley",j] for j in FACTORS),out["total","DLHS"],
                               rtol=0.,atol=1.e-14)
    # A two-level factorial contrast expansion must reconstruct all observed cells.
    restored=np.broadcast_to(values.mean(axis=1)[:,None],values.shape).copy()
    for (name,key),effect in out.items():
        if name=="contrast":
            idx=[FACTORS.index(j) for j in key]
            basis=np.prod(np.array(CELLS)[:,idx]-.5,axis=1)
            restored+=effect[:,None]*basis
    np.testing.assert_allclose(restored,values,rtol=0.,atol=1.e-13)
    return out


def describe(data):
    cols=["raw","cal","std_full","std_cal","train_loss","slope","splits","brier_raw","brier_cal"]
    tasks=data.groupby(["task","cell"],as_index=False)[cols].mean()
    tasks["max_levels"]=tasks.task.map(data.groupby("task").max_levels.first())
    tasks["binary_features_only"]=tasks.max_levels.le(2)
    assert len(tasks)==42*16
    means=tasks.groupby("cell",as_index=False)[cols].mean()
    pairs=[]
    effects=[]
    for metric in ("raw","cal"):
        frame=tasks.pivot(index="task",columns="cell",values=metric)[CODES]
        ref=tasks[["task","std_full","std_cal"]].drop_duplicates().set_index("task").loc[frame.index]
        for code in CODES:
            for name,v in [("std_cal",ref.std_cal),("std_full",ref.std_full),("anchor",frame.x0000)]:
                pairs.append(dict(metric=metric,cell=code,reference=name,**paired(frame[code]-v)))
        for (kind,label),values in contrasts(frame.to_numpy()).items():
            effects.append(dict(metric=metric,kind=kind,label=label,**paired(values)))
    both=tasks[["task","cell","binary_features_only","cal","std_cal"]].copy()
    both["gap"]=both.cal-both.std_cal
    card=both.groupby(["cell","binary_features_only"],as_index=False).agg(
        n=("task","size"),cal=("cal","mean"),std_cal=("std_cal","mean"),gap=("gap","mean"))
    binary=tasks.loc[tasks.binary_features_only].pivot(index="task",columns="cell",values="cal")
    assert len(binary)==4
    np.testing.assert_allclose(binary[CODES[::2]].values,binary[CODES[1::2]].values,rtol=0.,atol=1.e-10)
    return dict(tasks=tasks,cells=means,pairs=pd.DataFrame(pairs),effects=pd.DataFrame(effects),
                cardinality=card)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    outputs=describe(checked(args.replay))
    for key,frame in outputs.items():
        path=HERE/("factorial_"+key+".csv")
        if args.write:
            frame.to_csv(path,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path),rtol=0.,atol=1.e-12)
    print(outputs["cells"].round(6).to_string(index=False))
    print(outputs["effects"].query("kind=='shapley' or kind=='total'").round(6).to_string(index=False))


if __name__=="__main__":
    main()
