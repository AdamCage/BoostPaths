"""Development selection on 054 base only. Does not read fresh or sizes outcomes."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

from pathlib import Path
import sys
import argparse
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
from hashlib import sha256
import json

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"direction"
ROOT=HERE.parents[1]
sys.path.insert(0,str(OLD))
import real_data
from boostpaths import symmetric as model

LENGTHS=(128,256,512)
GRID=[model.Profile(d,m,b,512) for d,m,b in product([3,5,7],[3,12,36],[1.,3.])]
KEY=["task","repeat","train_hash","test_hash"]


def checksum(f):
    return sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def read(f):
    return pd.read_csv(f,keep_default_na=False,na_values=[""])


def sources():
    files=[HERE/"screen.py",HERE/"design.md",OLD/"real_data.py"]
    files.extend(ROOT/"src"/"boostpaths"/(name+".py") for name in
                 ["symmetric_kernel","direction","direction_kernel","direction_calibration"])
    digests={f.name:checksum(f) for f in files}
    # The independent path functions are frozen before adding the estimator wrapper.
    prefix=Path(model.__file__).read_text(encoding="utf-8").split("# Public estimators")[0].strip()
    digests["symmetric_path"]=sha256(prefix.encode()).hexdigest()
    return digests


def one(job):
    series,task,r,B,x,y,tr,te,folds,seed=job
    assert series=="base" and B==128 and folds
    y=y.astype(float)
    inputs=[(model.prepare(x[tr[a]]),y[tr[a]],x[tr[v]],v) for a,v in folds]
    inputs.append((model.prepare(x[tr]),y[tr],x[te],None))
    result=[]
    for j,cfg in enumerate(GRID):
        oof=np.full((B,len(LENGTHS)),np.nan)
        for k,(pref,t,q,v) in enumerate(inputs):
            draws=model.proposals(pref,cfg,seed+8192*k)
            fit=model.fit_path(pref,t,cfg,draws)
            assert np.max(np.diff(fit.stats[:,2]))<1.e-11
            if v is not None:
                oof[v]=fit.margins(q,LENGTHS)
        assert np.isfinite(oof).all()
        scores=fit.margins(x[te],LENGTHS)
        for l,length in enumerate(LENGTHS):
            a,b=model.calibration_params(oof[:,l],y[tr])
            z=scores[:,l]
            cal=a*z+b
            result.append(dict(task=task,repeat=r,B=B,seed=seed,
                     train_hash=real_data.index_hash(tr),test_hash=real_data.index_hash(te),
                     config=3*j+l,depth=cfg.depth,trials=cfg.trials,beta=cfg.beta,rounds=length,
                     raw=np.mean(np.logaddexp(0.,z)-y[te]*z),
                     loss=np.mean(np.logaddexp(0.,cal)-y[te]*cal),slope=a,intercept=b))
    return result


def summarize(rows,save=False):
    cat=read(OLD/"real_cat_runs.csv").query('series=="base"')
    d=rows.merge(cat[KEY+["seed","B","std_cal"]],on=KEY+["seed","B"],validate="m:1")
    assert len(d)==len(rows)==54*336 and not d.duplicated(KEY+["config"]).any()
    assert d.groupby(["task","config"]).size().eq(8).all() and d.task.nunique()==42
    tasks=d.groupby(["task","config"])[["loss","raw","std_cal"]].mean().reset_index()
    tasks["delta"]=tasks.loss-tasks.std_cal
    tasks["win"]=(tasks.delta<0).astype(int)
    cols=["config","depth","trials","beta","rounds"]
    table=tasks.groupby("config").agg(loss=("loss","mean"),raw=("raw","mean"),
        delta=("delta","mean"),sd=("delta","std"),wins=("win","sum")).reset_index()
    table=table.merge(rows[cols].drop_duplicates(),on="config",validate="1:1").sort_values(["loss","config"])
    mat=tasks.pivot(index="task",columns="config",values="loss")
    leave=(mat.sum(axis=0).to_numpy()[None,:]-mat)/41
    loo=leave.idxmin(axis=1)
    profile=int(table.iloc[0].config)
    choices=pd.DataFrame([dict(task=t,config=k,loss=mat.loc[t,k],fixed=mat.loc[t,profile],
                 std_cal=tasks[tasks.task==t].std_cal.iloc[0]) for t,k in loo.items()])
    cfg=replace(GRID[profile//3],rounds=LENGTHS[profile%3])
    print(table.head(10).round(6).to_string(index=False))
    print("Selected",cfg,"LOTO",choices.loss.mean(),choices.config.value_counts().to_dict())
    for name,value in [("screen_grid",table),("screen_loto",choices)]:
        path=HERE/(name+".csv")
        if save:
            value.to_csv(path,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(value.reset_index(drop=True),read(path),check_dtype=False,
                                          rtol=0.,atol=1.e-11)
    doc=dict(profile=asdict(cfg),config=profile,design=sources(),runs=checksum(HERE/"screen_runs.csv"))
    path=HERE/"screen_choice.json"
    if save:
        path.write_text(json.dumps(doc,indent=2)+"\n",encoding="utf-8")
    else:
        assert json.loads(path.read_text())==doc
    return cfg


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit",action="store_true")
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    file=HERE/"screen_runs.csv"
    if args.fit:
        start=perf_counter()
        before=sources()
        jobs=[job for job in real_data.jobs() if job[0]=="base"]
        results=[]
        with ProcessPoolExecutor(args.jobs) as pool:
            for i,chunk in enumerate(pool.map(one,jobs),1):
                results.extend(chunk)
                if i%24==0:
                    print(i,len(jobs),round(perf_counter()-start,1),flush=True)
        assert before==sources()
        pd.DataFrame(results).to_csv(file,index=False,lineterminator="\n")
    summarize(read(file),args.fit)
