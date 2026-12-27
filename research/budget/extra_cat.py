"""Additional OOF selection baseline. See extra_design.md."""
from panel import HERE, ROOT, digest, jobs
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import argparse
import json
import numpy as np
import pandas as pd
import fresh_cat as cat

CONFIG=[{},dict(depth=3),dict(depth=3,iterations=512,learning_rate=.04),
        dict(depth=6,iterations=512,learning_rate=.04)]


def fit(x,y,xt,folds,seed):
    if not folds:
        v=np.full((4,len(xt)),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        return 0,v,v,[np.nan]*4
    oof=np.empty((4,len(y)))
    for i,params in enumerate(CONFIG):
        for k,(a,b) in enumerate(folds):
            model=cat.catboost.CatBoostClassifier(**params,thread_count=1,random_seed=seed+k*8192,
                         verbose=False,allow_writing_files=False).fit(x[a],y[a])
            oof[i,b]=model.predict(x[b],prediction_type="RawFormulaVal",thread_count=1)
    losses=(np.logaddexp(0.,oof)-oof*y).mean(axis=1)
    chosen=int(np.argmin(losses))
    raw,cal=[],[]
    for i,params in enumerate(CONFIG):
        a,b=cat.calibrate(oof[i],y)[:2]
        model=cat.catboost.CatBoostClassifier(**params,thread_count=1,random_seed=seed+3*8192,
                          verbose=False,allow_writing_files=False).fit(x,y)
        z=model.predict(xt,prediction_type="RawFormulaVal",thread_count=1)
        raw.append(z)
        cal.append(a*z+b)
    return chosen,raw,cal,losses


def one(item):
    _,_,_,_,x,y,tr,te,folds,seed=item
    with cat.threadpool_limits(limits=1):
        chosen,raw,cal,losses=fit(x[tr],y[tr],x[te],folds,seed)
    row=dict(**cat.metadata(item),fold_hash=cat.fold_hash(folds),chosen=chosen)
    for i in range(4):
        row["oof"+str(i)]=losses[i]
        row["loss"+str(i)]=cat.metrics(y[te],cal[i],"ll")["ll"]
    row.update(cat.metrics(y[te],cal[chosen],"selected"))
    row["raw"]=cat.metrics(y[te],raw[chosen],"ll")["ll"]
    return row


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers",type=int,default=5)
    items=list(jobs())
    meta=cat.sources()
    for path in [HERE/name for name in ("extra_design.md","extra_cat.py","panel.py")]:
        meta["sha256_lf"][path.relative_to(ROOT).as_posix()]=digest(path)
    meta_path=HERE/"extra_inputs.json"
    out=HERE/"extra.csv"
    start=perf_counter()
    old={}
    if out.exists():
        assert json.loads(meta_path.read_text())==meta
        for row in pd.read_csv(out,float_precision="round_trip").to_dict("records"):
            old[cat.key(row)]=row
    else:
        meta_path.write_text(json.dumps(meta,indent=2)+"\n")
    with ProcessPoolExecutor(arg.parse_args().workers) as pool:
        futures={pool.submit(one,j):j[:4] for j in items if j[:4] not in old}
        for f in as_completed(futures):
            row=f.result()
            assert cat.key(row)==futures[f]
            old[futures[f]]=row
            if len(old)%8==0 or len(old)==1:
                cat.write(pd.DataFrame([old[j[:4]] for j in items if j[:4] in old]),out)
                print(len(old),"/",len(items),round(perf_counter()-start,1),"s",flush=True)
    assert len(old)==len(items)
