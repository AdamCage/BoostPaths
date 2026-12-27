"""Descriptive warm-process costs for complete prediction procedures, B=128."""
import run
import real_cat
from run import db, np, pd, HERE, expit
from time import perf_counter
from threadpoolctl import threadpool_limits
import pickle
import platform
import json
from importlib.metadata import version


def cat(x,y,folds,seed):
    def fit(a,k):
        return real_cat.catboost.CatBoostClassifier(
            random_seed=seed+k*8192,thread_count=1,verbose=False,allow_writing_files=False
        ).fit(x[a],y[a])
    def score(m,v):
        return m.predict(v,prediction_type="RawFormulaVal",thread_count=1)
    oof = np.empty(len(y))
    for k,(i,j) in enumerate(folds):
        oof[j]=score(fit(i,k),x[j])
    a,b=real_cat.cv_affine(oof,y)
    m=fit(np.arange(len(y)),3)
    return (m,a,b),lambda v:expit(a*score(m,v)+b)


def bench(job,method):
    _,task,r,B,x,y,tr,te,folds,seed=job
    x,y,v,t=x[tr],y[tr],x[te],y[te]
    start=perf_counter()
    if method=="std_cal":
        model,predict=cat(x,y,folds,seed)
    else:
        model=db.CalibratedDirectionBoost(seed=seed,strength=float(method=="cal_direction"))
        model.fit(x,y,folds=folds)
        predict=lambda v:model.predict_proba(v)[:,1]
    result=dict(task=task,repeat=r,B=B,p=x.shape[1],method=method,fit_s=perf_counter()-start)
    p=predict(v)
    result["loss"]=np.mean(-t*np.log(p)-(1-t)*np.log1p(-p))
    result["bytes"]=len(pickle.dumps(model,protocol=5))
    for n in (1,128):
        assert len(v)>=n
        test=v[:n]
        times=[]
        for _ in range(51):
            start=perf_counter()
            predict(test)
            times.append(perf_counter()-start)
        result["ms_"+str(n)]=1000*np.median(times)
    return result


def main():
    methods=["cal_zero","cal_direction","std_cal"]
    jobs=[j for j in run.real_data.jobs() if j[0]=="base" and j[1] in
          ["maintenance","cleveland","thyroid"] and j[2]<3]
    assert len(jobs)==9
    records=[]
    with threadpool_limits(1):
        for m in methods:
            bench(jobs[0],m)
        for job in jobs:
            for m in np.roll(methods,job[2]):
                row=bench(job,m)
                records.append(row)
                print(row["task"],m,round(row["fit_s"],4),flush=True)
    s=pd.DataFrame(records)
    import summarize
    data=summarize.observed()[1].set_index(["task","repeat"])
    for row in records:
        actual=data.loc[(row["task"],row["repeat"]),row["method"]]
        assert abs(actual-row["loss"])<1.e-10
    print(s.groupby("method")[["fit_s","ms_1","ms_128","bytes"]].median())
    meta=dict(python=platform.python_version(),processor=platform.processor(),
              versions={k:version(k) for k in ("numpy","scipy","numba","catboost",
                                                 "pandas","scikit-learn","matplotlib")})
    (HERE/"cost_meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    s.to_csv(HERE/"cost_runs.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    main()
