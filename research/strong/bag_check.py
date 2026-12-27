"""Audit the two-seed control on development data and aggregate paired task effects."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from bag import (np,pd,real_cat,b,catboost,base_jobs,inputs,threadpool_limits,HERE,
                 META,OLD,OUT,TEMP,KEY,TAGS,expit)
from boostpaths.direction_calibration import refine
from scipy.stats import t as student
from sklearn.metrics import roc_auc_score

SCORES = [p+k+"_"+s for k in TAGS for s in ("cal","full") for p in ("","bs_","auc_")]
TASKS = HERE/"bag_tasks.csv"
EFFECTS = HERE/"bag_effects.csv"


def reference(job):
    """Use a separate calibration solver and probability outputs from the raw trees."""
    _,task,r,B,x,y,tr,te,folds,_=job
    i=b.NAMES.index(task)
    vals=np.empty((B+len(te),2))
    with threadpool_limits(1):
        for d in (0,1):
            for k,(a,v) in enumerate([*((tr[a],tr[v]) for a,v in folds),(tr,te)]):
                clf = catboost.CatBoostClassifier(
                    random_seed=b.model_seed(i,r,d,k),verbose=False,thread_count=1,
                    allow_writing_files=False)
                clf.fit(x[a],y[a])
                assert clf.tree_count_==1000
                pv = clf.predict_proba(x[v],thread_count=1)
                assert np.all(pv>0.)
                idx = folds[k][1] if k<3 else np.arange(B,len(vals))
                vals[idx,d] = np.log(pv[:,1])-np.log(pv[:,0])
    result = {}
    for j,k in enumerate(TAGS):
        z=vals[:,j] if j<2 else vals.mean(axis=1)
        slope,offset=refine(z[:B],y[tr])
        target=y[te].astype(float)
        for suffix,score in [("full",z[B:]),("cal",slope*z[B:]+offset)]:
            p=expit(score)
            name=k+"_"+suffix
            result[name]=-np.mean(target*np.log(p)+(1.-target)*np.log1p(-p))
            result["bs_"+name]=np.mean((target-p)**2)
            result["auc_"+name]=roc_auc_score(target,score)
    return (task,r),result


def audit(rows,jobs,partial):
    assert json.loads(META.read_text())==inputs()
    assert len(jobs)==336 and not rows.duplicated(KEY).any()
    assert np.isfinite(rows[SCORES]).all().all()
    meta=pd.DataFrame([real_cat.metadata(job) for job in jobs]).set_index(KEY)
    saved=rows.set_index(KEY)
    assert not len(saved.index.difference(meta.index))
    pd.testing.assert_frame_equal(saved[meta.columns],meta.loc[saved.index],check_dtype=False)
    assert (rows.fallback==0).all() and (rows.n_eval_positive<rows.n_eval).all()
    assert (rows.n_eval_positive>0).all()
    if not partial:
        assert len(rows)==len(meta) and rows.groupby("task").size().eq(8).all()
    seen=set()
    for row in rows.itertuples():
        i=b.NAMES.index(row.task)
        assert row.second_seed == b.model_seed(i,row.repeat,1,0)
        for d,seed in enumerate((row.seed,row.second_seed)):
            for k in range(4):
                s=seed+8192*k
                assert s==b.model_seed(i,row.repeat,d,k) and s not in seen
                seen.add(s)
    print("Distinct CatBoost fits",len(seen))
    assert (rows.bag_full <= .5*(rows.std_full+rows.second_full)+1.e-12).all()
    assert np.isfinite(rows.filter(regex="^(slope|intercept|kkt)_")).all().all()
    assert rows.filter(like="slope_").min().min()>=0.
    kkt=rows.filter(like="kkt_").max().max()
    print("KKT maximum",kkt)
    print("Refinements",rows.filter(like="refined_").sum().to_dict())
    assert kkt<1.e-4
    old=pd.read_csv(OLD/"real_cat_runs.csv").query('series=="base"').set_index(KEY)
    old=old.loc[saved.index]
    assert saved.train_hash.equals(old.train_hash) and saved.test_hash.equals(old.test_hash)
    errors=(saved[real_cat.SCORE]-old[real_cat.SCORE]).abs().max()
    print("Std replay absolute deviations",errors.to_dict())
    assert errors.max() < 1.e-7


def summarize(rows):
    tasks=rows.groupby("task",as_index=False)[SCORES].mean()
    assert len(tasks)==42
    effects=[]
    for metric,prefix,sign in [("logloss","",1),("brier","bs_",1),("auc","auc_",-1)]:
        for suffix in ("cal","full"):
            label=lambda k:k+"_"+suffix
            vals=lambda k:tasks[prefix+label(k)]
            tasks[prefix+label("mean_risk")]=.5*(vals("std")+vals("second"))
            for k in TAGS[:2]+("mean_risk",):
                a,c=vals("bag"),vals(k)
                diff=sign*(a-c)
                n=len(diff)
                mu=diff.mean()
                se=diff.std(ddof=1)/np.sqrt(n)
                width=student.ppf(.975,n-1)*se
                loo=(n*mu-diff)/(n-1)
                effects.append(dict(metric=metric,left=label("bag"),right=label(k),
                    mean_left=a.mean(),mean_right=c.mean(),n=n,delta=mu,se=se,low=mu-width,high=mu+width,
                    median=diff.median(),wins=(diff < -1.e-12).sum(),ties=(abs(diff)<=1.e-12).sum(),
                    harm01=(diff>.01).sum(),fraction_harm01=(diff>.01).mean(),
                    best=diff.min(),worst=diff.max(),loo_min=loo.min(),loo_max=loo.max()))
    return tasks,pd.DataFrame(effects)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--partial",action="store_true")
    mode.add_argument("--save",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags")
    rows=pd.read_csv(TEMP if args.partial else OUT)
    jobs=list(base_jobs())
    audit(rows,jobs,args.partial)
    if args.replay:
        lookup=rows.set_index(KEY)
        subset=[job for job in jobs if job[1:3] in lookup.index]
        test=[subset[i] for i in np.linspace(0,len(subset)-1,num=4,dtype=int)]
        with ProcessPoolExecutor(max_workers=4) as pool:
            errors=[max(abs(lookup.loc[key,k]-v) for k,v in fresh.items())
                    for key,fresh in pool.map(reference,test)]
        print("Independent probabilities and root calibration", [j[1:3] for j in test],errors)
        assert max(errors)<1.e-7
    if args.partial:
        return
    tasks,effects=summarize(rows)
    for result,path in [(tasks,TASKS),(effects,EFFECTS)]:
        if args.save:
            result.to_csv(path,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=0.,atol=1.e-11)
    print(effects.query('metric=="logloss" or left=="bag_cal" and right=="std_cal"').round(7).to_string(index=False))


if __name__=="__main__":
    main()
