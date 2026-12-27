"""Verify the development reference and, if requested, repeat selected fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import fresh_cat as fc
from fresh_cat import HERE, np, pd, expit, threadpool_limits
from fresh_data import jobs, b, index_hash
from real_data import jobs as old_jobs
from scipy.special import logit
from scipy.stats import t
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold


def split_checks(data):
    assert json.loads(fc.META.read_text()) == fc.sources()
    assert len(data)==168
    past = {(task, index_hash(np.sort(tr))) for _,task,_,B,_,_,tr,*_ in old_jobs() if B==128}
    assert len(past)==424
    # Additional overlap check against the unstratified series of the earlier review.
    archive=pd.read_csv(HERE.parent/"strategy_review/random_runs.csv",
                        usecols=["task","repeat","train_hash"]).set_index(["task","repeat"])
    assert len(archive)==168 and archive.index.is_unique
    now=set()
    seeds=set()
    for series,task,r,B,x,y,tr,te,folds,seed in data:
        i=b.NAMES.index(task)
        assert series=="fresh" and B==128 and 0<=r<4
        prior=np.random.default_rng(8157400+100*i+r).permutation(len(y))[:128]
        assert archive.loc[(task,r),"train_hash"]==index_hash(prior)
        past.add((task,index_hash(np.sort(prior))))
        # Independently reconstruct the chosen permutation and folds.
        expected=np.random.Generator(np.random.PCG64(np.random.SeedSequence([737631,i,r])))
        assert np.array_equal(expected.permutation(len(x)),np.r_[tr,te])
        assert np.array_equal(np.sort(np.r_[tr,te]),np.arange(len(y)))
        assert len(tr)==B and len(te)==len(y)-B and not np.intersect1d(tr,te).size
        assert seed==1373000000+32768*(4*i+r)
        seeds.update(seed+8192*k for k in range(4))
        now.add((task,index_hash(np.sort(tr))))
        if not folds:
            assert min(np.bincount(y[tr],minlength=2))<3
            continue
        cv=StratifiedKFold(3,shuffle=True,random_state=737631000+4*i+r)
        for (u,v),(train,valid) in zip(folds,cv.split(tr,y[tr]),strict=True):
            np.testing.assert_array_equal(u,train)
            np.testing.assert_array_equal(v,valid)
            assert not np.intersect1d(tr[u],tr[v]).size
            assert np.ptp(y[tr[u]]) and np.ptp(y[tr[v]])
        assert np.array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(B))
    assert len(seeds)==672
    print("New training sets",len(now),"prior sets",len(past),"matches",len(now&past))
    assert len(now)==168 and len(past)==592 and not now&past


def unit_checks():
    # The rare-class rule and a one-class Test should preserve both probability losses.
    x=np.arange(138*2,dtype=float).reshape(138,2)
    y=np.zeros(138,dtype=int)
    y[:2]=1
    row=fc.one(("fresh","test",0,128,x,y,np.arange(128),np.arange(128,138),[],1))
    for label in ("std_full","std_cal"):
        assert np.isnan(row["auc_"+label])
        np.testing.assert_allclose(row[label],-np.log1p(-2.5/129.),rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(row["bs_"+label],(2.5/129.)**2,rtol=0.,atol=1.e-14)
    z=np.tile([1.,-1.],64)
    assert fc.calibrate(z,(z<0).astype(float))[0]==0.
    assert fc.calibrate(z,(z>0).astype(float))[0]>1.


def load(data, partial=False):
    if partial:
        frame=pd.read_csv(fc.PART)
    else:
        results=pd.read_csv(fc.OUT)
        assert list(results.columns)==fc.COLUMNS and len(results)==168
        checks=pd.read_csv(fc.AUDIT)
        assert len(checks)==168
        frame=results.merge(checks,on=fc.KEYS,validate="1:1",how="outer",indicator=True)
        assert (frame._merge=="both").all()
    assert not frame.duplicated(fc.KEYS).any() and len(frame)>0
    hot=frame.set_index(fc.KEYS)
    valid={j[:4] for j in data}
    assert set(hot.index)<=valid
    if not partial:
        assert set(hot.index)==valid and len(frame.task.unique())==42
    for j in data:
        key=j[:4]
        if key not in hot.index:
            continue
        row=hot.loc[key]
        for k,v in fc.metadata(j).items():
            if k not in fc.KEYS:
                assert row[k]==v
        assert row.fold_hash==fc.fold_hash(j[-2])
        assert row.slope>=0 and np.isfinite(row.intercept) and row.seconds_cal>=row.seconds_full>=0
        assert row.refined in (0,1)
        if row.fallback:
            assert row.source=="constant" and row.slope==1 and row.intercept==0
            assert row.refined==0 and np.isnan(row.kkt) and np.isnan(row.coef_error)
            p=(row.n_positive+.5)/129
        else:
            assert row.source=="refit" and row.kkt<1.e-4 and row.coef_error<1.e-6
        for tag in ("std_full","std_cal"):
            assert np.isfinite(row[tag]) and row[tag]>=0 and 0<=row["bs_"+tag]<=1
            if row.fallback:
                y=j[5][j[7]]
                pred=np.full(len(y),p)
                np.testing.assert_allclose([row[tag],row["bs_"+tag]],
                    [log_loss(y,pred,labels=[0,1]),brier_score_loss(y,pred,pos_label=1)],atol=1.e-13,rtol=0.)
            auc=row["auc_"+tag]
            if row.n_eval_positive in (0,row.n_eval):
                assert np.isnan(auc)
            else:
                assert 0<=auc<=1
                if row.fallback or (tag=="std_cal" and row.slope==0):
                    assert auc==.5
                elif row.slope>0:
                    assert abs(auc-row.auc_std_full)<1.e-12
    print("Validated",len(frame),"rows, fallback",int(frame.fallback.sum()),
          "single-class test",int(frame.auc_std_cal.isna().sum()),
          "optimizer retry",int(frame.refined.sum()))
    print("Maximum KKT residual",frame.kkt.max(),"coefficient error",frame.coef_error.max())
    return frame


def replay(item):
    job,expected=item
    _,_,_,B,x,y,tr,te,folds,seed=job
    with threadpool_limits(1):
        if not folds:
            z=np.full(len(te),logit((y[tr].sum()+.5)/(B+1)))
            a,b0=1.,0.
        else:
            oof=np.full(B,np.nan)
            for k,(i,j) in enumerate([*((tr[a],tr[v]) for a,v in folds),(tr,te)]):
                model=fc.catboost.CatBoostClassifier(random_seed=int(seed+8192*k),
                    verbose=False,allow_writing_files=False,thread_count=1).fit(x[i],y[i])
                assert model.tree_count_==1000
                jx=x[j]
                raw=model.predict(jx,prediction_type="RawFormulaVal",thread_count=1)
                np.testing.assert_allclose(expit(raw),model.predict_proba(jx,thread_count=1)[:,1],
                                           atol=1e-14,rtol=0.)
                if k<3:
                    oof[folds[k][1]]=raw
                else:
                    z=raw
            a,b0=fc.refine(oof,y[tr])
        target=y[te]
        errors=[]
        for tag,logits in (("std_full",z),("std_cal",a*z+b0)):
            p=expit(logits)
            errors.extend([abs(log_loss(target,p,labels=[0,1])-expected[tag]),
                           abs(brier_score_loss(target,p,pos_label=1)-expected["bs_"+tag])])
            if np.ptp(target):
                errors.append(abs(roc_auc_score(target,logits)-expected["auc_"+tag]))
        assert np.isfinite(errors).all() and max(errors)<1.e-7
        return max(errors)


def refit(frame,data):
    chosen=set()
    for module in b.MODULES.values():
        chosen.add(("fresh",module.TASKS[0],0,128))
    extra=frame[(frame.refined==1)|(frame.fallback==1)]
    chosen.update(extra[fc.KEYS].itertuples(index=False,name=None))
    lookup=frame.set_index(fc.KEYS)
    entries=[(j,lookup.loc[j[:4]]) for j in data if j[:4] in chosen]
    assert len(entries)==len(chosen)
    with ProcessPoolExecutor(max_workers=2) as pool:
        worst=max(pool.map(replay,entries))
    print("Replayed",len(entries),"rows, max error",worst)


def summary(frame):
    task=frame.groupby("task").mean(numeric_only=True)
    stats=[]
    for metric,pre in (("logloss",""),("brier","bs_"),("auc","auc_")):
        x=task[pre+"std_cal"]
        y=task[pre+"std_full"]
        dif=(x-y).dropna()
        n=len(dif)
        h=t.ppf(.975,n-1)*dif.std(ddof=1)/np.sqrt(n)
        m=dif.mean()
        stats.append(dict(metric=metric,n=n,mean_cal=x.mean(),mean_full=y.mean(),
                          delta=m,low=m-h,high=m+h,wins=int(((dif if pre!="auc_" else -dif)<-1.e-12).sum())))
    return pd.DataFrame(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    unit_checks()
    data=list(jobs())
    split_checks(data)
    frame=load(data,args.partial)
    if args.replay or args.summary:
        assert not args.partial
        if args.replay:
            refit(frame,data)
        if args.summary:
            print(summary(frame).round(8).to_string(index=False))
