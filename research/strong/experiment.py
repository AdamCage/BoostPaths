"""Matched logistic boosting runs on development tasks only. See design.md."""
import screen
from screen import model as m, np, pd, HERE, OLD, read, checksum, ROOT
from screen import argparse, json, ProcessPoolExecutor, perf_counter
import warnings

from sklearn.metrics import roc_auc_score
from scipy.special import expit
from boostpaths.direction import CalibratedDirectionBoost
import fresh_data
import real_data
import sim_data

KEY=["series","task","repeat","B","p"]
ADAPT="adapt_"
MODES=m.MODES
REFERENCES={"matched":"penalty","angle":"base","shuffle":"base"}


def signature():
    files=[HERE/f for f in ["experiment.py","profile_lock.md","screen_choice.json","fresh_data.py"]]
    files.extend([OLD/"sim_data.py",ROOT/"src/boostpaths/symmetric.py"])
    env=screen.sources()
    doc=json.loads((HERE/"screen_choice.json").read_text())
    assert doc["design"]==env and doc["profile"]==screen.asdict(m.SELECTED)
    assert doc["runs"]==checksum(HERE/"screen_runs.csv")
    env.update({f.name:checksum(f) for f in files})
    return env


def validate(paths):
    for k in MODES:
        for path,base in zip(paths[k],paths["base"]):
            assert np.array_equal(path.splits[:16],base.splits[:16])
            assert np.array_equal(path.values[:16],base.values[:16])
            assert np.isfinite(path.stats).all() and np.diff(path.stats[:,2]).max()<1.e-11
    for a,b in REFERENCES.items():
        for left,right in zip(paths[a],paths[b]):
            err=abs(left.stats[:,0]-right.stats[:,0])
            assert not np.any((err>1.e-11)&(left.stats[:,3]==0)&(left.stats[:,0]>0))


def audit(paths,x):
    """Diagnostics for the final fit on its own Train, averaging logits after each step."""
    results={}
    norms={}
    for key,models in paths.items():
        steps=np.arange(1,len(models[0].values)+1)
        z=sum(model.margins(x,steps) for model in models)/len(models)
        diffs=np.diff(z,axis=1)[:,15:]
        norms[key]=np.sqrt(np.mean(diffs**2,axis=0))
        results["rms_mean_"+key]=norms[key].mean()
        results["rms_member_"+key]=np.mean([p.stats[16:,0].mean() for p in models])
        results["train_"+key]=np.mean([p.stats[-1,2] for p in models])
        results["rate_"+key]=np.mean([p.stats[16:,1].mean() for p in models])
        results["structure_"+key]=np.mean([np.mean(np.any(
                (p.splits[16:]!=b.splits[16:]) | (p.cuts[16:]!=b.cuts[16:]),axis=1))
                for p,b in zip(models,paths["base"])])
    for key,ref in REFERENCES.items():
        results["mean_abs_norm_diff_"+key]=np.mean(abs(norms[key]-norms[ref]))
    return results


def train(x,y,xt,folds,seed):
    """The evaluation labels and conditional probabilities are not arguments."""
    names=[tag+mode for tag in ("","one_",ADAPT) for mode in MODES]
    pred={}
    info=dict(fallback=int(not folds),steps=0,max_norm_error=0.,miss=0,backtrack=0,refines=0,
              binary=0,binary_inner=0)
    if not folds:
        assert min(y.sum(),len(y)-y.sum())<3
        z=np.full(len(xt),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        for key in names+["old"]:
            pred[key]=pred["cal_"+key]=z
        return pred,info
    folds=m._folds(x,y,seed,folds)
    oof={k:np.full(len(y),np.nan) for k in names}
    for k,(a,v) in enumerate([*folds,(np.arange(len(y)),None)]):
        X,Y=x[a],y[a]
        query=x[v] if v is not None else xt
        profiles=[m.SELECTED]
        if m.choose_profile(X,m.SELECTED,True)==m.BINARY:
            profiles.append(m.BINARY)
            info["binary" if v is None else "binary_inner"]+=1
        z={}
        for profile in profiles:
            paths=m._fit_group(X,Y,seed+8192*k,profile,3,MODES,17,1.)
            validate(paths)
            for key,vals in paths.items():
                margins=np.stack([q.margins(query,[profile.rounds])[:,0] for q in vals])
                if profile==m.SELECTED:
                    z[key]=margins.mean(axis=0)
                    z["one_"+key]=margins[0]
                z[ADAPT+key]=margins.mean(axis=0)
                info["backtrack"]+=sum(int(p.stats[:,3].sum()) for p in vals)
            for left,right in REFERENCES.items():
                for p,q in zip(paths[left],paths[right]):
                    errors=abs(p.stats[16:,0]-q.stats[16:,0])
                    info["steps"]+=len(errors)
                    info["max_norm_error"]=max(info["max_norm_error"],errors.max())
                    info["miss"]+=int((errors>1.e-11).sum())
            if v is None and profile==m.SELECTED:
                info.update(audit(paths,X))
        if v is not None:
            for name in names:
                oof[name][v]=z[name]
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always")
        for key in names:
            assert np.isfinite(oof[key]).all()
            slope,intercept=m.calibration_params(oof[key],y)
            info["slope_"+key]=slope
            info["offset_"+key]=intercept
            pred[key]=z[key]
            pred["cal_"+key]=slope*z[key]+intercept
        old=CalibratedDirectionBoost(seed=seed,strength=0.).fit(x,y,folds=folds)
        assert all("Refining affine" in str(e.message) for e in events)
        info["refines"]=len(events)
    pred["old"]=old.model_.decision_function(xt)
    pred["cal_old"]=old.decision_function(xt)
    return pred,info


def one(job):
    family,task,r,B,x,y,tr,te,folds,seed=job
    group=None
    if family=="sim":
        p=x
        x,y,xt,target,group,folds,seed=sim_data.draw(task,r,B,p)
        record=dict(train_hash="",test_hash="",n_group=group.sum(),test_rate=target.mean())
    else:
        assert len(tr)==B and len(te)>0 and not len(np.intersect1d(tr,te))
        x,y,xt,target=x[tr],y[tr],x[te],y[te]
        p=x.shape[1]
        record=dict(train_hash=real_data.index_hash(tr),test_hash=real_data.index_hash(te))
    x,y=m._data(x,y,False)
    target=target.astype(float)
    start=perf_counter()
    pred,info=train(x,y,xt,folds,seed)
    result=dict(series=family,task=task,repeat=r,B=B,p=p,seed=seed,n_positive=int(y.sum()),
                n_eval=len(xt),**record,seconds=perf_counter()-start,**info)
    for name,z in pred.items():
        assert np.isfinite(z).all()
        ll=np.logaddexp(0.,z)-target*z
        result[name]=ll.mean()
        result["bs_"+name]=np.mean((expit(z)-target)**2+target*(1-target))
        if group is not None:
            assert group.sum()>0
            result["group_"+name]=ll[group].mean()
        else:
            result["auc_"+name]=roc_auc_score(target,z) if np.ptp(target)>0 else np.nan
    return result


def jobs(family):
    if family=="sim":
        for p in (12,128):
            for r in range(32):
                for w in sim_data.WORLDS:
                    yield family,w,r,128,p,None,None,None,None,None
    elif family=="fresh":
        yield from fresh_data.jobs()
    else:
        yield from (j for j in real_data.jobs() if j[0]==family)


def run(family,workers,resume):
    todo=list(jobs(family))
    inputs=signature()
    start=perf_counter()
    dest=HERE/(family+"_runs.csv")
    part=HERE/(family+"_partial.csv")
    meta=HERE/(family+"_inputs.json")
    rows=[]
    if resume and part.exists():
        assert json.loads(meta.read_text())==inputs
        rows=pd.read_csv(part,keep_default_na=False,na_values=[""],float_precision="round_trip").to_dict("records")
        assert len(rows)<=len(todo)
        for row,job in zip(rows,todo):
            assert tuple(row[key] for key in KEY[:4])==job[:4]
            if family=="sim":
                assert row["p"]==job[4]
    else:
        meta.write_text(json.dumps(inputs,indent=2)+"\n",encoding="utf-8")
    print(family,len(rows),"of",len(todo),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(one,todo[len(rows):]):
            rows.append(row)
            if len(rows)%24==0 or len(rows)==len(todo):
                tmp=part.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp,index=False,lineterminator="\n")
                tmp.replace(part)
                print(family,len(rows),"of",len(todo),round(perf_counter()-start,1),flush=True)
    assert inputs==signature() and len(rows)==len(todo)
    part.replace(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",nargs="+",choices=["base","fresh","sizes","sim"])
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    for family in args.family:
        run(family,args.jobs,args.resume)
