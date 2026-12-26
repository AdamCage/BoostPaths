"""Reproduce the local transition study on three prior development examples only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from boostpaths import local_phase

HERE = Path(__file__).parent
OLD = HERE.parent/"two_phase"
SPEC = importlib.util.spec_from_file_location("prior_examples", OLD/"observed.py")
prior = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prior)
DATA, B, REPS = prior.DATA, prior.B, prior.REPS
MODES = ("local","global","matched","fixed","post","post_global","plain","cv","hard","shuffle")
ARCHIVE = ("cat1000","cat750","frequency","constant","shrink","late")
GRID = np.r_[0,np.arange(1,66,4)]
ID = ["task","repeat","side"]
KEY = ["task","repeat","method"]
RAW = ["runs","pairs","choice","gains","agreement"]
DESIGN = "c5333e23a1db3ebfa19daa1a038e4f9db83a4bdcdc501e63780da04a0265d630"


def manifest():
    info = prior.metadata()
    before = json.loads((OLD/"observed_meta.json").read_text(encoding="utf-8"))
    assert info["sources"] == before["sources"]
    assert prior.digest(HERE/"observed-design.md") == DESIGN
    files = [OLD/name for name in ("observed.py", "observed_runs.csv", "observed_pairs.csv")]
    return dict(local_design=DESIGN, engine=prior.digest(local_phase.__file__),
                prior={p.name:prior.digest(p) for p in files}, setup=info)


def loss(z,y,k,scale):
    """Last two axes are rows and output coordinates. Regression uses Train variance."""
    if k == 1:
        return (z[...,0]-y)**2/scale
    return logsumexp(z,axis=-1)-z[...,np.arange(len(y)),y]


def histogram(tau):
    assert tau.ndim == 1 and np.isin(tau, GRID).all()
    return np.bincount(tau.astype(int), minlength=66)[GRID]/len(tau)


def gain_diagnostics(plain,tau,y,k,scale):
    """Value of an assignment against all permutations on a *fixed* model."""
    q = histogram(tau)
    idx = np.searchsorted(GRID,tau)
    out = {}
    for mode,c in (("soft",.15),("hard",0.)):
        scores = (1-c)*plain[GRID]+c*plain[-1:]
        risks = loss(scores,y,k,scale)
        actual = risks[idx,np.arange(len(y))].mean()
        random = q @ risks.mean(axis=1)
        np.testing.assert_allclose(random, (q @ risks).mean(), atol=1e-10, rtol=0)
        out.update({mode+"_actual":actual,mode+"_random":random,mode+"_advantage":random-actual})
    for t in (17,33,49):
        g = loss(plain[t],y,k,scale)-loss(plain[-1],y,k,scale)
        active = tau>t
        share = active.mean()
        g1 = g[active].mean() if share else np.nan
        g0 = g[~active].mean() if share < 1 else np.nan
        benefit = np.mean((active-share)*g)
        both = 0 < share < 1
        np.testing.assert_allclose(benefit, share*(1-share)*(g1-g0) if both else 0., atol=1.e-10)
        keep = abs(g)>1e-12
        auc = (roc_auc_score(g[keep]>0, tau[keep])
               if np.unique(g[keep]>0).size==2 else np.nan)
        vals = dict(continue_share=share, minority=min(share,1-share),
                    nontrivial=int(both), g_continue=g1, g_quiet=g0, delta=g1-g0,
                    benefit=benefit, auc=auc, gain_share=np.mean(g>1e-12), tie_share=(~keep).mean())
        out.update({f"t{t}_"+key:val for key,val in vals.items()})
    return out


def assignment(train,test,global_time):
    a,b = histogram(train),histogram(test)
    vals = dict(global_time=int(global_time), train_mean=train.mean(), test_mean=test.mean(),
                tau_w1=wasserstein_distance(train,test), train_unique=(a>0).sum(),
                test_unique=(b>0).sum(), test_sd=test.std(), test_global_distance=abs(test-global_time).mean())
    for name,p in (("train",a),("test",b)):
        vals.update({f"{name}_{t}":val for t,val in zip(GRID,p)})
    return vals


def agreement(a,b):
    qa,qb = histogram(a),histogram(b)
    # Match the same x versus independently reassigning the second vector.
    chance = qa @ np.abs(GRID[:,None]-GRID[None,:]) @ qb
    actual = np.abs(a-b).mean()
    return dict(same=(a==b).mean(), random_same=qa @ qb, mae=actual, random_mae=chance,
                better_mae=chance-actual, agreement=1-actual/chance if chance>0 else np.nan,
                match33=((a>33)==(b>33)).mean(),
                chance33=(a>33).mean()*(b>33).mean()+(a<=33).mean()*(b<=33).mean())


def one(j,r,side,x,y,xt,yt):
    seed = 5935000+100000*j+1000*r+100*side
    k = (2,10,1)[j]
    scale = np.var(y,ddof=1) if k == 1 else 1.
    ids = dict(task=DATA[j],repeat=r,side=side)
    model = local_phase.LocalPhaseBoost(k=k, seed=seed).fit(x,y)
    tr_tau = np.asarray(model.train_transition_,dtype=int)
    te_tau = np.asarray(model.transition(xt),dtype=int)
    global_time = int(model.global_transition_)
    assert global_time in GRID and len(tr_tau)==len(y) and len(te_tau)==len(yt)
    np.testing.assert_array_equal(te_tau,model.transition(xt[::-1])[::-1])
    np.testing.assert_array_equal(te_tau[:7],model.transition(xt[:7]))
    np.testing.assert_array_equal(model.transition(),tr_tau)
    for fold in np.unique(model.fold_):
        select = model.fold_ == fold
        np.testing.assert_array_equal(np.sort(model._training["shuffle"][select]),np.sort(tr_tau[select]))
    info = assignment(tr_tau,te_tau,global_time)
    data, samples, yy = [], {}, np.r_[y,yt]
    diagnoses = None
    train_paths, test_paths = model.paths(None), model.paths(xt)
    for m in ("plain",*(a for a in MODES if a!="plain")):
        ztrain, ztest = train_paths[m], test_paths[m]
        if m == "plain":
            plain = ztest
            diagnoses = gain_diagnostics(plain,te_tau,yt,k,scale)
        elif m in ("post","hard"):
            step = plain[te_tau,np.arange(len(yt))]
            expected = step+(.15 if m=="post" else 0.)*(plain[-1]-step)
            np.testing.assert_allclose(ztest[-1],expected,atol=1.e-9,rtol=0.)
        elif m=="cv":
            np.testing.assert_allclose(ztest[-1],plain[global_time],atol=1.e-9,rtol=0.)
        elif m=="post_global":
            expected = .85*plain[global_time]+.15*plain[-1]
            np.testing.assert_allclose(ztest[-1],expected,atol=1.e-9,rtol=0.)
        z = np.concatenate([ztrain,ztest],axis=1)
        assert z.shape == (66,len(yy),k) and np.isfinite(z).all()
        if k>1:
            assert abs(z.sum(axis=2)).max()<1.e-9
        row = dict(**ids,method=m,seed=seed,variance=scale,n_test=len(yt))
        for split,s in (("train",slice(None,B)),("test",slice(B,None))):
            final = prior.metrics(z[-1,s],yy[s],k,scale)
            row.update({f"end_{split}_"+name:value for name,value in final.items()})
            row[split+"_risk"] = loss(z[-1,s],yy[s],k,scale).mean()
        if m in ("post","hard"):
            target = diagnoses["soft_actual" if m=="post" else "hard_actual"]
            np.testing.assert_allclose(row["test_risk"],target,atol=1.e-10,rtol=0.)
        if m not in ("hard","cv"):
            row.update({"late_"+key:value for key,value in prior.geometry(z,33,65).items()})
        samples[m] = ztest[33::2].copy()
        data.append(row)
    return data,samples,te_tau,dict(**ids,**info),dict(**ids,**diagnoses)


def trial(job):
    j,r=job
    x,y,k = prior.load(j)
    a,b,te = prior.indices(j,r,len(y))
    with threadpool_limits(limits=1):
        ra,sa,ta,ca,ga = one(j,r,0,x[a],y[a],x[te],y[te])
        rb,sb,tb,cb,gb = one(j,r,1,x[b],y[b],x[te],y[te])
    scale = np.sqrt(2/(k-1)) if k>1 else 1/np.std(y[np.r_[a,b]],ddof=1)
    pairs = []
    for m in MODES:
        pair = prior.compare("stop" if m in ("hard","cv","shuffle") else m,sa[m],sb[m],k)
        pairs.append(dict(task=DATA[j],repeat=r,method=m,**pair,
                          d=pair.get("raw_bend",np.nan)*scale, final_scaled=pair["raw_final"]*scale))
    return ra+rb,pairs,[ca,cb],[ga,gb],[dict(task=DATA[j],repeat=r,**agreement(ta,tb))]


def refit(jobs):
    info=manifest()
    collected = {name:[] for name in RAW}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, parts in enumerate(pool.map(trial,[(i,r) for r in range(REPS) for i in range(3)]),1):
            for name,rows in zip(RAW,parts,strict=True):
                collected[name].extend(rows)
            if j%6==0:
                print(j,"of",REPS*3,"pairs",flush=True)
    if info != manifest():
        raise ValueError("Check code or input changes during execution")
    for name,rows in collected.items():
        pd.DataFrame(rows).to_csv(HERE/f"observed-{name}.csv",index=False,lineterminator="\n")
    (HERE/"observed-meta.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


def valid(data, replay=False):
    info = json.loads((HERE/"observed-meta.json").read_text(encoding="utf-8"))
    current = manifest()
    for k in ("local_design","prior"):
        assert info[k] == current[k],k
    for k in ("engine","setup"):
        if info[k] != current[k]:
            print("Changed since original computation:", k)
    runs,pairs,choice,gains,agreement_df = data
    index = [ID+["method"],KEY,ID,ID,ID[:2]]
    for df,keys in zip(data,index,strict=True):
        axes={"task":DATA,"repeat":range(REPS),"side":(0,1),"method":MODES}
        prior.coverage(df, keys, [axes[k] for k in keys])
    assert np.isfinite(runs[["test_risk","train_risk"]].to_numpy()).all()
    assert runs.late_train_h.isna().equals(runs.method.isin(["cv","hard"]))
    assert pairs.d.isna().equals(pairs.method.isin(["cv","hard","shuffle"]))
    assert (runs.late_w1_h.dropna() >= 0.).all()
    for group in ("train","test"):
        cols = choice[[f"{group}_{t}" for t in GRID]]
        np.testing.assert_allclose(cols.sum(axis=1),1., atol=1e-12,rtol=0.)
        np.testing.assert_allclose(cols.to_numpy() @ GRID,choice[group+"_mean"],atol=1.e-10,rtol=0.)
    for mode,c in (("soft","post"),("hard","hard")):
        got = runs[runs.method==c].set_index(ID).sort_index()
        expected = gains.set_index(ID).sort_index()
        np.testing.assert_allclose(got.test_risk,expected[mode+"_actual"],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(expected[mode+"_advantage"],
                                   expected[mode+"_random"]-expected[mode+"_actual"],atol=1.e-10,rtol=0.)
    for t in (17,33,49):
        q = choice[[f"test_{s}" for s in GRID if s>t]].sum(axis=1)
        np.testing.assert_allclose(q,gains[f"t{t}_continue_share"],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(q*(1.-q)*gains[f"t{t}_delta"].fillna(0),
                                   gains[f"t{t}_benefit"],rtol=0,atol=1.e-10)
    for _, row in agreement_df.iterrows():
        tmp = choice[(choice.task==row.task)&(choice.repeat==row["repeat"])]
        a,b = tmp[[f"test_{s}" for s in GRID]].to_numpy()
        np.testing.assert_allclose([row.random_same,row.random_mae],
                                   [a @ b,a @ abs(GRID[:,None]-GRID[None,:]) @ b],atol=1e-10,rtol=0.)
    archive = pd.read_csv(OLD/"observed_runs.csv")
    old = archive[archive.method=="plain"].set_index(ID).sort_index()
    new = runs[runs.method=="plain"].set_index(ID).sort_index()
    for field in ("seed","n_test","variance","end_test_risk","end_train_risk",
                  "late_train_h","late_test_h","late_w1_h"):
        err = (new[field]-old[field]).abs().max()
        print("plain", field, "maximum absolute error", err)
        assert err < 1.e-9, field
    if replay:
        for j in range(len(DATA)):
            for records, saved, keys in zip(trial((j,0)),data,index,strict=True):
                expected=saved[(saved.task==DATA[j]) & (saved.repeat==0)].set_index(keys).sort_index()
                actual=pd.DataFrame(records).set_index(keys).sort_index().reindex(columns=expected.columns)
                pd.testing.assert_frame_equal(actual,expected,check_dtype=False,atol=1.e-9,rtol=1.e-10)
            print("Repeated both sides of pair 0:", DATA[j],flush=True)


def combine(runs,pairs):
    """Append the prior fixed controls using the identical split and seed schedule."""
    old = pd.read_csv(OLD/"observed_runs.csv")
    old = old[old.method.isin(ARCHIVE)].copy()
    for split in ("train","test"):
        old[split+"_risk"] = old["end_"+split+"_risk"]/old.variance
    oldp = pd.read_csv(OLD/"observed_pairs.csv")
    oldp = oldp[oldp.method.isin(ARCHIVE)].copy()
    for j,task in enumerate(DATA):
        x,y,k = prior.load(j)
        for r in range(REPS):
            a,b,_=prior.indices(j,r,len(y))
            scale = np.sqrt(2/(k-1)) if k>1 else 1/np.std(y[np.r_[a,b]],ddof=1)
            selected = (oldp.task==task)&(oldp.repeat==r)
            oldp.loc[selected,"d"] = oldp.loc[selected,"raw_bend"]*scale
            oldp.loc[selected,"final_scaled"] = oldp.loc[selected,"raw_final"]*scale
    rows = pd.concat([runs,old[runs.columns]],ignore_index=True)
    paired = pd.concat([pairs,oldp[pairs.columns]],ignore_index=True)
    keys = [k for k in rows if k not in ID+["method","seed","variance","n_test"]]
    per_pair = rows.groupby(KEY)[keys].mean().join(paired.set_index(KEY), validate="1:1")
    assert len(per_pair)==3*REPS*(len(MODES)+len(ARCHIVE))
    return per_pair


def interval(x,draws):
    """Cluster resampling. Retain the same 16 draws, skip unavailable indicators."""
    v=np.asarray(x,float)
    good = np.isfinite(v)
    out = dict(n_pairs=int(good.sum()), mean=np.nan, low=np.nan, high=np.nan)
    if good.any():
        out["mean"]=np.mean(v[good])
    if good.sum() >= 2:
        n = good[draws].sum(axis=1)
        total = np.where(good,v,0.)[draws].sum(axis=1)
        out["low"],out["high"] = np.quantile(total[n>0]/n[n>0],[.025,.975])
    return out


def tables(data):
    runs,pairs,choice,gains,agreement_df = data
    draws = np.random.default_rng(594042).integers(0,REPS,(20000,REPS))
    per_pair = combine(runs,pairs)
    means = per_pair.groupby(["task","method"]).mean().reset_index()
    comparisons = [("local", m) for m in MODES+ARCHIVE if m!="local"]
    comparisons += [("post","global"),("post","post_global"),("hard","cv"),("post","plain")]
    effects=[]
    metrics=["train_risk","test_risk","end_train_risk","end_test_risk","end_test_acc","end_test_auc",
             "late_train_h","late_test_h","late_w1_h","late_train_inner","late_train_coarse",
             "late_train_q","late_w1_inner","late_w1_coarse","d","final_scaled","prob_bend","prob_final"]
    for task in DATA:
        tasks = per_pair.loc[task]
        for left,right in comparisons:
            diff = (tasks.xs(left,level="method")-tasks.xs(right,level="method")).sort_index()
            for k in metrics:
                v=diff[k]
                if v.notna().all():
                    effects.append(dict(task=task,left=left,right=right,metric=k,
                                        **interval(v,draws),lower_count=int((v< -1e-12).sum())))
    diag = []
    for task in DATA:
        c = choice[choice.task==task].set_index(["repeat","side"]).sort_index()
        g = gains[gains.task==task].set_index(["repeat","side"]).sort_index()
        a = agreement_df[agreement_df.task==task].set_index("repeat").sort_index()
        for t in (17,33,49):
            valid_group = g[f"t{t}_nontrivial"] == 1
            for name in ("g_continue","g_quiet"):
                g[f"t{t}_{name}_active"] = g[f"t{t}_{name}"].where(valid_group)
            g[f"t{t}_auc_varying"] = g[f"t{t}_auc"].where(c.test_unique>1)
        c["variable_test"] = (c.test_unique>1).astype(float)
        c["train_off65"] = 1-c.train_65
        c["test_off65"] = 1-c.test_65
        a["better33"] = a.match33-a.chance33
        a["same_advantage"] = a.same-a.random_same
        for tab in (c,g,a):
            for k in tab.columns.drop("task"):
                v = tab[k].groupby("repeat").mean().sort_index()
                diag.append(dict(task=task,metric=k,count=int(tab[k].notna().sum()),
                                 **interval(v,draws)))
    return means,pd.DataFrame(effects),pd.DataFrame(diag)


def report(replay,export):
    data = [pd.read_csv(HERE / f"observed-{k}.csv") for k in RAW]
    valid(data,replay)
    summaries = tables(data)
    for name,tab in zip(("means","contrasts","diagnostics"),summaries,strict=True):
        file=HERE/f"observed-{name}.csv"
        if export:
            tab.to_csv(file,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(tab,pd.read_csv(file),check_dtype=False,atol=1e-10,rtol=0.)
    print(summaries[0][["task","method","test_risk","late_train_h","late_w1_h","d","final_scaled"]]
          .to_string(index=False,float_format="%.6f"))
    print("Validated aggregate rows:", {name:len(df) for name,df in zip(RAW,data)})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--jobs",type=int,choices=[1,2,3,4],default=3)
    args = parser.parse_args()
    if args.refit:
        refit(args.jobs)
    report(args.replay,args.refit or args.export)
