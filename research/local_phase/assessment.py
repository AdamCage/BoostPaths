"""Fresh laws, timing metrics and the prediction-only probe. No fitting on test outcomes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata

from boostpaths.local_phase import GRID, _pilot, _rule

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"two_phase"))
import laws
from laws import TASKS, conditional, weight

SERIES = {"probe":60101,"main":60102,"sizes":60102,"stress":60103}
WORLDS = ("additive","interaction","smooth","contrast")
EXTRA = ("rare","wide_add","null")
TEST = 512
MIDDLE = int(np.flatnonzero(GRID==33)[0])


def generate(x,k,world):
    if world!="contrast":
        return laws.law(x,k,world)
    high = x[:,4]>0
    strength = np.where(high,1.8,.1)
    a,b = (np.sign(x[:,:2])*strength[:,None]).T
    f = (a+.6*b)/np.sqrt(1.36)
    if k==1:
        target = f[:,None]
        floor = np.ones(len(x))
    else:
        theta = 2*np.pi*np.arange(k)/k
        logits = np.stack((.8*f,-.8*f),1) if k==2 else (
            a[:,None]*np.cos(theta)+b[:,None]*np.sin(theta))
        target = softmax(logits,axis=1)
        floor = -(target*np.log(target)).sum(1)
    return laws.Law(x,target,floor,dict(strong=high,weak=~high))


def draw(series,k,world,r,n):
    rng = np.random.default_rng([SERIES[series],13,k,r])
    x = rng.normal(size=(512,128 if world=="wide_add" else 12))
    train = generate(x,k,world)
    if k==1:
        y = train.target[:,0]+rng.normal(size=512)
    else:
        y = (rng.random((512,1))>train.target.cumsum(1)).sum(1).clip(max=k-1)
    return train.x[:n],y[:n],SERIES[series]*10000+100*r+7*k


def panel(series,k,world):
    rng = np.random.default_rng([SERIES[series],91,k])
    return generate(rng.normal(size=(TEST,128 if world=="wide_add" else 12)),k,world)


def auc(y,score):
    y = np.asarray(y,dtype=bool)
    n = y.sum()
    if not 0<n<len(y):
        return np.nan
    return (rankdata(score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))


def rank_corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]


def allocation(cost,tau):
    """Actual and exact expected cost when assigning the same multiset randomly."""
    ids = np.searchsorted(GRID,tau)
    assert np.array_equal(tau,GRID[ids])
    chosen = cost[ids,np.arange(len(tau))]
    marginal = np.bincount(ids,minlength=len(GRID))/len(ids)
    return chosen,marginal@cost.mean(axis=1)


def timing(path,curve,global_time,te,w,shrink=.15):
    p = path[GRID]
    risk = conditional(p,te)*w
    soft_risk = conditional(p+shrink*(p[-1]-p),te)*w
    opt = GRID[risk.argmin(0)]
    tau = GRID[curve.argmin(1)]
    hard,random_hard = allocation(risk,tau)
    post,random_post = allocation(soft_risk,tau)
    best = risk.min(0)
    common = risk.mean(1)
    glo = np.searchsorted(GRID,global_time)
    continued = tau>33
    metrics = dict(tau=tau.mean(),sd_tau=tau.std(),zero=np.mean(tau==0),full=np.mean(tau==65),
                   tau_cv=global_time,distinct=len(np.unique(tau)),varied=float(np.ptp(tau)>0),
                   fraction=continued.mean(),both=float(0<continued.sum()<len(tau)),
                   oracle=best.mean(),oracle_time=opt.mean(),oracle_global=common.min(),
                   oracle_global_time=GRID[common.argmin()],oracle_room=common.min()-best.mean(),
                   hard=hard.mean(),cv=common[glo],post=post.mean(),post_global=soft_risk[glo].mean(),
                   random_hard=random_hard,random_post=random_post,
                   hard_adv=hard.mean()-random_hard,post_adv=post.mean()-random_post,
                   regret=(hard-best).mean(),mae=abs(tau-opt).mean(),
                   mae_cv=abs(global_time-opt).mean(),spearman=rank_corr(tau,opt),
                   near=np.mean(hard<=best+.01),near_cv=np.mean(risk[glo]<=best+.01),
                   regret95=np.quantile(hard-best,.95),constant=common[0],
                   predicted_delta=(curve[:,-1]-curve[:,MIDDLE]).mean()*w)
    for j,suffix in ((MIDDLE+1,"next"),(-1,"tail")):
        benefit = risk[MIDDLE]-risk[j]
        predicted = curve[:,MIDDLE]-curve[:,j]
        metrics["auc_"+suffix] = auc(benefit>0,predicted)
        metrics["auc_time_"+suffix] = auc(benefit>0,tau)
        metrics["help_"+suffix] = np.mean(benefit>0)
        metrics["hurt_"+suffix] = np.mean(benefit<0)
        metrics["help001_"+suffix] = np.mean(benefit>.001)
        metrics["hurt001_"+suffix] = np.mean(benefit<-.001)
        metrics["gain_"+suffix] = np.mean((continued-continued.mean())*benefit)
        metrics["gain_sign_"+suffix] = np.mean(((predicted>0)-(predicted>0).mean())*benefit)
        metrics["best_gain_"+suffix] = np.mean(benefit.clip(min=0))-max(0.,benefit.mean())
        metrics["mean_gain_"+suffix] = benefit.mean()
    # Which rows need a later transition? True law is used here only for scoring.
    return metrics,tau,opt,risk[MIDDLE]-risk[-1],hard-best


def save(df,name):
    opts = dict(index=False,float_format="%.11g",lineterminator="\n")
    if name.endswith(".gz"):
        opts["compression"] = dict(method="gzip",mtime=0,compresslevel=5)
    df.to_csv(HERE/name,**opts)


def probe(key):
    k,world = key
    te = panel("probe",k,world)
    rows = []
    for r in range(32):
        x,y,seed = draw("probe",k,world,r,128)
        rule = _rule(x,y,k,seed,24.)
        p = _pilot(x,y,te.x,k,seed)[:,len(x):]
        metrics,*_ = timing(p,rule.curve(p),rule.global_time,te,weight(y,k))
        rows.append(dict(k=k,world=world,r=r,**metrics))
    return pd.DataFrame(rows)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=10) as pool:
        frame = pd.concat(pool.map(probe,product(TASKS,WORLDS)),ignore_index=True)
    save(frame,"probe_draws.csv.gz")
    summary = frame.groupby(["k","world"],as_index=False).mean(numeric_only=True).drop(columns="r")
    save(summary,"probe.csv")
    print(summary[["k","world","auc_next","auc_tail","hard_adv","post_adv","mae","mae_cv"]].to_string(index=False))
