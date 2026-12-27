"""Assemble paired contrasts from saved study runs. No fits or model selection."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t, norm

ROOT = Path(__file__).resolve().parent
KEY = ["series","task","repeat","B"]
SM = ["world","r","B","p"]
BASIC = [("cal_direction","std_cal"),("direction","std_cal"),("direction","std_full"),
         ("cal_direction","cal_zero"),("direction","zero"),("cal_direction","direction"),
         ("cal_zero","zero"),("cal_zero","std_cal"),("std_cal","std_full"),
         ("cv_direction","cv_zero")]
MECH = [("direction",k) for k in ("shuffle","diag","isotropic")]
TUNE = [("cal_tuned_direction","std_cal"),("cal_tuned_zero","std_cal"),
        ("cal_tuned_direction","cal_tuned_zero"),("tuned_direction","tuned_zero"),
        ("cal_matched","cal_tuned_zero"),("matched","tuned_zero"),
        ("direction","pilots"),("cal_direction","pilots"),("pilots","std_cal")]


def read(name):
    return pd.read_csv(ROOT/(name+".csv"), keep_default_na=False, na_values=[""])


def check_match(a, b, key, checks):
    combined = a.merge(b, on=key, validate="1:1", suffixes=("", "_other"))
    assert len(combined)==len(a)==len(b)
    for k in checks:
        assert (combined[k] == combined[k+"_other"]).all(), k
    return combined.drop(columns=[k+"_other" for k in checks])


def observed():
    from boostpaths.label_budget import MODULES
    a, b = read("real_runs"), read("real_cat_runs")
    assert len(a)==688
    d = check_match(a, b, KEY, ["train_hash","test_hash","n_positive","n_eval","seed","fallback"])
    tuning = read("sensitivity_runs")
    base = check_match(d[d.series=="base"], tuning, ["task","repeat"], ["train_hash"])
    assert len(base)==336
    sizes = d[d.series=="sizes"]
    assert sizes.groupby(["task","repeat"]).test_hash.nunique().max()==1
    assert sizes.groupby(["task","repeat"]).B.nunique().min()==4
    meta = pd.read_csv(ROOT.parent/"development-registry.csv")
    meta = meta[meta.kind.str.startswith("uci-")][["task","family_id","kind"]]
    meta["panel"] = meta.task.map({task:i for i,module in MODULES.items() for task in module.TASKS})
    meta = meta.dropna(subset=["panel"]).astype({"panel":int})
    assert len(meta)==42 and meta.task.is_unique
    frames = []
    for lab, df, reps, n in [("base",base,8,42),("sizes",sizes,4,22)]:
        assert df.groupby(["task","B"]).size().eq(reps).all()
        # A seed, a profile ID or a repeat number has no meaningful average.
        omit = [k for k in df if k in ("repeat","seed") or k.startswith("profile_")]
        group = df.drop(columns=omit).groupby(["task","B"]).mean(numeric_only=True).reset_index()
        frame = group.merge(meta, on="task", validate="m:1")
        assert frame.family_id.nunique()==n and len(group)==len(frame)
        frame.insert(0,"series",lab)
        frames.append(frame)
    return pd.concat(frames,ignore_index=True), base, sizes


def paired(values, ids):
    v = np.asarray(values, float)
    n = len(v)
    assert len(v)==ids.shape[1] and np.isfinite(v).all()
    m, se = np.mean(v), np.std(v,ddof=1)/np.sqrt(n)
    lo, hi = np.quantile(v[ids].mean(1),[.025,.975])
    h = t.ppf(.975,n-1)*se
    loo = (v.sum()-v)/(n-1)
    return dict(n=n, delta=m, se=se, low=m-h, high=m+h, boot_low=lo, boot_high=hi,
                median=np.median(v), wins=(v < -1e-12).sum(), ties=(abs(v) <= 1e-12).sum(),
                harm01=(v > .01).sum(), best=v.min(), worst=v.max(), q90=np.quantile(v,.9),
                loo_min=loo.min(), loo_max=loo.max())


def real_tables(tasks):
    lines = []
    groups = [("base",tasks[tasks.series=="base"],BASIC+MECH+TUNE),
              ("observed",tasks[(tasks.series=="base")&(tasks.kind=="uci-observed")],BASIC+MECH+TUNE)]
    groups += [("panel"+str(p),s,BASIC+MECH+TUNE) for p,s in tasks[tasks.series=="base"].groupby("panel")]
    groups += [("sizes",s,BASIC) for _,s in tasks[tasks.series=="sizes"].groupby("B")]
    for label, frame, pairs in groups:
        n = len(frame)
        ids = np.random.default_rng(72104).integers(n,size=(20000,n))
        for metric, prefix, sign in [("logloss","",1),("brier","bs_",1),("auc","auc_",-1)]:
            for a,b in pairs:
                x,y = frame[prefix+a],frame[prefix+b]
                lines.append(dict(series=label,B=frame.B.iloc[0],metric=metric,left=a,right=b,
                                  mean_left=x.mean(),mean_right=y.mean(),**paired(sign*(x-y),ids)))
    s = tasks[tasks.series=="sizes"].set_index(["task","B"]).sort_index()
    ids = np.random.default_rng(72104).integers(22,size=(20000,22))
    for a,b in BASIC:
        g = (s[a]-s[b]).unstack()
        lines.append(dict(series="interaction128_512",B=128,metric="logloss",left=a,right=b,
                          mean_left=g[128].mean(),mean_right=g[512].mean(),**paired(g[128]-g[512],ids)))
    return pd.DataFrame(lines)


def sim_table():
    d=read("sim_runs")
    assert len(d)==2048 and not d.duplicated(SM).any()
    assert d.groupby(["world","p","B"]).size().eq(32).all()
    assert d.groupby(["world","r","B"]).positives.nunique().max()==1
    cat = read("sim_cat_runs")
    main = check_match(d[(d.B==128)&(d.p==12)],cat,SM,["seed","positives","fallback","n_group"])
    assert len(main)==256
    assert np.max(abs(main.test_rate-main.test_rate_other))<1e-12
    d = d.merge(cat[SM+[k for k in cat if "std_" in k]], how="left",on=SM,validate="1:1")
    rows = []
    # Collapse paired p before estimating Monte Carlo uncertainty within each world.
    for B in (64,128,256,512):
        for p in (12,128,0):
            s = d[d.B==B]
            if p:
                s=s[s.p==p]
            s=s.groupby(["world","r"]).mean(numeric_only=True).reset_index()
            pairs = BASIC if B==128 and p==12 else [("direction","zero")]
            if B==128:
                pairs=pairs+MECH
            for metric, prefix in [("expected",""),("brier","bs_"),("group","group_"),("observed","obs_")]:
                for a,b in pairs:
                    x,y=prefix+a,prefix+b
                    assert np.isfinite(s[[x,y]]).all().all()
                    t0=s.assign(gap=s[x]-s[y])
                    world_effects=[]
                    for w,v in t0.groupby("world"):
                        if metric=="group" and w not in ("rare","contrast","reversal"):
                            continue
                        delta=v.gap.mean()
                        se=v.gap.std(ddof=1)/np.sqrt(len(v))
                        width=t.ppf(.975,len(v)-1)*se
                        world_effects.append((delta,se))
                        rows.append(dict(B=B,p=p,world=w,metric=metric,left=a,right=b,n=len(v),
                                         mean_left=v[x].mean(),mean_right=v[y].mean(),delta=delta,se=se,
                                         low=delta-width,high=delta+width,wins=(v.gap < -1.e-12).sum()))
                    if metric=="group":
                        continue
                    effect,se=np.asarray(world_effects).T
                    assert len(effect)==8
                    loo=(effect.sum()-effect)/7
                    error=np.linalg.norm(se)/8
                    half=norm.ppf(.975)*error
                    rows.append(dict(B=B,p=p,world="mean",metric=metric,left=a,right=b,n=len(t0),
                                     mean_left=t0[x].mean(),mean_right=t0[y].mean(),delta=effect.mean(),
                                     se=error,low=effect.mean()-half,high=effect.mean()+half,
                                     wins=(t0.gap < -1.e-12).sum(),loo_min=loo.min(),loo_max=loo.max()))
    return pd.DataFrame(rows)


def write(name,s,verify):
    if verify:
        pd.testing.assert_frame_equal(s.reset_index(drop=True),read(name),rtol=0.,atol=1.e-11,check_dtype=False)
    else:
        s.to_csv(ROOT/(name+".csv"),index=False,lineterminator="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    tasks,base,sizes=observed()
    assert (tasks.kind=="uci-observed")[tasks.series=="base"].sum()==34
    real=real_tables(tasks)
    sim=sim_table()
    a=real.query("series=='base' and metric=='logloss' and left=='cal_direction' and right=='std_cal'").iloc[0]
    c=real.query("series=='base' and metric=='logloss' and left=='cal_direction' and right=='cal_zero'").iloc[0]
    s=sim.query("B==128 and p==0 and metric=='expected' and left=='direction' and right=='zero'")
    overall=s[s.world=="mean"].iloc[0]
    sh=sim.query("B==128 and p==0 and metric=='expected' and world=='mean' and right=='shuffle'").iloc[0]
    gate=[("base U<0",a.high,0,"<"), ("base mean<=-0.003",a.delta,-.003,"<="),
          ("base control<0",c.delta,0,"<"), ("base omit one<0",a.loo_max,0,"<"),
          ("base harm<=10%",a.harm01/a.n,.10,"<="), ("sim mean<=-0.001",overall.delta,-.001,"<="),
          ("sim shuffle<0",sh.delta,0,"<"),("sim omit one<0",overall.loo_max,0,"<")]
    for w in ("null","rare"):
        gate.append(("sim "+w+"<=0.003",s[s.world==w].delta.iloc[0],.003,"<="))
    checks=pd.DataFrame([dict(name=k,value=v,cut=t0,rule=op,passed=v<t0 if op=="<" else v<=t0)
                         for k,v,t0,op in gate])
    for key,df in (("tasks",tasks),("real_effects",real),("sim_effects",sim),("gates",checks)):
        write(key,df,args.verify)
    print(checks.to_string(index=False))
    print("Synchronized rows",len(base),len(sizes),"tasks",len(tasks),"contrasts",len(real),len(sim))


if __name__=="__main__":
    main()
