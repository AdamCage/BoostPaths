"""Paired effects and three predeclared families. All risk contrasts are first minus second."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t as student

from assessment import HERE, save

KEYS = ["k","world","n"]


def load(name):
    return pd.read_csv(HERE/name,keep_default_na=False,na_values=[""])


def read(series,kind):
    return load(f"{series}_{kind}.csv.gz")


def stat(values,threshold=0.):
    v = np.asarray(values,dtype=float)
    if not np.isfinite(v).all() or len(v)%2:
        raise ValueError("Require complete pairs")
    pairs = v.reshape(-1,2).mean(axis=1)
    point = pairs.mean()
    se = pairs.std(ddof=1)/np.sqrt(len(pairs))
    half = student.ppf(.975,len(pairs)-1)*se
    p = student.cdf((point-threshold)/se,len(pairs)-1) if se else float(point>=threshold)
    return dict(delta=point,se=se,lower=point-half,upper=point+half,threshold=threshold,p=p,
                passed=point+half<threshold)


def holm(values):
    order = np.argsort(values)
    sorted_p = np.asarray(values)[order]
    adjusted = np.maximum.accumulate(sorted_p*np.arange(len(order),0,-1))
    return np.minimum(1,adjusted[np.argsort(order)])


def pair_results(t,m):
    arms = {name:g.set_index("r").sort_index() for name,g in m.groupby("mode")}
    rows = []
    def add(a,b,metric,x,y,limit=0.,ratio=1.):
        x,y = np.asarray(x),np.asarray(y)
        d = x-ratio*y
        rows.append(dict(a=a,b=b,measure=metric,A=x.mean(),B=y.mean(),**stat(d,limit),
                         q95=np.quantile(d,.95),worse01=np.mean(d>.01),lower_fraction=np.mean(d<0)))
    for a,b in (("local","global"),("local","cv"),("local","matched"),("local","shuffle"),
                ("local","plain"),("local","post"),("local","fixed"),("local","hard"),
                ("global","cv"),("global","fixed"),("matched","global"),
                ("post","post_global"),("hard","cv"),("post","cv")):
        for name in ("risk","raw","train","risk33","V","B","end","H","W","D","H4","W4","S",
                     "H0","W0","pre_H","pre_W","amplitude","turn","subgroup","other"):
            if name not in arms[a] or arms[a][name].isna().any() or arms[b][name].isna().any():
                continue
            x,y = arms[a][name],arms[b][name]
            add(a,b,name,x,y,.01 if name=="risk" else 0.)
            if name in ("H","W"):
                add(a,b,name+"_90",x,y,ratio=.9)
    add("local","constant","risk",arms["local"].risk,t.constant,.01)
    add("hard","random","risk",t.hard,t.random_hard)
    add("post","random","risk",t.post,t.random_post)
    add("local","cv","mae",t.mae,t.mae_cv)
    add("local","random","time_change",t.tau_diff,t.tau_random)
    add("random","local","agreement",t.random33,t.agree33)
    return rows


def comparisons(series):
    tm,methods = read(series,"timing"),read(series,"methods")
    if series=="sizes":
        for data,kind in ((tm,"timing"),(methods,"methods")):
            extra = read("main",kind)
            extra = extra[(extra.r<32)&(extra.world.isin(["contrast","additive"]))]
            if kind=="timing":
                tm = pd.concat([data,extra])
            else:
                methods = pd.concat([data,extra])
    means = methods.groupby(KEYS+["mode"],as_index=False).mean(numeric_only=True).drop(columns="r")
    save(means,series+"_means.csv")
    summaries = tm.groupby(KEYS,as_index=False).mean(numeric_only=True).drop(columns="r")
    save(summaries,series+"_summary.csv")
    all_pairs,diagnostics = [],[]
    for key,t in tm.groupby(KEYS):
        t = t.set_index("r").sort_index()
        rows = methods[(methods.k==key[0])&(methods.world==key[1])&(methods.n==key[2])]
        meta = dict(zip(KEYS,key))
        all_pairs.extend({**meta,**pair} for pair in pair_results(t,rows))
        for metric in ("auc_next","auc_tail","auc_time_next","auc_time_tail","mae","regret",
                       "hard_adv","post_adv","gain_next","gain_tail","gain_sign_next","gain_sign_tail",
                       "help001_tail","hurt001_tail","tau_diff","opt_gap","tau_gap","spearman","tau_corr"):
            if metric not in t:
                continue
            arr = t[metric].to_numpy()
            valid = np.isfinite(arr.reshape(-1,2)).all(1)
            usable = arr[np.repeat(valid,2)]
            if len(usable)>=4:
                diagnostics.append(dict(**meta,measure=metric,valid_pairs=int(valid.sum()),
                                        **stat(usable)))
    effects = pd.DataFrame(all_pairs)
    save(effects,series+"_effects.csv")
    save(pd.DataFrame(diagnostics),series+"_diagnostics.csv")
    if series=="main":
        gates(effects)
    if series=="sizes":
        by_n = []
        for (k,w),part in methods.groupby(["k","world"]):
            sub = part.pivot(index="r",columns=["mode","n"],values="risk")
            for control in ("global","matched","cv"):
                d = sub["local"]-sub[control]
                by_n.append(dict(k=k,world=w,control=control,
                                 **{f"n{n}":d[n].mean() for n in d},**stat(d[128]-d[512])))
        save(pd.DataFrame(by_n),"sample_effect.csv")


def gates(effects):
    rows,decisions = [],[]
    for key,g in effects.groupby(KEYS):
        by = g.set_index(["a","b","measure"]).sort_index()
        def gate(name,a,b,metric,threshold):
            item = by.loc[(a,b,metric)]
            p = (student.cdf((item.delta-threshold)/item.se,63) if item.se
                 else float(item.delta>=threshold))
            rows.append(dict(zip(KEYS,key),family=name,a=a,b=b,measure=metric,limit=threshold,
                             delta=item.delta,upper=item.upper,p=p,passed=item.upper<threshold))
        for b in ("random","cv"):
            gate("timing","hard",b,"risk",0)
        for b in ("global","matched","shuffle","cv"):
            gate("benefit","local",b,"risk",.01 if b=="cv" else 0)
        for m in ("H_90","W_90","D","V"):
            gate("occam","local","global",m,0)
        for b in ("global","cv","constant","plain"):
            gate("occam","local",b,"risk",.01)
    tests = pd.DataFrame(rows)
    for key,g in tests.groupby(KEYS+["family"]):
        decisions.append(dict(zip(KEYS+["family"],key),p_joint=g.p.max(),
                              count=int(g.passed.sum()),conditions=len(g)))
    df = pd.DataFrame(decisions)
    assert len(df)==48 and len(tests)==224
    df["holm"] = holm(df.p_joint)
    df["passed"] = df.holm<.025
    save(tests,"gates.csv")
    save(df,"decisions.csv")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series",nargs="*",default=("main","sizes","stress"))
    for s in p.parse_args().series:
        comparisons(s)
        print(s,"summary complete",flush=True)
