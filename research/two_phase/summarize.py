"""Paired inference over training samples, never over test objects, trees or arms."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from run import write_csv
from laws import TASKS, WORLDS

HERE = Path(__file__).parent
KEYS = ["series","k","world","n","switch"]
PRIMARY = ("risk","H","W","D","V65")
EXTRAS = ("B65","B33","V33","risk33","pre_H","pre_turn","pre_S","pre_W","pre_amplitude",
          "turn","amplitude","S","WS","H0","W0","H4","W4","end","train","raw","wrong")
CONTROLS = ("shrink","stop","plain","short","constant","cv")


def blocks(x):
    return np.asarray(x).reshape(-1,2).mean(axis=1)


def stat(x,threshold=0.):
    """The upper bound is for delta, not for delta minus threshold."""
    v = blocks(x)
    point = v.mean()
    se = v.std(ddof=1)/np.sqrt(len(v))
    half = student.ppf(.975,len(v)-1)*se
    p = float(student.cdf((point-threshold)/se,len(v)-1)) if se > 0 else float(point>=threshold)
    return dict(delta=point,se=se,lower=point-half,upper=point+half,threshold=threshold,p=p,
                passed=point+half<threshold)


def holm(values):
    idx = np.argsort(values)
    sorted_p = np.asarray(values)[idx]
    adjusted = np.minimum(1,np.maximum.accumulate(sorted_p*np.arange(len(idx),0,-1)))
    return adjusted[np.argsort(idx)]


def read(series):
    # "null" names an actual simulation law, not missing data.
    return pd.read_csv(HERE/f"{series}_draws.csv.gz",keep_default_na=False,na_values=[""])


def match(group):
    return {m:g.set_index("r").sort_index() for m,g in group.groupby("mode")}


def compare(series):
    df = read(series)
    means = df.groupby(KEYS+["mode"],as_index=False).mean(numeric_only=True).drop(columns="r")
    if means.R.sum()!=len(df):
        raise ValueError(f"{series}: lost one or more histories")
    write_csv(means,f"{series}_means.csv")
    effects, tails = [],[]
    for key,group in df.groupby(KEYS):
        arms = match(group)
        root = dict(zip(KEYS,key))
        compare_to = [("late",m) for m in ("shrink","plain","stop","constant","short","cv")]
        compare_to += [("push","fast"),("fast","late"),("push","late"),
                       ("shrink","plain"),("shrink","stop"),("plain","stop"),("plain","constant")]
        if series=="timing" and key[-1]==33:
            compare_to += [(m,"shrink") for m in ("early","even","all_memory","inertia",
                                                    "damp","slow","reset","frozen","frozen_reset")]
            compare_to += [("late",m) for m in ("reset","inertia","damp","early","even","frozen")]
            compare_to += [("frozen","frozen_reset"),("inertia","plain"),("reset","frozen_reset")]
        for a,b in compare_to:
            left = arms[a]
            if b in ("stop","constant"):
                right = pd.DataFrame(dict(risk=arms["plain"]["at_switch" if b=="stop" else "at_zero"]))
            elif b not in arms:
                continue
            else:
                right = arms[b]
            fields = PRIMARY+EXTRAS+("rare_risk",)
            for name in fields:
                if name not in right or right[name].isna().all():
                    continue
                x,y = left[name],right[name]
                delta = x-y
                if name=="risk":
                    tails.append(dict(**root,a=a,b=b,worse=np.mean(delta>.01),better=np.mean(delta<0),
                                      q90=np.quantile(delta,.9),q95=np.quantile(delta,.95),
                                      sd=delta.std(ddof=1)))
                effects.append(dict(**root,a=a,b=b,measure=name,mean_a=x.mean(),mean_b=y.mean(),
                                    **stat(delta,.01 if name=="risk" else 0.)))
                if name in ("H","W"):
                    effects.append(dict(**root,a=a,b=b,measure=name+"_90",mean_a=x.mean(),
                                        mean_b=y.mean(),**stat(x-.9*y)))
    contrasts = pd.DataFrame(effects)
    write_csv(contrasts,f"{series}_contrasts.csv")
    write_csv(pd.DataFrame(tails),f"{series}_tails.csv")
    if series=="main":
        primary(df,contrasts)
    if series=="sizes":
        sample_size(df)


def primary(df,contrasts):
    outcomes, gate, early, natural, diff, tests = [],[],[],[],[],[]
    for k in TASKS:
        by_world = {}
        for world in WORLDS:
            sub = df[(df.k==k)&(df.world==world)]
            arms = match(sub)
            by_world[world] = arms
            c = contrasts[(contrasts.k==k)&(contrasts.world==world)&(contrasts.a=="late")]
            conditions = c[((c.b=="shrink") & c.measure.isin(["H_90","W_90","D","V65"])) |
                           ((c.measure=="risk") & c.b.isin(CONTROLS))]
            assert len(conditions)==10
            passed = conditions[conditions.passed]
            outcomes.append(dict(k=k,world=world,count=len(passed),p_joint=conditions.p.max(),
                                 **{f"{r.measure}_{r.b}":int(r.passed) for r in conditions.itertuples()}))
            gate.append(conditions)
            plain = arms["plain"]
            for u,v in ((1,33),(33,65),(1,17),(17,33),(33,49),(49,65)):
                for metric in ("B","V","risk"):
                    value = plain[f"{metric}{v}"]-plain[f"{metric}{u}"]
                    natural.append(dict(k=k,world=world,start=u,end=v,measure=metric,**stat(value)))
            first,second = plain.risk33-plain.risk1,plain.risk65-plain.risk33
            tests.append(dict(k=k,world=world,first=first.mean(),last=second.mean(),
                              p_joint=max(stat(first)["p"],stat(-second)["p"]),
                              still_learning=np.mean(second<0)))
        e = {}
        for w in WORLDS:
            a = by_world[w]
            e[w] = a["push"].select_dtypes("number")-a["fast"].select_dtypes("number")
        signal = e["interaction"].B33-e["additive"].B33
        checks = [stat(signal),stat(e["interaction"].B33),stat(-e["interaction"].pre_H)]
        early.append(dict(k=k,interaction=signal.mean(),se=checks[0]["se"],upper=checks[0]["upper"],
                          p_component=checks[0]["p"],B_pair=e["interaction"].B33.mean(),
                          B_add=e["additive"].B33.mean(),H_pair=e["interaction"].pre_H.mean(),
                          p_joint=max(c["p"] for c in checks)))
        for key in ("B33","V33","risk33","risk","B65","V65","pre_H"):
            diff.append(dict(k=k,measure=key,**stat(e["interaction"][key]-e["additive"][key])))
    for label,rows in (("primary",outcomes),("early",early),("natural",tests)):
        result = pd.DataFrame(rows)
        result["holm"] = holm(result.p_joint)
        result["decision"] = result.holm < .025
        write_csv(result,label+".csv")
    write_csv(pd.concat(gate,ignore_index=True),"gates.csv")
    write_csv(pd.DataFrame(natural),"time_effects.csv")
    write_csv(pd.DataFrame(diff),"early_interaction.csv")


def sample_size(df):
    rows = []
    for (k,world),group in df.groupby(["k","world"]):
        arms = {n:match(part) for n,part in group.groupby("n")}
        for a,b in (("late","shrink"),("late","plain"),("push","fast")):
            for name in PRIMARY+("risk33","B33"):
                d = {n:t[a][name]-t[b][name] for n,t in arms.items()}
                rows.append(dict(k=k,world=world,a=a,b=b,measure=name,
                                 **{f"d{n}":v.mean() for n,v in d.items()},**stat(d[128]-d[512])))
    write_csv(pd.DataFrame(rows),"size_interaction.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series",nargs="*",default=["main","sizes","timing","stress"])
    for item in parser.parse_args().series:
        compare(item)
        print(item,"summarized",flush=True)
