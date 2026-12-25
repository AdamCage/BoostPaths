"""041. Derive prospective four-period summaries from aggregate loan metrics."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import temporal_core as c, temporal_real as real
from .temporal_inference import read, average, minus

COMPARISONS = (("conservative","free"), ("lgb_history","lgb_standard"),
               ("one","avg64"), ("gaussian","expected"), ("lgb_history","lgb_zero"))
COUNTS = {**dict.fromkeys(c.PROFILES,8), "lgb_standard":1, "lgb_history":1, "lgb_zero":1,
          "standard":1, "expected":1, "one":4, "avg64":4, "gaussian":4}


def match(groups, attribute):
    eligible, n = [], 0
    for name in c.PROFILES:
        diffs = []
        for a,b in combinations(groups[name],2):
            if (abs(a["train"]-b["train"]) <= .006 and abs(a["validation"]-b["validation"]) <= .01
                    and a[attribute] != b[attribute]):
                diffs.append(minus(a,b) if a[attribute]>b[attribute] else minus(b,a))
        if diffs:
            eligible.append(average(diffs))
            n += len(diffs)
    if eligible:
        return dict(pairs=n, profiles=len(eligible), **average(eligible))


def aggregate(rows):
    # Rows are windows. Intervals below are leave-one-window ranges, not CIs.
    rows = sorted(rows,key=lambda a:(a["psi"],a["window"]))
    summary = {}
    for key in ("train","validation","test","holdout","fit","optimism","total","spread",
                "future","absolute","worst","auc_drop","brier_change","bias_change",
                "holdout_calibration","holdout_relative_loss","C","A"):
        d = np.array([a[key] for a in rows])
        n = len(d)
        if not n:
            continue
        limits = (d.sum()-d)/(n-1) if n>1 else None
        summary[key] = dict(mean=d.mean(), positive=int(sum(d>0)),
                            lo=limits.min() if n>1 else None, hi=limits.max() if n>1 else None,
                            low_psi=d[:n//2].mean() if n>1 else None,
                            high_psi=d[-(n//2):].mean() if n>1 else None)
    return dict(n=len(rows), pairs=sum(a["pairs"] for a in rows),
                profiles=sum(a["profiles"] for a in rows), stats=summary)


def training_metrics(metrics, gaps, prefix, horizon):
    periods = {k:metrics[(*prefix,k)] for k in (*c.PERIODS,horizon)}
    g = c.differences(periods,horizon)
    if g != gaps[(*prefix,horizon)]:
        raise ValueError(f"Inconsistent period metrics: {prefix}")
    path = {k:periods["train"][k] for k in ("C","A","energy","relative","Cpi","leaves","trees")}
    for label, obs in zip((*c.PERIODS,"holdout"),periods.values(),strict=True):
        path[label] = obs["loss"]
        for key in ("auc","gini","brier","calibration","slope","rate","predicted","constant","relative_loss"):
            path[label+"_"+key] = obs[key]
    return {**path, **g}


def analyze(folder):
    keys = ("source","window","method","start")
    metrics = read(folder,"metrics.csv",keys+("period",))
    gaps = read(folder,"gaps.csv",keys+("horizon",))
    drift = read(folder,"drift.csv",("source","window","period"))
    units = sum(real.SIZES.values())*sum(COUNTS.values())
    if (len(metrics),len(gaps),len(drift)) != (5*units,2*units,5*sum(real.SIZES.values())):
        raise ValueError("Unexpected panel size")
    averages = defaultdict(list)
    windows, contrasts, summary = [], [], {}
    for source, n in real.SIZES.items():
        summary[source] = {}
        for horizon in real.HORIZONS:
            blocks = defaultdict(list)
            for i in range(n):
                base = dict(source=source, window=i, horizon=horizon)
                psi = drift[source,str(i),horizon]["psi_mean"]
                candidates, chosen = {}, {}
                for method, starts in COUNTS.items():
                    v = [training_metrics(metrics,gaps,(source,str(i),method,str(r)),horizon)
                         for r in range(starts)]
                    candidates[method] = v
                    pick = min(range(starts),key=lambda j:v[j]["validation"]) if method in c.PROFILES else -1
                    selected = v[pick] if pick >= 0 else average(v)
                    chosen[method] = selected
                    windows.append(dict(**base,method=method, selected=pick,**selected))
                    averages[(source,horizon,method)].append(selected)
                for feature in ("C","A"):
                    row = match(candidates,feature)
                    if row is not None:
                        blocks[feature].append(dict(**base,contrast=feature,psi=psi,**row))
                for first,second in COMPARISONS:
                    name = f"{first}_minus_{second}"
                    blocks[name].append(dict(**base,contrast=name,psi=psi,pairs=0,profiles=0,
                                             **minus(chosen[first],chosen[second])))
            summary[source][horizon] = {k:aggregate(v) for k,v in blocks.items()}
            for group in blocks.values():
                contrasts.extend(group)
    means = [dict(source=s,horizon=h,method=m,**average(rows)) for (s,h,m),rows in averages.items()]
    return {"summary.json":c.encode(summary), "windows.csv":c.csv_bytes(windows),
            "means.csv":c.csv_bytes(means), "contrasts.csv":c.csv_bytes(contrasts)}


def verify_inputs(folder):
    info = json.loads((folder/"training.json").read_bytes())
    if (info["inputs"] != real.inputs() or set(info["files"])!=set(real.FILES)
            or info["panels"]!={n:x.PANEL_SHA256 for n,x in real.SOURCES.items()}
            or any(c.digest(folder/k,True)!=h for k,h in info["files"].items())):
        raise ValueError("Training manifest mismatch")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("derive","verify"))
    parser.add_argument("--out",type=Path,default=Path("results/041"))
    args = parser.parse_args()
    folder = args.out
    info = verify_inputs(folder)
    outputs = analyze(folder)
    if args.action == "derive":
        for name, data in outputs.items():
            (folder/name).write_bytes(data)
    for name, data in outputs.items():
        if (folder/name).read_bytes() != data:
            raise ValueError(name)
    info["inputs"].update({f"src/boostpaths/{m}.py":c.digest(f"src/boostpaths/{m}.py")
                           for m in ("temporal_inference","temporal_windows")})
    info["files"].update({k:c.digest(folder/k,True) for k in ("training.json",*outputs)})
    if args.action == "derive":
        (folder/"manifest.json").write_bytes(c.encode(info))
    if (folder/"manifest.json").read_bytes() != c.encode(info):
        raise ValueError("Analysis manifest mismatch")
    for source, panels in json.loads(outputs["summary.json"]).items():
        case = panels["far"].get("C",{})
        print(source,case.get("n"),case.get("pairs"))
        for k in ("spread","absolute"):
            print(k,case.get("stats",{}).get(k))


if __name__ == "__main__":
    main()
