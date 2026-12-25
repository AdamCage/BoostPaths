"""045. The only step that generates outcomes for the sealed feature-only forecasts."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import early_archive as arc, early_core as ec, early_forecast as frozen
from . import temporal_core as c

FILES = ("metrics.csv.gz","gaps.csv.gz","targets.csv")
SOURCES = ("expected","observed")
CONTROLS = ("zero","base","shuffle","weighted","plugin")
METHODS = ("order",*CONTROLS)


def reveal(key):
    seed, past, fits, fingerprints = frozen.replay(key)
    world, rep = key
    future = ec.futures(world, seed, blind=True)
    blocks = {k:v for k,v in past.items() if k not in ("tune","cal")}
    blocks.update(future)
    scores, metrics, gaps = {}, [], []
    for p,item in ec.chosen(fits).items():
        values = {k:item.z(v.X) for k,v in blocks.items()}
        s, differences = ec.evaluate(values, blocks)
        scores[p] = s
        unit = dict(world=world, rep=rep, profile=p)
        metrics.extend(dict(**unit, period=k, **r) for k,r in s.items())
        gaps.extend(dict(**unit, horizon=k, **r) for k,r in differences.items())

    def digest(p):
        return sha256(np.ascontiguousarray(blocks[p].X, dtype="<f8").tobytes()).hexdigest()

    targets = []
    m,k = (scores[p] for p in ec.PROFILES)
    for h in ec.FUTURES:
        target = dict(world=world, rep=rep, horizon=h, **fingerprints,
                      test_x=digest("test"), target_x=digest(h))
        for source, field in zip(SOURCES, ("risk","loss"), strict=True):
            de = m["test"][field]-k["test"][field]
            dh = m[h][field]-k[h][field]
            target.update({source+"_test":de, source+"_holdout":dh, source:dh-de})
        targets.append(target)
    return metrics, gaps, targets


def read(folder):
    forecasts = frozen.check(folder)
    targets = c.table(folder/"targets.csv")
    counted = c.table(folder/"metrics.csv.gz")
    metrics = {(r["world"],r["rep"],r["profile"],r["period"]):r for r in counted}
    if len(metrics)!=len(counted) or len(metrics)!=len(arc.history_keys())*2*(4+len(ec.FUTURES)):
        raise ValueError("Incomplete scores")
    panel = []
    for pred,y in zip(forecasts, targets, strict=True):
        if any(pred[k]!=y[k] for k in ("world","rep","horizon",*ec.PROFILES,"test_x","target_x")):
            raise ValueError("Models or data differ from sealed prediction")
        unit = y["world"],y["rep"]
        for source,field in zip(SOURCES,("risk","loss"),strict=True):
            differences = []
            for period in ("test",y["horizon"]):
                a,b = (float(metrics[(*unit,p,period)][field]) for p in ec.PROFILES)
                differences.append(a-b)
            if (float(y[source])!=differences[1]-differences[0]
                    or float(y[source+"_test"])!=differences[0]
                    or float(y[source+"_holdout"])!=differences[1]):
                raise ValueError("Target reconstruction failed")
        panel.append({**pred,**y})
    return panel, metrics


def errors(group, src, method):
    y = np.array([float(r[src]) for r in group])[:,None]
    columns = [f"shuffle{j}" for j in range(8)] if method=="shuffle" else [method]
    f = np.array([[float(r[k]) for k in columns] for r in group])
    err = f-y
    mse = np.mean(err**2,axis=1)
    result = dict(mean_R=y.mean(), mean_prediction=f.mean(), rmse=np.sqrt(mse.mean()),
                  mae=np.abs(err).mean(), bias=err.mean(), sign=np.mean(np.sign(y)==np.sign(f)),
                  positive_target=np.mean(y>0), positive_prediction=np.mean(f>0))
    return result,mse


def decisions(group, source, ids):
    _, order = errors(group, source, "order")
    mean_a = order[ids].mean(axis=1)
    tests = []
    for method in CONTROLS:
        _, other = errors(group, source, method)
        mean_b = other[ids].mean(axis=1)
        for label, fn in (("relative",lambda a,b:a-.95**2*b),
                          ("absolute",lambda a,b:np.sqrt(a)-np.sqrt(b)+.0001)):
            values = fn(mean_a,mean_b)
            lower,lo,hi,upper = np.quantile(values,[.005,.025,.975,.995])
            tests.append(dict(source=source, control=method, criterion=label,
                              delta=fn(order.mean(),other.mean()), lower=lower, low=lo, high=hi,
                              upper=upper, passed=int(upper<0), excluded=int(lower>=0)))
    return tests


def analyze(folder):
    panel,metrics = read(folder)
    by_scenario, gate = [], []
    ids = arc.bootstrap(45)
    for h in ec.FUTURES:
        group = [r for r in panel if r["horizon"]==h]
        for src in SOURCES:
            if h=="far":
                gate.extend(decisions(group,src,ids))
            for world in ("all", *ec.WORLDS):
                subset = [r for r in group if world=="all" or r["world"]==world]
                for method in METHODS:
                    stats,_ = errors(subset,src,method)
                    by_scenario.append(dict(source=src, horizon=h, world=world, method=method,
                                            n=len(subset), **stats))
    primary = [r for r in gate if r["source"]=="expected"]
    summary = dict(transfer=all(t["passed"] for t in primary),
                   excluded=any(t["excluded"] for t in primary),
                   count_passed=sum(t["passed"] for t in primary),
                   n=len(arc.history_keys()), decisions=primary)
    gaps = c.table(folder/"gaps.csv.gz")
    if len(gaps)!=2*len(panel):
        raise ValueError("Missing or repeated gaps")
    averages = []
    for h in ec.FUTURES:
        for p in ec.PROFILES:
            g = [r for r in gaps if r["horizon"]==h and r["profile"]==p]
            record = dict(horizon=h, profile=p)
            record.update({field:np.mean([float(r[field]) for r in g])
                           for field in g[0] if field not in ("world","rep","horizon","profile")})
            for name in (*c.PERIODS, h):
                m = [metrics[(r["world"],r["rep"],p,name)] for r in g]
                prefix = "H" if name==h else name
                for field in ("auc","brier","slope","rate","calibration","risk"):
                    record[prefix+"_"+field] = np.mean([float(row[field]) for row in m])
            averages.append(record)
    return {"errors.csv":c.csv_bytes(by_scenario), "criteria.csv":c.csv_bytes(gate),
            "means.csv":c.csv_bytes(averages), "summary.json":c.encode(summary)}


def inputs():
    return {**frozen.inputs(), "src/boostpaths/early_scoring.py": c.digest(__file__)}


def run(folder, mode, jobs):
    snapshot = inputs()
    frozen.check(folder)
    if mode!="verify":
        arc.tables(folder, arc.parallel(reveal, arc.history_keys(), jobs), FILES, mode=="score")
    outputs = analyze(folder)
    for name,data in outputs.items():
        arc.write_or_check(folder/name, data, mode=="score")
    if inputs()!=snapshot:
        raise ValueError("Input changes during reveal")
    arc.manifest(45, folder, snapshot, (*frozen.FROZEN,*FILES,*outputs), mode=="score")
    print("045", mode, "verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("score","verify","refit"))
    cli.add_argument("--out",type=Path, default=Path("results/045"))
    cli.add_argument("--jobs",type=int,default=10)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
