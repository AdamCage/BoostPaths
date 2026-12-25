"""041. Issuance cohorts under label delays, borrower exclusions and feature drift."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.special import expit, xlogy

from . import temporal_core as c, temporal_consumer, temporal_sba
from . import temporal_treatments as t

SOURCES = {"sba": temporal_sba, "prosper": temporal_consumer}
SIZES = {"sba": 14, "prosper": 2}
HORIZONS = ("near","far")
ORDER = (*c.PERIODS, *HORIZONS)
FAMILIES = ("profiles","tuned","split")
FILES = ("metrics.csv","gaps.csv","drift.csv","validation.csv","monthly.csv")


@lru_cache(maxsize=2)
def source_data(source):
    return SOURCES[source].load()


def seed_for(source,i):
    return 41000000 + 10000*int(source=="prosper") + i*100


def schedule(source,i):
    if i not in range(SIZES[source]):
        raise ValueError("Invalid calendar window")
    width, initial = (12,2007) if source=="sba" else (6,2011)
    start = initial*12+i*width
    intervals = ((-7,-5),(-3,-2),(0,1),(1,2),(2,3))
    return {period:(start+a*width, start+b*width)
            for period,(a,b) in zip(ORDER, intervals, strict=True)}


def partition(month, group, calendar, horizon):
    if (np.any(np.diff(month)<0) or tuple(calendar)!=ORDER or
            any(calendar[a][1]-1+horizon >= calendar[b][0]
                for a,b in (("train","validation"),("validation","test")))):
        raise ValueError("Chronology or label maturity violation")
    ids, seen = {}, np.array([],dtype=group.dtype)
    for k,(begin,end) in calendar.items():
        raw = np.arange(*np.searchsorted(month,[begin,end]))
        kept = raw[~np.isin(group[raw],seen)]
        if len(kept)==0 or np.intersect1d(group[kept],seen).size:
            raise ValueError("Empty window or shared borrower")
        ids[k] = kept
        seen = np.union1d(seen, group[kept])
    return ids


def cohorts(source,i):
    X,y,month,group = source_data(source)
    cal = schedule(source,i)
    ids = partition(month,group,cal,SOURCES[source].HORIZON)
    sub = ids["train"]
    if len(sub)>16000:
        sub = np.sort(np.random.default_rng(seed_for(source,i)).choice(sub,16000,replace=False))
    blocks = {k:c.Cohort(X[j],y[j]) for k,j in ids.items()}
    if any(len(np.unique(b.y))<2 for b in blocks.values()) or len(np.unique(y[sub]))<2:
        raise ValueError("Missing event class")
    return blocks, c.Cohort(X[sub],y[sub]), ids


def drift_report(source,i,blocks,small,ids):
    _,y,month,group = source_data(source)
    rows = []
    for period,(begin,end) in schedule(source,i).items():
        a,b = np.searchsorted(month,[begin,end])
        j = ids[period]
        subset = small if period == "train" else blocks[period]
        rows.append(dict(source=source, window=i, period=period, begin=begin, end=end,
                         raw=b-a, n=len(j), groups=len(np.unique(group[j])), events=int(y[j].sum()),
                         sub_n=len(subset.y), sub_events=int(subset.y.sum()),
                         **c.tm.drift(blocks["train"].X,blocks[period].X)))
    return rows


def monthly(source,i,method,model,blocks,ids):
    month = source_data(source)[2]
    for k in ("test","near","far"):
        z = c.predict(model,blocks[k].X)
        months = month[ids[k]]
        for m in np.unique(months):
            subset = months==m
            y, scores = blocks[k].y[subset], z[subset]
            if y.min()!=y.max():
                values = c.score(y,scores)
            else:
                p = expit(scores)
                values = dict(loss=t.lgb.loss(y,scores),auc=None,gini=None,brier=np.square(p-y).mean(),
                              calibration=p.mean()-y.mean(),slope=None,rate=y.mean(),predicted=p.mean())
            yield dict(source=source, window=i, method=method, period=k, month=m,
                       n=len(y), events=int(y.sum()), **values)


def models(family, blocks, seed):
    train = blocks["train"]
    if family == "profiles":
        for method in c.PROFILES:
            for j in range(8):
                yield method,j,c.lightgbm(train.X, train.y, method, seed+10+j),None,[]
    elif family == "tuned":
        for m,j,model,length,grid in t.interventions(39,train,blocks["validation"],seed):
            yield "lgb_"+m,j,model,length,grid
    elif family == "split":
        for method in ("standard","expected","one","avg64","gaussian"):
            for j in range(1 if method in ("standard","expected") else 4):
                yield method,j,t.split_model(train,method,seed+10+j),None,[]
    else:
        raise ValueError(family)


def evaluate_window(job):
    source,i,family = job
    blocks,small,ids = cohorts(source,i)
    drift = drift_report(source,i,blocks,small,ids) if family=="profiles" else []
    if family=="split":
        blocks["train"] = small
    records, gaps, grid, months = [], [], [], []
    selected = {}
    for method, start, model, length, choices in models(family,blocks,seed_for(source,i)):
        who = dict(source=source,window=i,method=method,start=start)
        path, scores = c.evaluate(model,blocks,length)
        for period,measurement in scores.items():
            rate = measurement["rate"]
            reference = -xlogy(rate,rate)-xlogy(1.-rate,1.-rate)
            records.append(dict(**who,period=period,**path,**measurement,
                                constant=reference, relative_loss=measurement["loss"]-reference))
        for h in HORIZONS:
            gaps.append(dict(**who,horizon=h,**c.differences(scores,h)))
        grid.extend(dict(**who,**item) for item in choices)
        if family=="profiles":
            val = scores["validation"]["loss"]
            if method not in selected or val<selected[method][0]:
                selected[method] = val, model
    for method,(_,model) in selected.items():
        months.extend(monthly(source,i,method,model,blocks,ids))
    return records, gaps, drift, grid, months


def inputs():
    files = ("research/protocols/041.md", "research/temporal-consumer.md", "research/temporal-sba.md",
             "research/temporal-plan.md", "research/temporal-metrics.md", "env/regularization/uv.lock",
             *(f"src/boostpaths/{name}.py" for name in (
                 "temporal_real","temporal_core","temporal_metrics","temporal_treatments",
                 "temporal_sba","temporal_consumer","lgb_history","priority","trajectory",
                 "random_priority","permutation_average","expected_priority")))
    return {f:c.digest(f) for f in files}


def run(folder, jobs, *, refit=False):
    if not refit:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use a new archive directory")
    for name in SOURCES:
        print(name,source_data(name)[0].shape,SOURCES[name].PANEL_SHA256,flush=True)
    snapshot = inputs()
    tasks = [(s,i,f) for s in SOURCES for i in range(SIZES[s]) for f in FAMILIES]
    start = perf_counter()
    outcomes = {}
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(evaluate_window,job):job for job in tasks}
        for future in as_completed(futures):
            info = futures[future]
            outcomes[info] = future.result()
            print(len(outcomes),info,round(perf_counter()-start,1),"seconds",flush=True)
    tables = [[],[],[],[],[]]
    for job in tasks:
        for dest,batch in zip(tables,outcomes[job],strict=True):
            dest.extend(batch)
    if inputs() != snapshot:
        raise ValueError("Inputs changed during fitting")
    for name,rows in zip(FILES,tables,strict=True):
        data = c.csv_bytes(rows)
        if refit:
            if (folder/name).read_bytes() != data:
                raise ValueError(f"{name} differs after refit")
        else:
            (folder/name).write_bytes(data)
    if refit:
        print("All period tables reproduced.")
    else:
        info = dict(inputs=snapshot, stage=41, seconds=perf_counter()-start, jobs=jobs, windows=SIZES,
                    panels={name:source.PANEL_SHA256 for name,source in SOURCES.items()},
                    fits=sum(SIZES.values())*(3*8+3*6+14), python=platform.python_version(),
                    packages={p:version(p) for p in ("lightgbm","numpy","numba","scipy")},
                    files={k:c.digest(folder/k,True) for k in FILES})
        (folder/"training.json").write_bytes(c.encode(info))
        print(info["fits"],"credit model fits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","refit"))
    parser.add_argument("--out",type=Path,default=Path("results/041"))
    parser.add_argument("--jobs",type=int,default=10)
    args = parser.parse_args()
    run(args.out,args.jobs,refit=args.action=="refit")


if __name__ == "__main__":
    main()
