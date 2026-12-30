"""123. Four independent six-path fits per prediction on the opened 119 design."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import gzip
import json
from pathlib import Path
import time

from research.audit119 import run as audit
from boostpaths.averaged import SplitAveragedBoost
import numpy as np
import pandas as pd

bench, match = audit.bench, audit.match
digest, encode = bench.digest, bench.encode
ROOT = Path("results/123")
PROTOCOL = ROOT/"protocol.json"
ARCHIVE = ROOT/"runs.jsonl.gz"


def history(training):
    config, registry, token, prior = audit.locked(training)
    if audit.checksums() != json.loads((audit.ROOT/"checksums.json").read_bytes()):
        raise ValueError("Changed inputs")
    all_rows = list(map(json.loads,gzip.decompress((audit.ROOT/"runs.jsonl.gz").read_bytes()).splitlines()))
    previous = audit.tables(all_rows,registry,token,audit.first_rows(config,prior))
    first = {(r["task"],r["seed"]): r for r in all_rows if r["model"]=="joint"}
    return config, registry, first, previous["tasks"]


def signature():
    files = ("research/average123/plan.md","research/average123/run.py","src/boostpaths/averaged.py",
             "results/119/checksums.json","results/118/checksums.json")
    return dict(files={f:bench.previous._source_hash(Path(f)) for f in files},
                components={str(s):list(SplitAveragedBoost(random_state=s).seeds()) for s in audit.SEEDS},
                model=SplitAveragedBoost().get_params())


def dataset(task, config, meta):
    seed = audit.SEEDS[0]
    observed, data, _ = bench.prepare(task,seed,task in config["categorical_tasks"])
    if observed != config["splits"][task][str(seed)]:
        raise ValueError("Changed design")
    x,y,test,yt,_,_,groups,_ = data
    if digest(x,y,test,groups)!=meta["input_hash"]:
        raise ValueError("Changed feature groups")
    splits = {j:bench.previous.split(x,y,j) for s in audit.SEEDS
              for j in SplitAveragedBoost(random_state=s).seeds()}
    hashes = {str(j):digest(*v) for j,v in splits.items()}
    if len(splits)!=8 or any(hashes[str(s)]!=meta["splits"][str(s)] for s in audit.SEEDS):
        raise ValueError("Unpaired internal splits")
    return hashes, (x,y,test,yt,groups,splits)


def measure(task,seed,data):
    x,y,test,yt,groups,splits = data
    model = SplitAveragedBoost(random_state=seed)
    validation = [splits[s][1] for s in model.seeds()]
    start = time.process_time()
    model.fit(x,y,validation_splits=validation)
    cpu = time.process_time()-start
    components, logits = [], []
    for c in model.components_:
        f = c.decision_function(test)
        logits.append(f)
        components.append(dict(raw_hash=digest(f),curves_hash=digest(*c.validation_curves_),
                               rounds=c.rounds_.tolist(),weights=c.weights_.tolist(),
                               evaluated=list(map(len,c.validation_curves_)),
                               **bench.previous.metrics(f,yt)))
    raw = model.decision_function(test)
    np.testing.assert_allclose(raw,np.mean(logits,axis=0),atol=1e-10,rtol=0.)
    loss = lambda z: float(np.mean(np.logaddexp(0.,z)-yt*z))
    scores = match.collect(task,audit.SLOTS[seed],"tail",model,x,y,test,groups)
    return dict(task=task,seed=seed,components=components,cpu=cpu,explain=scores,
                raw_hash=digest(raw),jensen=float(np.mean(list(map(loss,logits))))-loss(raw),
                **bench.previous.metrics(raw,yt))


def execute(config,registry,stored,workers):
    jobs,rows = {},{}
    with ProcessPoolExecutor(workers,initializer=bench.warm) as pool:
        for task in sorted(registry,key=lambda t:-registry[t]["n_train"]*registry[t]["features"]):
            observed, data = dataset(task,config,registry[task])
            if observed!=stored[task]:
                raise ValueError(f"Different split hashes on {task}")
            for seed in audit.SEEDS:
                jobs[pool.submit(measure,task,seed,data)] = task,seed
        for future in as_completed(jobs):
            key = jobs[future]
            r = future.result()
            if key!=(r["task"],r["seed"]):
                raise ValueError("Wrong result key")
            rows[key] = r
            print(len(rows),"/",len(jobs),key,flush=True)
    return [rows[k] for k in sorted(rows)]


def tables(rows, registry, first, previous):
    expected = {(t,s) for t in registry for s in audit.SEEDS}
    indexed = {}
    for r in rows:
        t,s = key = r["task"],r["seed"]
        if key not in expected:
            raise ValueError("Unexpected measurement")
        expected.remove(key)
        ref,meta = first[key],registry[t]
        parts = r["components"]
        if len(parts)!=4 or any(parts[0][k]!=ref[k] for k in
                ("raw_hash","pred_hash","curves_hash","rounds","weights","evaluated")):
            raise ValueError("Unpaired first component")
        e = r["explain"]
        if (r["raw_hash"]!=e["raw_hash"] or e["seed"]!=audit.SLOTS[s] or e["method"]!="tail"
                or any(e[k]!=meta[k] for k in ("n","groups","eligible","design_hash"))
                or not (0<=e["error"]<1e-8 and 0<=e["group_error"]<1e-8)
                or any(check.get("error",0.)>=1e-8 for check in e["oracle"].values())
                or not r["jensen"]>=-1e-12 or not r["cpu"]>0):
            raise ValueError("Invalid prediction or explanations")
        for p in parts:
            if (not bench.matched._probabilities(p["weights"],6) or
                    len(p["rounds"])!=6 or len(p["evaluated"])!=6 or
                    not all(1<=n<=m<=768 for n,m in zip(p["rounds"],p["evaluated"]))):
                raise ValueError("Invalid component")
        indexed[key] = dict(r,model="tail",features=meta["features"],n_test=meta["n_test"])
    if expected:
        raise ValueError("Incomplete panel")
    measurements = []
    for task in sorted(registry):
        a,b = [indexed[task,s] for s in audit.SEEDS]
        line = match.pair(a,b)
        single = previous[(previous.task==task)&(previous.model=="joint")].iloc[0]
        if line["eligible"]:
            for name in ("fraction90","top3","mask_win"):
                line["single_"+name] = single[name]
                line["delta_"+name] = line[name]-single[name]
        for name in ("logloss","cpu","jensen","auc","brier"):
            line[name] = (a[name]+b[name])/2
        line["single_loss"] = (a["components"][0]["logloss"]+b["components"][0]["logloss"])/2
        line["delta_loss"] = line["logloss"]-line["single_loss"]
        measurements.append(line)
    frame = pd.DataFrame(measurements)
    others = previous[previous.model!="joint"]
    keys = ["task","model","eligible","fraction90","top3","mask_win"]
    effects = match.bounds(pd.concat([frame[keys],others[keys]],ignore_index=True))
    frame["model"] = "averaged"
    summary = {k:frame[k].mean() for k in ("logloss","single_loss","delta_loss","cpu","jensen","auc","brier")}
    summary["wins"] = int((frame.delta_loss < -1e-12).sum())
    eligible = frame[frame.eligible]
    for k in ("top3","fraction90","mask_win","exact_top3","exact_agree",
              "single_top3","single_fraction90","single_mask_win"):
        summary[k] = eligible[k].mean()
    summary["more_stable"] = int((eligible.delta_top3>1e-12).sum())
    summary["less_stable"] = int((eligible.delta_top3< -1e-12).sum())
    summary["external_pass"] = int(effects[effects.family=="libraries"].pass_3pp.sum())
    return dict(tasks=frame,effects=effects,summary=pd.DataFrame([summary]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    config,registry,first,previous = history(args.freeze or args.build or args.replay)
    if args.freeze:
        sign = signature()
        hashes = {t:dataset(t,config,m)[0] for t,m in registry.items()}
        if sign!=signature():
            raise ValueError("Sources changed during registration")
        ROOT.mkdir(exist_ok=True,parents=True)
        with PROTOCOL.open("xb") as f:
            f.write(encode(dict(**sign,splits=hashes)))
        print("Registered 48 sets of four component fits")
        return
    sign = json.loads(PROTOCOL.read_bytes())
    hashes = sign.pop("splits")
    if sign!=signature() or set(hashes)!=set(registry):
        raise ValueError("Stale registration")
    if args.build:
        if ARCHIVE.exists():
            raise FileExistsError("Use --replay")
        rows = execute(config,registry,hashes,args.workers)
    else:
        rows = list(map(json.loads,gzip.decompress(ARCHIVE.read_bytes()).splitlines()))
    result = tables(rows,registry,first,previous)
    if args.replay:
        fresh = execute(config,registry,hashes,args.workers)
        tables(fresh,registry,first,previous)
        for old,new in zip(rows,fresh,strict=True):
            if dict(old,cpu=0)!=dict(new,cpu=0):
                raise ValueError("Replay mismatch")
        print("Verified 192 fits and 48 sets of explanations.")
    if sign!=signature():
        raise ValueError("Sources changed during training")
    if args.build:
        with ARCHIVE.open("xb") as f:
            f.write(gzip.compress(b"".join(encode(r) for r in rows),mtime=0))
    for k,v in result.items():
        p = ROOT/(k+".csv")
        blob = v.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            p.write_bytes(blob)
        elif p.read_bytes()!=blob:
            raise ValueError(f"Different {k}")
    print(result["summary"].round(6).to_string(index=False))


if __name__=="__main__":
    main()
