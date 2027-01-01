"""Sole evaluator: consume complete, sealed predictions before touching truth."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score

from .data import LOCAL,OUT,ROOT,HERE,sha
from .engine import atomic,canonical,save,read_json,check_cache,folder,plan,fingerprint
from .registry import read_csv
from . import statistics as stats

DIAGNOSTICS=("factorial","trajectory","interactions","tree_controls","field_refit","cohort_controls",
             "maxbias_control","catboost_guard")


def unit_loss(y,logits,units):
    p=np.clip(expit(logits),stats.RULES["clip"],1-stats.RULES["clip"])
    losses=-np.where(y,np.log(p),np.log1p(-p))
    ids=np.unique(units,return_inverse=True)[1].ravel()
    return float((np.bincount(ids,weights=losses)/np.bincount(ids)).mean())


def metrics(y,logits):
    if logits.shape!=y.shape or not len(y) or not np.isfinite(logits).all():
        raise ValueError("Invalid prediction")
    eps=stats.RULES["clip"]
    p=np.clip(expit(logits),eps,1-eps)
    losses=-np.where(y,np.log(p),np.log1p(-p))
    binary=np.ptp(y)>0
    top=np.argsort(-np.abs(p-.5),kind="stable")[:(len(y)+9)//10]
    gaps=np.bincount(np.minimum((10*p).astype(int),9),weights=y-p,minlength=10)
    return dict(loss=float(losses.mean()),auc=float(roc_auc_score(y,p)) if binary else None,
                ap=float(average_precision_score(y,p)) if binary else None,
                brier=float(np.square(p-y).mean()),tail=float(losses[top].mean()),
                ece=float(np.abs(gaps).sum()/len(y)))


def load_truth(meta):
    file=LOCAL/"vault"/meta["panel"]/f"{meta['task']}-{meta['fold']}.npz"
    if sha(file)!=meta["files"]["truth"]:
        raise ValueError("Changed test labels")
    with np.load(file,allow_pickle=False) as f:
        y=f["y"]
    if y.shape!=(meta["n"][2],) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid truth")
    return y


def assert_coverage(jobs,locks,receipts):
    if not jobs or not len(jobs)==len(locks)==len(receipts):
        raise ValueError("Cannot score incomplete manifests")
    if len(set(j["key"] for j in jobs))!=len(jobs):
        raise ValueError("Duplicate job")
    for j,l,r in zip(jobs,locks,receipts,strict=True):
        if j!=l["job"] or r["key"]!=j["key"]:
            raise ValueError("Lock roster mismatch")
        if [a["profile"] for a in l["attempts"]]!=j["profiles"]:
            raise ValueError("Omitted attempt")
        if any(a["k"]!=k or a["status"] not in {"ok","failed","not_started_over_budget"}
               for k,a in enumerate(l["attempts"])):
            raise ValueError("Invalid attempt")
        if set(r["outputs"])!=set(j["modes"]) or set(l["decisions"])!=set(j["modes"]):
            raise ValueError("Partial predictions")
        import hashlib
        if hashlib.sha256(canonical(l)+b"\n").hexdigest()!=r["lock"]:
            raise ValueError("Changed validation decisions")


def read_lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def tournament(panel,local=True):
    jobs=read_json(OUT/f"{panel}.freeze.json")["jobs"]
    locks=read_lines(OUT/f"{panel}.locks.jsonl")
    receipts=read_json(OUT/f"{panel}.predictions.json")
    assert_coverage(jobs,locks,receipts)
    if local and panel in ("D","smoke"):
        actual,_=plan(panel)
        if actual!=jobs:
            raise ValueError("Changed plan")
    elif local:
        from .finalists import frozen_jobs
        actual,_=frozen_jobs(panel)
        if actual!=jobs:
            raise ValueError("Changed finalists")
    rows=[]
    for j,l,r in zip(jobs,locks,receipts,strict=True):
        path=folder(j)
        if local and (not check_cache(j) or read_json(path/"receipt.json")!=r):
            raise ValueError("Changed prediction receipt")
        for mode,measure in r["outputs"].items():
            decision=l["decisions"][mode]
            rows.append(dict(task=j["task"],fold=j["fold"],method=j["method"],mode=mode,
                key=j["key"],file=path/(mode+".npy"),cpu=decision["cpu"],wall=decision["wall"],
                models=decision["models"],**measure))
    return rows


def extra(name,local=True):
    if name=="factorial":
        from . import factorial as method
        method.verify(files=local)
    elif name in DIAGNOSTICS:
        from importlib import import_module
        method=import_module("."+name,__package__)
        method.verify()
    else:
        raise ValueError("Unknown diagnostic")
    rows=[]
    for r in read_lines(method.LEDGER):
        file=method.HOME/r["filename"]
        if not file.resolve().is_relative_to(method.HOME.resolve()) or local and sha(file)!=r["sha256"]:
            raise ValueError("Changed diagnostic file")
        rows.append(dict(task=r["task"],fold=r["fold"],method=r["method"],mode=name,key=fingerprint(r),
                        file=file,cpu=r["cpu"],wall=r["wall"],models=None,p50=r.get("p50"),
                        p95=r.get("p95"),rss=r.get("rss",r.get("peak_rss_mib")),batch_s=r.get("batch_s",r.get("prediction_wall")),
                        status=r["status"],sha256=r["sha256"]))
    return rows


def csv_blob(rows):
    if not rows:
        raise ValueError("Empty ledger")
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def score(panel,diagnostic=None):
    out=OUT/(diagnostic or panel)
    # This first pass MUST completely succeed before the first label read.
    manifest=extra(diagnostic) if diagnostic else tournament(panel)
    metadata=read_json(OUT/f"{panel}.json")
    meta={(m["task"],m["fold"]):m for m in metadata}
    groups={m["task"] for m in metadata if any(a<b for a,b in zip(m["groups"],m["n"]))}
    sets=defaultdict(set)
    for r in manifest:
        k=(r["task"],r["fold"])
        if k not in meta or k in sets[r["mode"],r["method"]] or sha(r["file"])!=r["sha256"]:
            raise ValueError("Bad fold, repeated task or corrupted prediction")
        sets[r["mode"],r["method"]].add(k)
    for mode in {k[0] for k in sets}:
        if len({frozenset(v) for k,v in sets.items() if k[0]==mode})!=1:
            raise ValueError("Unequal coverage")
    save(out/"scoring.json",dict(panel=panel,diagnostic=diagnostic,rows=len(manifest),
                inputs=fingerprint([{k:v for k,v in r.items() if k!="file"} for r in manifest]),
                rules=sha(HERE/"decision_rule.yaml"),scorer=sha(Path(__file__)),statistics=sha(HERE/"statistics.py")))
    rows=[]
    truth={}
    units={}
    if diagnostic=="cohort_controls":
        from .data import read
        units={k:read(meta[k],"query")["u"] for k in set.union(*sets.values())}
    for r in manifest:
        k=r["task"],r["fold"]
        m=meta[k]
        if k not in truth:
            truth[k]=load_truth(m)
        f=np.load(r["file"],allow_pickle=False)
        row=dict(origin="new",panel=panel,mode=r["mode"],method=r["method"],task=k[0],fold=k[1],
                 family=m["family"],p=m["p"],temporal=m["temporal"],grouped=m["task"] in groups,
                 categorical=bool(m["cats"]),n=m["n"][2],**metrics(truth[k],f))
        row.update({s:r.get(s) for s in ("cpu","wall","p50","p95","rss","batch_s","models","status","key","sha256")})
        if units:
            row["unit_loss"]=unit_loss(truth[k],f,units[k])
        rows.append(row)
    atomic(out/"folds.csv",csv_blob(rows))
    return summarize(panel,diagnostic)


def summarize(panel,diagnostic=None):
    out=OUT/(diagnostic or panel)
    rows=read_csv(out/"folds.csv")
    expected=None
    if not diagnostic:
        expected=[(mode,j["task"],j["fold"],j["method"]) for j in
                  read_json(OUT/f"{panel}.freeze.json")["jobs"] for mode in j["modes"]]
    pairs=stats.summarize(rows,panel,out,expected=expected)
    if diagnostic=="factorial":
        from .factorial import contrasts
        families=defaultdict(dict)
        for r in read_csv(out/"families.csv"):
            families[r["family"]][r["method"]]=float(r["loss"])
        combined=[dict(family=f,**contrasts(v)) for f,v in families.items()]
        atomic(out/"effects.csv",csv_blob(combined))
        effects=[]
        for key in list(combined[0])[1:]:
            delta=np.array([r[key] for r in combined])
            means=stats._frequency_matrix(len(delta))@delta
            effects.append(dict(contrast=key,families=len(delta),mean=float(delta.mean()),median=float(np.median(delta)),
                                low=float(np.quantile(means,.025)),high=float(np.quantile(means,.975))))
        atomic(out/"contrasts.csv",csv_blob(effects))
    if panel=="D" and not diagnostic:
        result={}
        for mode in ("budget","fixed","short","long"):
            try:
                result[mode]=stats.select_c(rows,mode=mode)
            except ValueError as exc:
                if mode=="budget" or "completed every fold" not in str(exc):
                    raise
                result[mode]=None
        result.update(losses=sha(out/"folds.csv"),lock=sha(OUT/"D.locks.jsonl"),rule=sha(HERE/"decision_rule.yaml"))
        save(out/"C.json",result)
        print(result)
    print(out,len(rows),"fold scores",len(pairs),"paired comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=["smoke","D","S","H"])
    p.add_argument("--diagnostic",choices=DIAGNOSTICS)
    p.add_argument("--report",action="store_true")
    args=p.parse_args()
    (summarize if args.report else score)(args.panel,args.diagnostic)
