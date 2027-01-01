"""Per-fold fit/lock/predict. No scorer or access to the label store."""
from __future__ import annotations

import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import time
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from . import adapters as ad
from .data import PLAN,LOCAL,read,sha
from .design import PROFILES,NUMERIC,EQUAL,ADDITIONAL,budget,profiles
from .inventory import OUT,ROOT,HERE,BASE
from .pilot import memory,fixture

WARM=set()
LIMITS={"short":.25,"budget":1.,"long":4.}


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def atomic(path,b,immutable=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and immutable:
        if path.read_bytes()!=b:
            raise ValueError(f"Sealed object changed: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(b)
    Path(f.name).replace(path)


def save(path,data,immutable=True):
    atomic(path,canonical(data)+b"\n",immutable)


def read_json(path):
    return json.loads(path.read_bytes())


def core_id():
    files=[HERE/f for f in ("adapters.py","data.py","engine.py","design.py","pilot.py","decision_rule.yaml",
                            "PROTOCOL.md","panels.json","SHORTLIST.md","candidates.json","resources.md")]
    files+=[ROOT/"env/regularization/uv.lock"]
    files+=sorted(p for p in (ROOT/"src/boostpaths").rglob("*.py")
                  if "branch_paths" not in p.parts and "consolidated" not in p.parts and p.name!="__init__.py")
    return fingerprint({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                        for p in files})


def modes(method,regime):
    if regime!="main":
        return [regime]
    result=["fixed","uncalibrated",*LIMITS]
    if method in EQUAL:
        result.append("six")
    return result


def entries(panel,limited=False):
    if panel=="smoke":
        return [("main",m) for m in ("constant","axis252","weave262","catboost","lightgbm","xgboost")]
    if panel=="D":
        return ([("main",m) for m in PROFILES]+[("numeric",m) for m in NUMERIC]+
                [("exchangeable",m) for m in ADDITIONAL])
    raise ValueError("S and H require a separate release lock")


def expected(panel,meta,identity):
    rows=[]
    for r in meta:
        for regime,method in entries(panel):
            if r["temporal"] and regime=="exchangeable":
                continue
            p=profiles(method)
            if regime!="main":
                p=p[:1]
            if panel=="smoke":
                p=[(8,4,j) for _,_,j in p]
            spec=dict(panel=panel,task=r["task"],fold=r["fold"],method=method,regime=regime,
                      seed=PLAN["seed"]+r["fold"],version=BASE,code=identity,inputs=fingerprint(r),
                      profiles=[list(v) for v in p],modes=modes(method,regime),B=budget(r["n"][0],r["p"]))
            rows.append(dict(spec,key=fingerprint(spec)))
    random.Random(PLAN["seed"]).shuffle(rows)
    return rows


def smoke_roles():
    from .data import save_roles,seal
    a,b,c,q=fixture()
    x=np.vstack((b["x"],c["x"],q))
    y=np.r_[b["y"],c["y"],(q[:,0]>0).astype(int)]
    groups=np.arange(len(y))//2
    r=save_roles("smoke","fixture",0,x,y,[1,3],groups,[np.arange(200),np.arange(200,288),np.arange(288,312)])
    seal("smoke",[r])


def plan(panel,freeze=False):
    if freeze and panel=="smoke":
        smoke_roles()
    path=OUT/f"{panel}.json"
    meta=read_json(path)
    code=core_id()
    jobs=expected(panel,meta,code)
    manifest=dict(panel=panel,roles=sha(path),code=code,jobs=jobs)
    frozen=OUT/f"{panel}.freeze.json"
    if freeze:
        save(frozen,manifest)
    if manifest!=read_json(frozen):
        raise ValueError("Frozen experiment differs from current code, inputs or profile set")
    return jobs,{(m["task"],m["fold"]):m for m in meta}


def folder(job):
    return LOCAL/"jobs"/job["panel"]/job["key"]


def check_cache(job):
    path=folder(job)
    if not (path/"receipt.json").exists():
        return False
    r=read_json(path/"receipt.json")
    if r["key"]!=job["key"] or sha(path/"lock.json")!=r["lock"]:
        raise ValueError("Job receipt mismatch")
    lock=read_json(path/"lock.json")
    if lock["job"]!=job or [a["profile"] for a in lock["attempts"]]!=job["profiles"]:
        raise ValueError("Incomplete attempt history")
    if set(lock["decisions"])!=set(job["modes"]) or set(r["outputs"])!=set(job["modes"]):
        raise ValueError("Missing mode")
    for mode,s in r["outputs"].items():
        if sha(path/(mode+".npy"))!=s["sha256"]:
            raise ValueError("Prediction cache mismatch")
    return True


def warm(method):
    if method in WARM:
        return
    meta,train,val,q=fixture()
    ad.fit_one(method,meta,train,val,8,4,PLAN["seed"]).predict(q)
    WARM.add(method)


def baseline(y):
    start=time.process_time()
    b=float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    return b,time.process_time()-start


def fit_attempts(job,meta,train,val):
    method=job["method"]
    seed=job["seed"]
    attempts=[]
    models={}
    start_cpu=time.process_time()
    start_wall=time.perf_counter()
    base,basecost=baseline(train["y"])
    for k,(rounds,patience,j) in enumerate(job["profiles"]):
        info=dict(profile=[rounds,patience,j],k=k,status="ok")
        t0=time.process_time()
        if k and t0-start_cpu>4*job["B"] and method not in EQUAL:
            info["status"]="not_started_over_budget"
        else:
            try:
                m=ad.fit_one(method,meta,train,val,rounds,patience,seed,j,job["regime"]=="numeric")
                _,cal=ad.split_valid(val,seed)
                if method in ad.TABLE and not meta["temporal"]:
                    cal=np.ones_like(cal)
                f=np.asarray(m.predict(val["x"][cal]),float)
                error=ad.loss(val["y"][cal],f)
                if bool(getattr(m.model,"fallback_",False)):
                    raise ValueError("Internal training fallback")
                info.update(validation=error,validation_hash=hashlib.sha256(f.tobytes()).hexdigest(),
                    slope=m.slope,intercept=m.intercept,models=len(getattr(m.model,"estimators_",
                                 getattr(m.model,"paths_",[None]))))
                models[k]=m
            except (ValueError,TypeError,RuntimeError,ArithmeticError,MemoryError,AssertionError) as exc:
                info.update(status="failed",error=type(exc).__name__+": "+str(exc).splitlines()[0][:230])
        info.update(cpu=time.process_time()-t0,cumulative=time.process_time()-start_cpu,
                    wall=time.perf_counter()-start_wall)
        attempts.append(info)
    decisions={}
    for mode in job["modes"]:
        status="ok"
        if mode in LIMITS:
            limit=LIMITS[mode]*job["B"]
            valid=[a for a in attempts if a["status"]=="ok" and a["cumulative"]<=limit]
            ids=[min(valid,key=lambda a:a["validation"])["k"]] if valid else []
            last=next((a for a in attempts if a["cumulative"]>limit),attempts[-1])
            if not ids:
                status="over_budget" if any(a["status"]=="ok" for a in attempts) else "failed"
        elif mode=="six":
            last=attempts[-1]
            ids=list(range(6)) if len(models)==6 else []
        else:
            last=attempts[0]
            ids=[0] if 0 in models else []
        if not ids and status=="ok":
            status="failed"
        decisions[mode]=dict(chosen=ids,status=status,cpu=last["cumulative"],wall=last["wall"],
            usable_cpu=sum(a["cpu"] for a in attempts if a["k"]<=last["k"] and
                           (mode not in LIMITS or a["cumulative"]<=LIMITS[mode]*job["B"])),
            models=sum(attempts[i]["models"] for i in ids))
    return dict(job=job,attempts=attempts,base=base,reserve_cpu=basecost,decisions=decisions),models


def get_predictors(models,decision,mode):
    chosen=[models[i] for i in decision["chosen"]]
    if mode=="uncalibrated":
        chosen=[replace(m,slope=1.,intercept=0.) for m in chosen]
    return chosen


def evaluate(chosen,base,x):
    if not chosen:
        return np.full(len(x),base)
    return np.mean([m.predict(x) for m in chosen],axis=0)


def predict_locked(path,meta,models,lock):
    if read_json(path/"lock.json")!=lock:
        raise ValueError("Unlocked validation decisions")
    # Earliest permitted access to the test features.
    q=read(meta,"query")["x"]
    outputs={}
    memo={}
    for mode,decision in lock["decisions"].items():
        key=tuple(decision["chosen"]),mode=="uncalibrated"
        if key not in memo:
            chosen=get_predictors(models,decision,mode)
            try:
                t0=time.perf_counter()
                f=np.asarray(evaluate(chosen,lock["base"],q),dtype="<f8")
                batch=time.perf_counter()-t0
                if f.shape!=(len(q),) or not np.isfinite(f).all():
                    raise ValueError("Nonfinite prediction")
                status=decision["status"]
            except (ValueError,RuntimeError,MemoryError,ArithmeticError) as exc:
                f=np.full(len(q),lock["base"])
                status="inference_failure"
                chosen=[]
                batch=time.perf_counter()-t0
            elapsed=[]
            for j in range(22):
                t0=time.perf_counter_ns()
                evaluate(chosen,lock["base"],q[j%len(q):j%len(q)+1])
                elapsed.append((time.perf_counter_ns()-t0)/1e6)
            median,tail=np.percentile(elapsed[2:],[50,95])
            memo[key]=(f,dict(p50=float(median),p95=float(tail),rss=memory(),batch_s=batch,status=status))
        f,metrics=memo[key]
        from io import BytesIO
        buf=BytesIO()
        np.save(buf,f,allow_pickle=False)
        atomic(path/(mode+".npy"),buf.getvalue())
        outputs[mode]=dict(metrics,sha256=hashlib.sha256(buf.getvalue()).hexdigest())
    save(path/"receipt.json",dict(key=lock["job"]["key"],lock=sha(path/"lock.json"),outputs=outputs))


def replay(job,meta,lock):
    train,val=read(meta,"train"),read(meta,"valid")
    ids=sorted({i for decision in lock["decisions"].values() for i in decision["chosen"]})
    models={}
    for k in ids:
        rounds,patience,j=job["profiles"][k]
        m=ad.fit_one(job["method"],meta,train,val,rounds,patience,job["seed"],j,job["regime"]=="numeric")
        _,cal=ad.split_valid(val,job["seed"])
        if job["method"] in ad.TABLE and not meta["temporal"]:
            cal=np.ones_like(cal)
        f=np.asarray(m.predict(val["x"][cal]),float)
        if hashlib.sha256(f.tobytes()).hexdigest()!=lock["attempts"][k]["validation_hash"]:
            raise ValueError("Validation replay mismatch")
        models[k]=m
    return models


def execute(job,meta,action):
    path=folder(job)
    with threadpool_limits(limits=1):
        if action!="replay" and check_cache(job):
            return "cached"
        warm(job["method"])
        if (path/"lock.json").exists():
            lock=read_json(path/"lock.json")
            if lock["job"]!=job:
                raise ValueError("Wrong validation lock")
            models=replay(job,meta,lock)
        else:
            if action not in ("fit","full"):
                raise ValueError("Need fit before predict")
            lock,models=fit_attempts(job,meta,read(meta,"train"),read(meta,"valid"))
            save(path/"lock.json",lock)
        if action=="fit":
            return "fitted"
        if action=="replay":
            q=read(meta,"query")["x"]
            for mode,d in lock["decisions"].items():
                f=evaluate(get_predictors(models,d,mode),lock["base"],q)
                np.testing.assert_allclose(f,np.load(path/(mode+".npy")),atol=1e-9,rtol=0.)
            return "replayed"
        predict_locked(path,meta,models,lock)
        check_cache(job)
        return "done"


def validate_inputs(meta):
    for m in meta.values():
        for role in ("train","valid","query"):
            f=LOCAL/m["panel"]/role/f"{m['task']}-{m['fold']}.npz"
            if sha(f)!=m["files"][role]:
                raise ValueError("Input file modified")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("panel",choices=("smoke","D"))
    parser.add_argument("action",choices=("freeze","fit","lock","predict","full","replay","close","status"))
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--take",type=int)
    args=parser.parse_args()
    action=args.action
    panel=args.panel
    jobs,meta=plan(panel,action=="freeze")
    validate_inputs(meta)
    if action=="freeze":
        print(panel,len(jobs),jobs[0]["code"])
        return
    if action in ("lock","close","status"):
        checks=[]
        receipts=[]
        for job in jobs:
            path=folder(job)
            if (path/"lock.json").exists():
                lock=read_json(path/"lock.json")
                if lock["job"]!=job or [a["profile"] for a in lock["attempts"]]!=job["profiles"]:
                    raise ValueError("Attempt ledger incomplete")
                checks.append(lock)
            if check_cache(job):
                receipts.append(read_json(path/"receipt.json"))
        print(panel,len(jobs),"locked",len(checks),"predicted",len(receipts),
              "cpu",sum(l["attempts"][-1]["cumulative"] for l in checks))
        if action=="status":
            return
        if len(checks)!=len(jobs):
            raise ValueError("Incomplete locks")
        atomic(OUT/f"{panel}.locks.jsonl",b"".join(canonical(r)+b"\n" for r in checks))
        if action=="close":
            if len(receipts)!=len(jobs):
                raise ValueError("Incomplete predictions")
            save(OUT/f"{panel}.predictions.json",receipts)
        return
    if action!="replay":
        jobs=[j for j in jobs if not check_cache(j)]
    count=len(jobs)
    if args.take:
        jobs=jobs[:args.take]
    print(action,panel,"pending",count,"selected",len(jobs),flush=True)
    failed=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute,j,meta[j["task"],j["fold"]],action):j for j in jobs}
        for n,f in enumerate(as_completed(futures),1):
            j=futures[f]
            try:
                print(n,len(jobs),j["method"],j["task"],j["fold"],f.result(),flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(j["key"])
    if failed:
        raise RuntimeError(f"Incomplete jobs {failed}")


if __name__=="__main__":
    main()
