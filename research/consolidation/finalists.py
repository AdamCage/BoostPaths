"""S and H, isolated processes, no access to the vault or previously scored outcomes."""
from __future__ import annotations

from . import engine as e

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from . import adapters as ad, statistics as stats
from .data import PLAN, read
from .design import profiles, budget
from .distribution import inputs, verify_wheel, VERSION
from .engine import ROOT, HERE, OUT, read_json, save, sha, canonical, atomic, fingerprint
from .io_parity import explicit
from .measurement import benchmark, PredictionError
from .registry import read_csv

D = OUT/"D"


def power(winner):
    """Fixed-only U uses its measured losses and the libraries' budget results on D."""
    families = read_csv(D/"families.csv")
    method = winner.removesuffix("-fixed")
    mode = "fixed" if winner.endswith("-fixed") else "budget"
    def losses(m, k):
        return {r["family"]:float(r["loss"]) for r in families if r["method"]==m and r["mode"]==k}
    a = losses(method,mode)
    pairs = []
    for ref in ad.RIVALS:
        b = losses(ref,"budget")
        if not a.keys()==b.keys() or len(a)!=34:
            raise ValueError("Incomplete development scores")
        pairs.append(dict(mode="budget",candidate=winner,reference=ref,
                          sd=float(np.std([a[f]-b[f] for f in sorted(a)],ddof=1))))
    return stats.power_plan(pairs,winner)


def protocol(panel, freeze=False):
    choice = read_json(D/"U.json")
    c, u = choice["c"],choice["u"]
    if panel=="S":
        winner = u
        extra = dict(selection=sha(OUT/"S.json"))
    else:
        winner = read_json(OUT/"S/decision.json")["winner"]
        extra = dict(S=sha(OUT/"S/decision.json"), wheel=verify_wheel()["sha256"], power=power(winner))
    methods = list(dict.fromkeys([winner,c,*ad.RIVALS,*ad.BASIC]))
    spec = dict(panel=panel, sources=sha(OUT/"H_sources.json"), c=c, u=u, winner=winner,
                participants=methods, cpu="B", seed=PLAN["seed"], core=e.core_id(),
                implementation=fingerprint(inputs()), selection_code=sha(D/"U.json"),
                versions={p:sha(HERE/p) for p in ("finalists.py","statistics.py","score.py","measurement.py",
                   "io_parity.py","decision_rule.yaml","CONFIRM.md","distribution.py","catboost_guard.py",
                   "verify_stats.py")},
                templates=["folds","tasks","families","ranking","pairs","slices","coverage","inference"],
                **extra)
    path=OUT/f"{panel}.protocol.json"
    if freeze:
        save(path,spec)
    if read_json(path)!=spec:
        raise ValueError("Registered protocol changed")
    return spec


def frozen_jobs(panel,freeze=False):
    spec=protocol(panel)
    ident=fingerprint(spec)
    path=OUT/f"{panel}.json"
    meta=read_json(path)
    if panel=="H" and read_json(OUT/"H.custody.json")["roles"]!=fingerprint(meta):
        raise ValueError("Broken custody")
    jobs=[]
    for r in meta:
        for method in spec["participants"]:
            p=profiles(method.removesuffix("-fixed"))
            if method.endswith("-fixed"):
                p=p[:1]
            data=dict(panel=panel,task=r["task"],fold=r["fold"],method=method,regime="main",
                      seed=spec["seed"]+r["fold"],version=VERSION,code=ident,inputs=fingerprint(r),
                      profiles=[list(v) for v in p],modes=["budget"],B=budget(r["n"][0],r["p"]),
                      public=method==spec["winner"],
                      safe_cat=bool(method=="catboost" and r["cats"] and
                          (r["temporal"] or min(r["groups"][0],r["units"][0])<r["n"][0])))
            jobs.append(dict(data,key=fingerprint(data)))
    random.Random(spec["seed"]).shuffle(jobs)
    content=dict(panel=panel,roles=sha(path),code=ident,jobs=jobs)
    frozen=OUT/f"{panel}.freeze.json"
    if freeze:
        save(frozen,content)
    if content!=read_json(frozen):
        raise ValueError("Changed inputs or finalists")
    return jobs,{(m["task"],m["fold"]):m for m in meta}


@contextmanager
def no_ctr():
    from catboost import CatBoostClassifier
    fit=CatBoostClassifier.fit
    def guarded(self,*a,**kw):
        self.set_params(one_hot_max_size=65535)
        return fit(self,*a,**kw)
    with patch.object(CatBoostClassifier,"fit",guarded):
        yield


def deployed(job,meta,cls,lock=None):
    if job["method"] != cls.procedure:
        raise ValueError("Registered finalist differs from the deployed algorithm")
    t,v=read(meta,"train"), read(meta,"valid")
    args=explicit(meta,t,v)
    selected=lock and lock["decisions"]["budget"]["chosen"]
    if lock and not selected:
        return lock, None
    model=cls(random_state=job["seed"], profile=selected[0] if selected else None)
    model.fit(t["x"],t["y"],**args)
    if lock:
        a=lock["attempts"][selected[0]]
        if model.attempts_[0]["validation_hash"]!=a["validation_hash"]:
            raise ValueError("Changed deployed replay")
        return lock,model
    attempts=model.attempts_
    if [a["profile"] for a in attempts]!=job["profiles"] or model.budget_!=job["B"]:
        raise ValueError("Unexpected deployment configuration")
    best=[] if model.fallback_ else [model.profile_]
    last=next((a for a in attempts if a["cumulative"]>job["B"]),attempts[-1])
    decision=dict(chosen=best,models=model.n_models_,cpu=last["cumulative"],wall=last["wall"],
                  status=model.status_,usable_cpu=sum(a["cpu"] for a in attempts if a["cumulative"]<=job["B"]))
    result=dict(job=job,base=model.prior_,reserve_cpu=model.reserve_cpu_,attempts=attempts,decisions={"budget":decision})
    return result,model if best else None


def source_check():
    import boostpaths
    installed=Path(boostpaths.__file__).resolve().parent
    if not installed.is_relative_to(Path(sys.prefix).resolve()) or installed.is_relative_to(ROOT):
        raise RuntimeError("H requires the external test installation")
    for f,digest in verify_wheel()["files"].items():
        if f.startswith("src/boostpaths/") and sha(installed/f[15:])!=digest:
            raise ValueError("Installed module differs from the wheel")


def execute(job,meta,replay=False):
    import boostpaths
    from boostpaths import BoostPathsClassifier
    if job["panel"]=="H":
        source_check()
    elif Path(boostpaths.__file__).resolve().parent!=(ROOT/"src/boostpaths").resolve():
        raise RuntimeError("S must run against the registered source tree")
    path=e.folder(job)
    if not replay and e.check_cache(job):
        return
    lock=read_json(path/"lock.json") if (path/"lock.json").exists() else None
    if replay and not lock or lock and lock["job"]!=job:
        raise ValueError("Cannot replay unlocked input")
    with e.threadpool_limits(1), no_ctr() if job["safe_cat"] else nullcontext():
        t0=time.process_time()
        if job["public"]:
            BoostPathsClassifier.warmup()
            warm=time.process_time()-t0
            lock,model=deployed(job,meta,BoostPathsClassifier,lock)
        else:
            e.warm(job["method"])
            warm=time.process_time()-t0
            if lock:
                models=e.replay(job,meta,lock)
            else:
                train=read(meta,"train")
                if job["safe_cat"]:
                    from .catboost_guard import THRESHOLD,inspect_model
                    maximum=max(len(np.unique(train["x"][:,j])) for j in meta["cats"])
                    if maximum>THRESHOLD:
                        raise ValueError("Unprotected categorical field")
                lock,models=e.fit_attempts(job,meta,train,read(meta,"valid"))
                if job["safe_cat"]:
                    lock["max_cardinality"]=maximum
                    for k,obj in models.items():
                        lock["attempts"][k]["splits"]=inspect_model(obj.model)
            ids=lock["decisions"]["budget"]["chosen"]
            model=models[ids[0]] if ids else None
        save(path/"lock.json",lock)
        if read_json(path/"lock.json")!=lock:
            raise ValueError("Failed to lock the model")
        q=read(meta,"query")["x"]
        status=lock["decisions"]["budget"]["status"]
        try:
            f,result=benchmark(model,lock["base"],q,job["public"],job["method"])
        except PredictionError as exc:
            f,result=benchmark(None,lock["base"],q,False,job["method"])
            status="inference_failure"
            result.update(error=type(exc.__cause__ or exc).__name__)
        if replay:
            np.testing.assert_allclose(f,np.load(path/"budget.npy",allow_pickle=False),atol=1e-9,rtol=0.)
            return
        stream=io.BytesIO()
        np.save(stream,f,allow_pickle=False)
        atomic(path/"budget.npy",stream.getvalue())
        result.update(status=status,warmup_cpu=warm,sha256=sha(path/"budget.npy"))
        save(path/"receipt.json",dict(key=job["key"],lock=sha(path/"lock.json"),outputs={"budget":result}))
        e.check_cache(job)


def close(panel,jobs):
    from .score import csv_blob,assert_coverage
    locks, receipts, bench = [], [], []
    for job in jobs:
        path=e.folder(job)
        if not e.check_cache(job):
            raise ValueError(f"Incomplete prediction {job['key']}")
        l,r=read_json(path/"lock.json"), read_json(path/"receipt.json")
        locks.append(l)
        receipts.append(r)
        m=r["outputs"]["budget"]
        row={k:job[k] for k in ("panel","task","fold","method","public","safe_cat","key")}
        row.update({k:m.get(k) for k in ("status","trees","stored_trees","nodes","serialized_bytes",
            "serialization","dictionary_bytes","p50","p95","input_p50","input_p95","batch_s","rows_s",
            "rss","warmup_cpu")})
        bench.append(row)
    assert_coverage(jobs,locks,receipts)
    atomic(OUT/f"{panel}.locks.jsonl",b"".join(canonical(l)+b"\n" for l in locks))
    save(OUT/f"{panel}.predictions.json",receipts)
    atomic(OUT/panel/"inference.csv",csv_blob(bench))
    print("sealed",panel,len(jobs))


def decide(panel):
    from tempfile import TemporaryDirectory
    from . import verify_stats as verify
    frozen_jobs(panel)
    spec=protocol(panel)
    out=OUT/panel
    records,roles=verify._roles(panel)
    manifest,_,_=verify._tournament(panel,records,roles)
    rows=verify._scores(out,panel,panel,manifest,roles)
    with TemporaryDirectory() as tmp:
        pairs=stats.summarize(rows,panel,Path(tmp),expected=map(verify._key,manifest))
        for f in Path(tmp).glob("*.csv"):
            verify._same_summary(f,out/f.name)
    if panel=="S":
        c,u=spec["c"],spec["u"]
        result=dict(c=c,u=u,winner=stats.decide_s(pairs,c,u),identity=c==u)
    else:
        n=spec["power"]["required"]
        w=spec["winner"]
        result=dict(winner=w,required=n,**stats.decide_h(pairs,w,required=n))
    result.update(scores=sha(out/"folds.csv"),protocol=sha(OUT/f"{panel}.protocol.json"))
    save(out/"decision.json",result)
    print(result)


def subprocess_job(job,action):
    log=e.LOCAL.parent/"processes"/job["panel"]
    log.mkdir(exist_ok=True,parents=True)
    name=log/(job["key"]+"-"+action+".log")
    for n in range(2):
        with name.open("ab") as f:
            p=subprocess.run([sys.executable,"-B","-u","-m","research.consolidation.finalists",
                              job["panel"],action,"--key",job["key"]],cwd=ROOT,stdout=f,stderr=f)
        if p.returncode==0:
            return n
        if p.returncode==1:
            break
    raise RuntimeError(f"Unfinished process, see {name}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=["S","H"])
    p.add_argument("action",choices=["register","freeze","status","full","replay","close","decide"])
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--take",type=int)
    p.add_argument("--key")
    args=p.parse_args()
    action,panel=args.action,args.panel
    if action=="register":
        print(protocol(panel,True))
        return
    if action=="decide":
        decide(panel)
        return
    jobs,meta=frozen_jobs(panel,action=="freeze")
    if args.key:
        j=next(j for j in jobs if j["key"]==args.key)
        execute(j,meta[j["task"],j["fold"]],action=="replay")
        return
    e.validate_inputs(meta)
    if action=="close":
        close(panel,jobs)
        return
    tasks=[j for j in jobs if not e.check_cache(j) or action=="replay"]
    print(panel,"total",len(jobs),"pending",len(tasks),flush=True)
    if action in ("freeze","status"):
        return
    if args.take:
        tasks=tasks[:args.take]
    with ThreadPoolExecutor(args.workers) as pool:
        futures={pool.submit(subprocess_job,j,action):j for j in tasks}
        for i,future in enumerate(as_completed(futures)):
            retried=future.result()
            j=futures[future]
            print(i+1,len(tasks),j["method"],j["task"],j["fold"],"retry",retried,flush=True)


if __name__=="__main__":
    main()

