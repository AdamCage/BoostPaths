"""Replay the selected development configuration against the shipping implementation.

No time race and no labels for the outer test. Lock selection comes from D only.
"""
from . import engine as e

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import tempfile
import time

import numpy as np

from .distribution import inputs
from .engine import OUT, LOCAL, read_json, save, fingerprint, atomic, sha, canonical
from .data import read
from .io_parity import explicit
from .score import read_lines, csv_blob

ATOL=1e-9


def roster(role, freeze=False):
    method=read_json(OUT/"D"/"C.json")["budget"]
    mode="budget"
    if role=="U":
        transfer=read_json(OUT/"D"/"U.json")
        if transfer["c"]==transfer["u"]:
            raise ValueError("Identical model, reuse the C replay")
        method,mode=transfer["selected"],transfer["mode"]
    from boostpaths import BoostPathsClassifier
    if BoostPathsClassifier.procedure != method+("-fixed" if mode=="fixed" else ""):
        raise ValueError("Wrong deployment procedure")
    block=OUT/(role+".parity.json")
    plans=read_json(OUT/"D.freeze.json")["jobs"]
    locks=read_lines(OUT/"D.locks.jsonl")
    receipts=read_json(OUT/"D.predictions.json")
    meta={(r["task"],r["fold"]):r for r in read_json(OUT/"D.json")}
    runs=[]
    for j,l,r in zip(plans,locks,receipts,strict=True):
        if j["method"]!=method or j["regime"]!="main":
            continue
        decision=l["decisions"][mode]
        if (j!=l["job"] or r["key"]!=j["key"] or decision["status"]!="ok" or
                r["outputs"][mode]["status"]!="ok" or len(decision["chosen"])!=1):
            raise ValueError("Unusable C/U job")
        k=decision["chosen"][0]
        if role=="U" and mode=="fixed" and k!=0:
            raise ValueError("Unexpected fixed solution")
        runs.append((j,meta[j["task"],j["fold"]],k,l["attempts"][k],r["outputs"][mode]["sha256"],mode))
    if len(runs)!=len(meta) or len({j["key"] for j,*_ in runs})!=len(meta):
        raise ValueError("Incomplete reference")
    obj=dict(method=method,mode=mode,code=inputs(),script=sha(Path(__file__)),folds=len(runs),
             jobs=fingerprint(runs),reference=sha(OUT/"D.locks.jsonl"),atol=ATOL)
    if freeze:
        save(block,obj)
    if read_json(block)!=obj:
        raise ValueError("Changed parity plan")
    return runs,sha(block)


def run(args):
    from boostpaths import BoostPathsClassifier
    role,digest,r=args
    job,meta,k,a,expected,mode=r
    out=LOCAL.parent/"parity"/role/(job["key"]+".json")
    ref=e.folder(job)/(mode+".npy")
    if sha(ref)!=expected:
        raise ValueError("Changed comparison point")
    if out.exists():
        record=read_json(out)
        if record["plan"]!=digest or record["key"]!=job["key"] or record["reference"]!=expected:
            raise ValueError("Changed replay")
        return record
    with e.threadpool_limits(1):
        t,v=read(meta,"train"), read(meta,"valid")
        m=BoostPathsClassifier(random_state=job["seed"],profile=k)
        m.warmup()
        start=time.process_time()
        m.fit(t["x"],t["y"],**explicit(meta,t,v))
        cpu=time.process_time()-start
        err=abs(a["validation"]-m.attempts_[0]["validation"])
        if err>ATOL or m.fallback_:
            raise ValueError("Changed validation loss")
        x=read(meta,"query")["x"]
        logits=m.decision_function(x)
        target=np.load(ref,allow_pickle=False)
        np.testing.assert_allclose(logits,target,atol=ATOL,rtol=0.)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"model.bp"
            m.save(f)
            size=f.stat().st_size
            restored=type(m).load(f)
            np.testing.assert_array_equal(restored.decision_function(x),logits)
        record=dict(role=role,plan=digest,method=job["method"],task=job["task"],fold=job["fold"],
            key=job["key"],reference=expected,profile=k,n=len(x),max_logit_error=float(np.max(abs(target-logits))),
            validation_error=err,validation_bitwise=a["validation_hash"]==m.attempts_[0]["validation_hash"],
            identified=bool(np.array_equal(target,logits)),reload_equal=True,cpu=cpu,bytes=size,**m.structure_)
        save(out,record)
        return record


def check(role,digest,rows):
    if (len(rows)!=99 or any(v["max_logit_error"]>ATOL or v["validation_error"]>ATOL or
            not v["reload_equal"] or v["plan"]!=digest for v in rows)):
        raise ValueError("Failed parity")
    print(role,len(rows),"folds",sum(v["n"] for v in rows),"predictions",
          max(v["max_logit_error"] for v in rows),"max error",
          sum(v["identified"] for v in rows),"bitwise")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["C","U"])
    p.add_argument("action",choices=["freeze","run","check"])
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--take",type=int)
    args=p.parse_args()
    role=args.role
    path=OUT/(role+".parity.csv")
    if args.action=="check":
        from .registry import read_csv
        rows=read_csv(path)
        for r in rows:
            for field in ("max_logit_error","validation_error"):
                r[field]=float(r[field])
            r["n"]=int(r["n"])
            r["identified"]=r["identified"]=="True"
            r["reload_equal"]=r["reload_equal"]=="True"
        check(role,sha(OUT/(role+".parity.json")),rows)
        return
    jobs,digest=roster(role,args.action=="freeze")
    print(role,digest,len(jobs))
    if args.action=="freeze":
        return
    data=[(role,digest,r) for r in jobs[:args.take]]
    finished=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,r) for r in data]
        for j,f in enumerate(as_completed(futures)):
            row=f.result()
            print(j+1,len(data),row["task"],row["fold"],row["max_logit_error"],flush=True)
            finished.append(row)
    if len(finished)==len(jobs):
        check(role,digest,finished)
        atomic(path,csv_blob([dict(sorted(r.items())) for r in sorted(finished,key=lambda r:r["key"])]))


if __name__=="__main__":
    main()
