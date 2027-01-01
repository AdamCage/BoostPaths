"""Fixed decisions from public receipts. No private locks or saved models are needed."""
from . import engine as e
import argparse
from contextlib import nullcontext
import hashlib
import io
import numpy as np
from .data import read
from .score import tournament, read_lines


def repeat(job, meta, lock, receipt):
    if job["panel"] in ("D","smoke"):
        manager=nullcontext()
    else:
        from .finalists import no_ctr, deployed, source_check
        if job["panel"]=="H":
            source_check()
        manager=no_ctr() if job["safe_cat"] else nullcontext()
    with e.threadpool_limits(1),manager:
        if job.get("public"):
            from boostpaths import BoostPathsClassifier
            _,public=deployed(job,meta,BoostPathsClassifier,lock)
        else:
            models=e.replay(job,meta,lock)
        q=read(meta,"query")["x"]
        for mode,decision in lock["decisions"].items():
            record=receipt["outputs"][mode]
            if record["status"]=="inference_failure" or not decision["chosen"]:
                f=np.full(len(q),lock["base"])
            elif job.get("public"):
                f=public.decision_function(q)
            else:
                f=e.evaluate(e.get_predictors(models,decision,mode),lock["base"],q)
            b=io.BytesIO()
            np.save(b,np.asarray(f,dtype="<f8"),allow_pickle=False)
            if hashlib.sha256(b.getvalue()).hexdigest()!=record["sha256"]:
                raise ValueError(f"Different prediction bytes for {job['key']} {mode}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=["smoke","D","S","H"])
    p.add_argument("--method")
    p.add_argument("--task")
    p.add_argument("--take",type=int)
    args=p.parse_args()
    panel=args.panel
    tournament(panel,local=False)
    if panel in ("D","smoke"):
        jobs,meta=e.plan(panel)
    else:
        from .finalists import frozen_jobs
        jobs,meta=frozen_jobs(panel)
    locks=read_lines(e.OUT/f"{panel}.locks.jsonl")
    receipts=e.read_json(e.OUT/f"{panel}.predictions.json")
    count=0
    for j,l,r in zip(jobs,locks,receipts,strict=True):
        if (args.method and j["method"]!=args.method) or (args.task and j["task"]!=args.task):
            continue
        repeat(j,meta[j["task"],j["fold"]],l,r)
        count+=1
        print("identical",count,j["method"],j["task"],j["fold"],flush=True)
        if args.take and count>=args.take:
            break
    if not count:
        raise ValueError("No matching jobs")


if __name__=="__main__":
    main()
