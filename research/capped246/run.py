"""Freeze the decisions first. Score the predeclared incumbents and replay them."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import process_time_ns

from research.capped246 import search, audit, records, ledger as l


def job(k,trial,displays):
    start = process_time_ns()
    result = audit.evaluate(k,trial,displays)
    return result,process_time_ns()-start


def calculate(workers,replay):
    search.check()
    _,rows,work,meta = records.verify_lock()
    token = l.hash_file(l.LOCK)
    saved = records.verify()[2] if replay else {}
    if not replay and l.FITS.exists():
        raise FileExistsError("Use --replay")
    folder = l.CACHE/token
    folder.mkdir(parents=True,exist_ok=True)
    ready = {}
    search.init()
    def priority(k):
        n = meta[k[0]]["n"][0]
        return (-n,-int("relay" in work[k]),-max(c["raw"] for c in rows[k]["clock"]),k)
    with ProcessPoolExecutor(workers,initializer=search.init) as pool:
        running = {}
        for k in sorted(work,key=priority):
            dest = folder/("-".join(map(str,k))+".json")
            if not replay and dest.is_file():
                r = json.loads(dest.read_bytes())
                records.validate(k,r,rows[k],work[k],meta)
                ready[k] = r
            else:
                running[pool.submit(job,k,rows[k],work[k])] = k,dest
        for f in as_completed(running):
            k,dest = running[f]
            r,ns = f.result()
            r = json.loads(l.encode(r))
            records.validate(k,r,rows[k],work[k],meta)
            if replay:
                l.require(saved[k]==r,"External replay mismatch "+str(k))
            else:
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(l.encode(r))
                tmp.replace(dest)
            ready[k] = r
            print(len(ready),*k,"CPU",round(ns/1.e9,2),flush=True)
    records.verify_lock()
    l.require(token==l.hash_file(l.LOCK),"Decisions changed")
    if not replay:
        l.save(l.FITS,b"".join(l.encode(ready[k]) for k in work))
    records.verify()
    print("Replicated" if replay else "Stored",len(ready),l.FITS)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    args = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        args.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    if a.freeze:
        search.check()
        if l.LOCK.exists():
            raise FileExistsError(l.LOCK)
        doc,_,jobs,_ = records.lock()
        l.save(l.LOCK,l.encode(doc))
        records.verify_lock()
        print("Registered",len(jobs),l.hash_file(l.LOCK))
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        search.check()
        print("Verified",len(records.verify()[2]),l.FITS)
