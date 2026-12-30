"""Freeze the refit queue, then score each new unique fit exactly once."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns
from types import SimpleNamespace
import numpy as np
from scipy.special import expit

from research.angle245 import paired

from research.angle245 import audit, branch, controls as c, decisions as d, fresh
from boostpaths.angle_paths import AnglePath


def signature():
    c.stamp(fresh.REGISTER,fresh.signature())
    _,_,pool,available,picks = d.prepare()
    return d.make_lock(pool,available,picks)


@lru_cache(maxsize=1)
def inputs():
    # Keep neither the individual rows nor any predictions in the refit lock.
    old,_,pool,_,_ = d.prepare()
    return pool,audit.metadata(old)


def validate(key,r):
    pool,meta = inputs()
    audit.validate(key,r,meta[key[:2]],pool[key]["trial"])


def structure(model):
    counts = model.counts_
    forest = SimpleNamespace(counts_=counts[:,:8],rules_=model.rules_,values_=model.values_,
                             thresholds_=model.thresholds_)
    result = c.prior.structure(forest)
    price,gain,norm = counts[:,8:].sum(axis=0).tolist()
    result["stats"].update(price=price,gain=gain,norm=norm)
    return result


def refit(m,trial,pack):
    if m not in d.BRANCH:
        return c.prior.refit(m,*pack[:2],dict(trials=[trial],indices=[0]))
    start = process_time_ns()
    model = AnglePath(**dict(trial["params"],n_estimators=trial["rounds"])).fit(*pack[:2])
    return model,model,process_time_ns()-start


def job(key):
    t,s,m,slot = key
    branch.warm()
    pool,meta = inputs()
    if (t,s) in d.NEW:
        pack = fresh.registered(t,s)
    else:
        pack,actual = c.search.inputs(t,s)
        if actual!=meta[t,s]:
            raise ValueError("Changed inputs")
    trial = pool[key]["trial"]
    fitted,native,ns = refit(m,trial,pack)
    scores,times = c.old.scores(fitted,pack,t,m in d.OWN)
    tree = {}
    if m in d.OWN:
        tree = structure(fitted) if m in d.BRANCH else c.prior.structure(fitted)
    start = process_time_ns()
    game = c.prior.panel.measure(key[:3],fitted,native,pack,scores["attribution"])
    loss = None
    if (t,s) in d.NEW:
        p = np.clip(expit(fitted.decision_function(pack[2])),1.e-15,1.-1.e-15)
        loss = -np.where(pack[3],np.log(p),np.log1p(-p))
        if loss.mean()!=scores["logloss"]:
            raise ValueError("Individual test losses")
    return dict(key=list(key),ns=dict(refit_ns=ns,game_ns=process_time_ns()-start,**times),
                scores=scores,game=game,tree=tree,rounds=trial["rounds"]),loss


def verify_archive(keys):
    records = c.by_key(d.FITS)
    if list(records)!=keys:
        raise ValueError("Unexpected order")
    for k,r in records.items():
        validate(k,r)
    return records


def calculate(args,keys,token):
    if args.build and d.FITS.exists():
        raise FileExistsError("Use --replay")
    before = verify_archive(keys) if args.replay else {}
    records,losses = {},{}
    cache = Path("outputs/angle245")/token
    cache.mkdir(parents=True,exist_ok=True)
    pool,_ = inputs()
    def priority(k):
        return k[0]!="year",k[0]!="sgemm",-pool[k]["trial"]["rounds"],k
    with ProcessPoolExecutor(args.workers) as workers:
        queue = {}
        for k in sorted(keys,key=priority):
            path = cache/("-".join(map(str,k))+".json")
            if args.build and path.is_file() and k[:2] not in d.NEW:
                records[k] = json.loads(path.read_bytes())
                validate(k,records[k])
            else:
                queue[workers.submit(job,k)] = k,path
        for future in as_completed(queue):
            k,path = queue[future]
            result,loss = future.result()
            if loss is not None:
                losses[k[0],k[2]] = loss
            r = json.loads(c.source.encode(result))
            validate(k,r)
            if args.replay:
                if {a:b for a,b in r.items() if a!="ns"}!={
                        a:b for a,b in before[k].items() if a!="ns"}:
                    raise ValueError(("Changed refit",k))
            else:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(d.encode(r))
                tmp.replace(path)
            records[k] = r
            print(len(records),*k,"CPU",round(r["ns"]["refit_ns"]/1.e9,2),flush=True)
    if token!=c.stamp(d.LOCK,signature()):
        raise ValueError("Changed registration")
    paired_csv = d.OUT/"paired.csv"
    blob = paired.render(losses)
    if args.build:
        if not paired_csv.exists():
            with paired_csv.open("xb") as f:
                f.write(blob)
        if paired_csv.read_bytes()!=blob:
            raise ValueError("Paired summary mismatch")
        with d.FITS.open("xb") as f:
            f.write(b"".join(d.encode(records[k]) for k in keys))
    if paired_csv.read_bytes()!=blob:
        raise ValueError("Paired replay mismatch")
    print("Replicated" if args.replay else "Stored",len(keys),d.FITS)


def main(args):
    lock = signature()
    token = c.stamp(d.LOCK,lock,args.freeze)
    d.verify(lock)
    keys = [tuple(z["key"]) for z in lock["refits"] if z["origin"]==245]
    if args.freeze:
        print("Registered",len(keys),token)
    elif args.build or args.replay:
        calculate(args,keys,token)
    else:
        verify_archive(keys)
        print("Verified",len(keys),d.FITS)


if __name__ == "__main__":
    main(c.arguments())
