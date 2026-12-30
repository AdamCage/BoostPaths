"""Two-level proposal coverage, selection and conditional population risk."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from research.depth112 import run as source
from boostpaths.joint import PairedPredicateBoost
import numpy as np
import pandas as pd

OUT = Path("results/115")
SEEDS = tuple(range(115011,115027))
WIDTHS = (12,32,100)
ARMS = ("geometry","axis","blind","greedy","contrast","reuse","joint")
encode, digest = source.encode, source.digest


def hash_file(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py",".md"):
        data = data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def estimator(name,seed):
    if name=="geometry":
        return source.estimator("all",seed)
    return PairedPredicateBoost(n_estimators=16,learning_rate=.2,random_state=seed,
             strategy=name if name in ("greedy","contrast") else "joint",
             guard=name!="reuse", axis_only=name=="axis",guided=name!="blind")


def signature():
    files = ("src/boostpaths/joint.py","research/joint115/run.py","research/joint115/plan.md",
             "research/depth112/run.py","results/114/manifest.json","env/regularization/uv.lock",
             "src/boostpaths/geometry.py","src/boostpaths/geometry_kernel.py",
             "src/boostpaths/contrast_kernel.py","src/boostpaths/direction_kernel.py")
    return dict(seeds=list(SEEDS),widths=list(WIDTHS),strength=list(source.U),
                methods={a:estimator(a,0).get_params() for a in ARMS},
                sources={p:hash_file(p) for p in files})


def design(width,seed,u):
    rng = np.random.default_rng([seed,width])
    cols = rng.permutation(width)[:8]
    x = rng.permuted(np.repeat([-1.,1.],2048)[:,None]*np.ones((1,width)),axis=0)
    def prob(z):
        a,b = z[:,cols[:4]].prod(axis=1),z[:,cols[4:]].prod(axis=1)
        return .5+u*a+(.4-u)*a*b
    y = (rng.random(len(x)) < prob(x)).astype(np.int8)
    def cube(k):
        return 2.*((np.arange(2**k)[:,None]>>np.arange(k))&1)-1.
    noise = cube(4) if width==12 else rng.choice([-1.,1.],(32,width-8))
    test = np.empty((256*len(noise),width))
    test[:,cols] = np.tile(cube(8),(len(noise),1))
    test[:,np.setdiff1d(np.arange(width),cols)] = np.repeat(noise,256,axis=0)
    return x,y,test,prob(test),cols


def covers(lists,cols):
    target = frozenset(cols)
    available = {frozenset(s) for s in lists if frozenset(s) <= target and len(set(s))==4}
    return any(target-s in available for s in available)


def fit(job):
    width,seed,u,name = job
    x,y,test,p,cols = design(width,seed,u)
    model = estimator(name,seed)
    start = time.process_time()
    model.fit(x,y)
    cpu = time.process_time()-start
    f = model.decision_function(test)
    a, terms = model.explain(test[:8],reference=test[-1])
    paths = [any(set(t.columns[0])|set(t.columns[j])==set(cols) for j in (1,2))
             for t in model.estimators_]
    any_pair, selected = None,None
    if name!="geometry":
        any_pair = covers(model.initial_supports_,cols)
        selected = covers(model.initial_pair_,cols)
    return dict(width=width,seed=seed,u=u,model=name,cpu=cpu,
                risk=float(np.mean(np.logaddexp(0.,f)-p*f)),bayes=float(source.entropy(p).mean()),
                bound=float(source.entropy(.5+u)), offered=any_pair, nominated=selected,
                accepted=paths[0],ever=any(paths),count=sum(paths),
                error=float(np.max(abs(a+terms.sum(1)-f[:8]))),
                data_hash=digest(x,y,test,p,cols),raw_hash=digest(f))


def jobs():
    return [(w,s,u,n) for w in WIDTHS for s in SEEDS for u in source.U for n in ARMS]


def tables(rows):
    if [(r["width"],r["seed"],r["u"],r["model"]) for r in rows] != jobs():
        raise ValueError("Unexpected coverage")
    paired, control = {}, {}
    for r in rows:
        key = r["width"],r["seed"],r["u"]
        if paired.setdefault(key,r["data_hash"])!=r["data_hash"]:
            raise ValueError("Unpaired design")
        if r["width"]==12 and r["model"] in ("joint","blind"):
            if control.setdefault(key,r["raw_hash"])!=r["raw_hash"]:
                raise ValueError("Unnecessary scan changed the small dictionary")
        if r["model"]!="geometry" and not r["accepted"]<=r["nominated"]<=r["offered"]:
            raise ValueError("Inconsistent first proposal")
        if (not 0<=r["error"]<1e-9 or r["risk"]<r["bayes"]-1e-12
            or not r["ever"] and r["risk"]<r["bound"]-1e-10):
            raise ValueError("Invalid risk or explanation")
    frame = pd.DataFrame(rows)
    frame["below"] = frame.risk < frame["bound"]-1e-10
    for col in ("offered","nominated"):
        frame[col] = pd.array(frame[col],dtype="Int64")
    g = frame.groupby(["width","u","model"])
    means = g[["risk","bayes","bound","count","cpu"]].mean()
    for col in ("offered","nominated","accepted","ever","below"):
        means[col] = g[col].sum(min_count=1)
    return dict(fits=frame,means=means.assign(sd=g.risk.std(),runs=g.size(),error=g.error.max()).reset_index())


def run(out,signature,jobs,fit,tables):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze","build","replay"):
        mode.add_argument("--"+arg,action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    protocol = out/"protocol.json"
    journal = out/"runs.jsonl"
    stamp = signature()
    if args.freeze:
        out.mkdir(exist_ok=True,parents=True)
        with protocol.open("xb") as file:
            file.write(encode(stamp))
        return
    if json.loads(protocol.read_bytes()) != stamp:
        raise ValueError("Changed inputs")
    if args.build and journal.exists():
        raise FileExistsError("Use --replay to verify an existing archive")
    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(fit,k) for k in jobs()]
            for i,future in enumerate(as_completed(futures)):
                future.result()
                if (i+1)%25==0:
                    print(i+1,len(futures),flush=True)
            actual = [f.result() for f in futures]
        if signature()!=stamp:
            raise ValueError("Sources changed during training")
        if args.build:
            ordered = list(map(json.loads,map(encode,actual)))
            tables(ordered)
            journal.write_bytes(b"".join(map(encode,actual)))
        else:
            def stable(r):
                return {k:v for k,v in r.items() if k not in ("cpu","predict","explain","rss")}
            saved = list(map(json.loads,journal.read_bytes().splitlines()))
            for i,(before,after) in enumerate(zip(saved,actual,strict=True)):
                if stable(before)!=stable(after):
                    raise ValueError(("Changed fit",i,[k for k in stable(before) if before[k]!=after[k]]))
            print("Replicated",len(saved),"fits, excluding timings and memory")
    result = tables(list(map(json.loads,journal.read_bytes().splitlines())))
    for name,table in result.items():
        path = out/(name+".csv")
        blob = table.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob!=path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


if __name__=="__main__":
    run(OUT,signature,jobs,fit,tables)
