"""112. A depth-two witness for a strictly richer logit class."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from research.geometry110 import run as source
from boostpaths.geometry import GeometryBoost
from boostpaths.compact import CompactPath
import numpy as np
import pandas as pd

OUT = Path("results/112")
PROTOCOL = OUT/"protocol.json"
ARCHIVE = OUT/"runs.jsonl"
SEEDS = tuple(range(112011,112027))
U = (0.,.08,.20)
ARMS = ("axis","no_xor","root","terminal","compact","all","wide")
encode = source.encode
digest = source.digest


def estimator(arm,seed):
    opts = dict(depth=2,n_estimators=16,learning_rate=.2,l2=3.,random_state=seed)
    if arm == "compact":
        return CompactPath(**opts, max_order=4, width=4, dense=False)
    return GeometryBoost(**opts, families=arm if arm in ("axis","no_xor") else "all",
                         root_only=arm=="root",terminal=arm=="terminal",screen=1024 if arm=="wide" else 256)


def setup(training):
    if source.setup(training) != json.loads(source.PROTOCOL.read_bytes()):
        raise ValueError("Changed source 110")
    files = [Path("research/depth112")/s for s in ("run.py","plan.md")]
    hash_text = source.bench.previous._source_hash
    return dict(seeds=list(SEEDS),u=list(U),methods={k:estimator(k,0).get_params() for k in ARMS},
                prior=hash_text(source.PROTOCOL),files={f.as_posix():hash_text(f) for f in files})


def entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def design(seed,u):
    rng = np.random.default_rng(seed)
    cols = rng.permutation(12)[:8]
    x = rng.permuted(np.repeat([-1.,1.],2048)[:,None]*np.ones((1,12)),axis=0)
    test = 2.*((np.arange(4096)[:,None]>>np.arange(12))&1)-1.
    def parity(z):
        return z[:,cols[:4]].prod(axis=1), z[:,cols[4:]].prod(axis=1)
    a,b = parity(x)
    y = (rng.random(len(x)) < .5+u*a+(.4-u)*a*b).astype(np.int8)
    a,b = parity(test)
    p = .5+u*a+(.4-u)*a*b
    return x,y,test,p,cols,a,b


def fit(job):
    seed,u,arm = job
    x,y,test,p,cols,a,b = design(seed,u)
    model = estimator(arm,seed).fit(x,y)
    logits = model.decision_function(test)
    baseline,phi = model.explain(test[:8],reference=test[-1])
    err = float(np.max(np.abs(baseline+phi.sum(1)-logits[:8])))
    risk = float(np.mean(np.logaddexp(0.,logits)-p*logits))
    four = joint = 0
    if arm != "compact":
        for tree in model.estimators_:
            root = set(tree.columns[0])
            four += int(root == set(cols[:4]))
            for child in (1,2):
                other = set(tree.columns[child])
                if root | other == set(cols):
                    joint += 1
    return dict(seed=seed,u=u,model=arm,risk=risk,bound=float(entropy(.5+u)),
                bayes=float(entropy(p).mean()),walsh=float(np.mean(a*b*logits)),error=err,
                roots=four,complete_paths=joint,raw_hash=digest(logits),data_hash=digest(x,y,test,p,cols))


def jobs():
    return [(s,u,k) for s in SEEDS for u in U for k in ARMS]


def tables(rows):
    if [(r["seed"],r["u"],r["model"]) for r in rows] != jobs():
        raise ValueError("Incomplete fits")
    checks = {}
    for r in rows:
        key = r["seed"],r["u"]
        if checks.setdefault(key,r["data_hash"]) != r["data_hash"]:
            raise ValueError("Changed inputs")
        if not (0 <= r["error"] <= 1e-10 and r["bayes"]-1e-12 <= r["risk"] < np.inf):
            raise ValueError("Invalid risk or decomposition")
        if r["model"] not in ("all","wide"):
            if r["risk"] < r["bound"]-1e-12 or abs(r["walsh"]) > 1e-12 or r["complete_paths"]:
                raise ValueError("Structural contradiction")
    frame = pd.DataFrame(rows)
    frame["below"] = frame.risk < frame["bound"]-1e-10
    frame["margin"] = frame["bound"] - frame.risk
    g = frame.groupby(["u","model"])
    means = g[["risk","bayes","bound","margin","walsh","roots","complete_paths"]].mean()
    return dict(fits=frame,means=means.assign(sd=g.risk.std(),below=g.below.sum(),
                                              runs=g.size(),error=g.error.max()).reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze","build","replay"):
        mode.add_argument("--"+arg,action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    signature = setup(args.freeze or args.build or args.replay)
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(signature))
        return
    if json.loads(PROTOCOL.read_bytes()) != signature:
        raise ValueError("Protocol changed")
    if args.build and ARCHIVE.exists():
        raise FileExistsError("Use --replay to verify a completed run")
    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(fit,k) for k in jobs()]
            for i,future in enumerate(as_completed(futures)):
                future.result()
                if (i+1)%40 == 0:
                    print(i+1,len(futures),flush=True)
            actual = [f.result() for f in futures]
        if setup(True) != signature:
            raise ValueError("Changed source")
        tables(actual)
        blob = b"".join(map(encode,actual))
        if args.build:
            ARCHIVE.write_bytes(blob)
        elif blob != ARCHIVE.read_bytes():
            raise ValueError("Replay mismatch")
    result = tables(list(map(json.loads,ARCHIVE.read_bytes().splitlines())))
    for name,table in result.items():
        path = OUT/(name+".csv")
        blob = table.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
