"""209. A familywise null guard for adaptive threshold parity proposals on a fixed grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import comb, exp, log, log1p, prod, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guard209.tails import logp,weighted

OUT = ROOT/"results/209"
SIZES = (512,2048,8192)
CASES = ("median","quarter","eighth","mixed","random","main","weak","null")
MODES = ("raw","veto","single","choice")
REPS = 128
ALPHA = .05
OFFSET = 209000


def proposals(cells,y,stream):
    """Only features, outcomes and the tie stream reach this function."""
    from research.grow206 import run as sim
    import numpy as np
    start = sim.starts(cells,y,stream)["growall"]
    grown = sim.fit(cells,y,start,"growall",2,stream)["cuts"]
    values = np.stack([sim.sweep._cut_scores(c,np.ones(len(y)),y,y.sum()) for c in cells])
    j,k = np.unravel_index(values.argmax(),values.shape)
    single = ((int(j),int(k)+1),)

    def counts(cuts):
        right = sim.sign(cells,cuts)>0
        return dict(cuts=cuts,right=int(right.sum()),both=int(y[right].sum()))
    return dict(raw=counts(grown),single=counts(single))


def trial(job):
    from research.grow206 import run as sim
    import numpy as np
    case,n,rep = job
    cells,y,truth,amplitude = sim.sample(case,n,OFFSET+rep)
    selected = proposals(cells,y,sim.key(case,n,OFFSET+rep))
    digest = sha256(cells.tobytes()+y.astype(np.uint8).tobytes()).hexdigest()
    return dict(case=case,n=n,rep=rep,hash=digest,positive=int(y.sum()),
                truth=truth,amplitude=amplitude,**selected)


def valid(cuts):
    return (len({j for j,k in cuts})==len(cuts)<=4 and
            all(type(j) is type(k) is int and 0<=j<8 and 1<=k<=7 for j,k in cuts))


def evaluate(row):
    n,m = row["n"],row["positive"]
    if not valid(row["truth"]) or not 1<=len(row["raw"]["cuts"])<=4 or len(row["single"]["cuts"])!=1:
        raise ValueError("Invalid support")
    options = []
    for mode in ("raw","single"):
        info = row[mode]
        if not valid(info["cuts"]):
            raise ValueError("Invalid candidate")
        value = weighted(logp(n,m,info["right"],info["both"]),8,len(info["cuts"]))
        options.append((value,info))
    null = dict(cuts=(),right=n,both=m)
    def accept(item):
        return item[1] if item[0]<=log(ALPHA) else null
    choices = (row["raw"],accept(options[0]),accept(options[1]),accept(min(options,key=lambda item:item[0])))
    truth = dict(row["truth"])
    et = prod(1-k/4 for k in truth.values())
    intercept = 4*(m/n-.5)
    amplitude = row["amplitude"]
    prob = .5+amplitude*et
    constant = log1p(exp(intercept))-prob*intercept
    result = {}
    for mode,choice in zip(MODES,choices,strict=True):
        cuts = dict(choice["cuts"])
        v = 2*choice["right"]/n-1
        b = ((2*choice["both"]-m)/n-v*m/n)/(.25*(1-v*v)+.01)
        a = intercept-b*v
        es = prod(1-k/4 for k in cuts.values())
        ets = prod(1-abs(truth.get(j,0)-cuts.get(j,0))/4 for j in truth.keys()|cuts.keys())
        risk = (.5*(1+es)*log1p(exp(a+b))+.5*(1-es)*log1p(exp(a-b))
                -a*prob-b*(.5*es+amplitude*ets))
        result[mode] = dict(accepted=int(bool(cuts)),order=len(cuts),correct=int(cuts==truth),
                            risk=risk,excess=risk-constant)
    return result


def upper(k,n):
    """One-sided Clopper-Pearson upper bound by inversion."""
    if k==n:
        return 1.
    l,r = k/n,1.
    for _ in range(60):
        p = (l+r)/2
        if sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))>ALPHA:
            l = p
        else:
            r = p
    return r


def aggregate(records):
    out = StringIO()
    writer = None
    ids = set()
    for case,n in product(CASES,SIZES):
        results = []
        for rep in range(REPS):
            row = next(records)
            expected = {"null":0.,"weak":.08}.get(case,.3)
            if ((row["case"],row["n"],row["rep"])!=(case,n,rep)
                    or row["hash"] in ids or len(bytes.fromhex(row["hash"]))!=32
                    or row["amplitude"]!=expected
                    or len(row["truth"])!={"null":0,"main":1,"weak":1}.get(case,4)):
                raise ValueError("Invalid sample identity or law")
            ids.add(row["hash"])
            results.append(evaluate(row))
        for mode in MODES:
            d = [v[mode]["risk"]-v["raw"]["risk"] for v in results]
            k = sum(v[mode]["accepted"] for v in results)
            entry = dict(case=case,n=n,method=mode,reps=REPS,accepted_count=k,
                         correct_count=sum(v[mode]["correct"] for v in results),
                         **{name:mean(v[mode][name] for v in results) for name in results[0][mode]},
                         delta=mean(d),se=stdev(d)/sqrt(REPS),null_upper=upper(k,REPS) if case=="null" else "")
            if writer is None:
                writer = csv.DictWriter(out,fieldnames=entry.keys(),lineterminator="\n")
                writer.writeheader()
            writer.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in entry.items()})
    if next(records,None) is not None:
        raise ValueError("Extra record")
    return out.getvalue().encode()


def check209():
    saved = (OUT/"runs.jsonl").read_bytes()
    if aggregate(map(json.loads,saved.splitlines()))!=(OUT/"means.csv").read_bytes():
        raise ValueError("Changed summaries")
    print("209 verified 3072 trials including both proposals, 96 paired summaries.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--replay",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = pool.map(trial,product(CASES,SIZES,range(REPS)),chunksize=12)
            body = b"".join((json.dumps(x,sort_keys=True,separators=(',',':'))+"\n").encode() for x in rows)
        summary = aggregate(map(json.loads,body.splitlines()))
        for name,value in (("runs.jsonl",body),("means.csv",summary)):
            if args.build:
                with (OUT/name).open("xb") as f:
                    f.write(value)
            elif (OUT/name).read_bytes()!=value:
                raise ValueError("Replay changed "+name)
    check209()


if __name__=="__main__":
    main()
