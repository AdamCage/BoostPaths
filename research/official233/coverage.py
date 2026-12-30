"""Descriptive audit of column offers on path four. No refitting or model selection."""
import csv
from io import StringIO
from itertools import combinations
import json
from math import comb
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import require

OUT = ROOT/"results/233"
FILE = OUT/"coverage.csv"
ACTIVE = dict(dota=111,scania=170,cellquality=56)


def runs():
    return [json.loads(s) for s in (OUT/"runs.jsonl").read_bytes().splitlines()]


def earlier():
    panel = [json.loads(s)["records"]["pure"] for s in
             (ROOT/"results/232/runs.jsonl").read_bytes().splitlines()]
    stats = {}
    for r in panel:
        pair = r["groups"],r["features"]
        require(stats.setdefault(r["task"],pair)==pair,"232 metadata")
    require(len(stats)==108,"232 source count")
    return [(min(x),median(x),max(x)) for x in zip(*stats.values())]


def histogram(p, columns, k):
    """Count all distinct offered k-sets without storing their tuples.

    For zero-based positions j[0]<...<j[k-1], sum choose(j[i],i+1)
    ranks the subset in colexicographic order, starting at rank zero.
    """
    import numpy as np
    width = columns.shape[1]
    if not 0<k<=width<=p<=170 or not 1<=len(columns)<=768:
        raise ValueError("Invalid proposal space")
    if np.any(columns<0) or np.any(columns>=p) or np.any(np.diff(columns,axis=1)<=0):
        raise ValueError("Expected distinct sorted columns")
    idx = np.array(list(combinations(range(width),k)),dtype=np.int32).T
    ranks = np.array([[comb(i,r+1) for i in range(p)] for r in range(k)],dtype=np.int32)
    hits = np.zeros(comb(p,k),dtype=np.uint16)
    for row in columns:
        code = sum(ranks[i,row[idx[i]]] for i in range(k))
        hits[code] += 1  # every subset within a single round has a distinct rank
    return np.bincount(hits)


def recount():
    import numpy as np
    from boostpaths.scale_paths.ensemble import prepare
    from research.official233.panel import load

    out = []
    for r in runs():
        task,seed = r["task"],r["seed"]
        (x,_,_,_,tr,_,_),meta = load(task,seed)
        require(meta==r["meta"],"Changed inputs")
        a = np.flatnonzero(prepare(x,96)[2]>1)
        p = len(a)
        require(p==ACTIVE[task]==int((prepare(x[tr],96)[2]>1).sum()),"Changed column count")
        n = r["records"]["pure"]["trace"]["full"]["n"]
        width = min(24,max(min(6,p),int(np.ceil(.85*p))))
        rng = np.random.default_rng(seed+3)
        columns = np.array([np.sort(np.searchsorted(a,rng.permutation(a)[:width])) for _ in range(n)])
        for k in (2,4):
            h = histogram(p,columns,k)
            out.append(dict(task=task,seed=seed,active=p,width=width,rounds=n,k=k,
                            possible=int(h.sum()),never=int(h[0]),once=int(h[1]),maximum=len(h)-1,
                            offers=int(np.arange(len(h))@h)))
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=out[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return stream.getvalue().encode()


def validate():
    require(earlier()==[(4,6,18),(4,12,86)],"232 ranges")
    with FILE.open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows)==12,"Coverage counts")
    for record,pair in zip(runs(),zip(rows[::2],rows[1::2]),strict=True):
        task = record["task"]
        for k,row in zip((2,4),pair,strict=True):
            a = {key:int(v) for key,v in row.items() if key!="task"}
            n = record["records"]["pure"]["rounds"][3]
            p = ACTIVE[task]
            require(row["task"]==task and a["seed"]==record["seed"] and a["rounds"]==n and
                    a["width"]==24 and a["active"]==p and a["k"]==k and
                    a["possible"]==comb(p,k) and a["offers"]==n*comb(24,k),"Coverage design")
            many = a["possible"]-a["never"]-a["once"]
            require(min(a["never"],a["once"],many)>=0 and 1<=a["maximum"]<=n and
                    2*many+a["once"]<=a["offers"]<=a["maximum"]*many+a["once"],"Coverage bounds")
    return rows


if __name__=="__main__":
    if sys.argv[1:] in (["--recount"],["--build"]):
        body = recount()
        if sys.argv[1:]==["--build"]:
            with FILE.open("xb") as f:
                f.write(body)
        require(FILE.read_bytes()==body,"Different offers")
    elif sys.argv[1:]:
        raise SystemExit("Unexpected argument")
    print("233 coverage",len(validate()),"rows. Earlier group and column counts",earlier())
