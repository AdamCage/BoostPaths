"""Post-plan sensitivity analysis. No test labels, new choices or changes to registered fits."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.capped246 import ledger as l,tables

GEOMETRY = l.OUT/"leverage.json"
COUNTS = l.OUT/"labels.csv"


def fit(t,k,old):
    from research.capped246 import search, data
    from boostpaths.capped_paths import model as z
    from boostpaths.capped_paths.labels import envelope
    x,y = data.part(t,1)
    r,path,_ = search.fit(k,old["params"],data.part(t,0),(x,y))
    search.same(r,old)
    raw = path.decision_function(x)
    design = z.design(raw,path.intercept_,z.basis(path,x))
    geom = envelope(raw,y,design,r["cal"]["relay"]["theta"])
    return dict(key=k,valid=r["digest"],**asdict(geom))


def calculate():
    from research.capped246 import records,search
    search.init()
    search.check()
    book,rows,_,_ = records.verify_lock()
    items = {}
    for t in l.TASKS:
        k = tables.index(t,"relay",book)
        items[t] = fit(t,k,rows[k])
        print(t,k,flush=True)
    return items


def bound(r,k):
    q = k*r["local_norm"]
    global_cost = (k*r["global_norm"])**2/2
    factor = 1-r["local_norm"]*(r["residual"]+q)
    return min(global_cost,q*q/(2*factor)) if factor>0 else global_cost


def counts():
    from math import isfinite
    book,rows,fits,meta = tables.inputs()
    geom = json.loads(GEOMETRY.read_bytes())
    l.require(set(geom)==set(book),"Sensitivity inputs")
    for t in l.TASKS:
        r = geom[t]
        k = tables.index(t,"relay",book)
        l.require(r["key"]==list(k) and rows[k]["digest"]==r["valid"]
                  and all(isfinite(r[v]) for v in ("residual","global_norm","local_norm"))
                  and r["n"]==meta[t]["n"][1] and 0<=r["residual"]<1.e-4
                  and 0<r["local_norm"]<=r["global_norm"]+1.e-10,"Incorrect geometry")
        for regime in ("original","preserve","free"):
            for j,c in enumerate(fits[k]["joint"][regime]):
                lo,hi = -1,r["n"]+1
                while hi>lo+1:
                    n = (lo+hi)//2
                    if bound(r,n)<c["lower"]:
                        lo = n
                    else:
                        hi = n
                yield dict(task=t,query=j+1,regime=regime,certified=lo,
                           bound=bound(r,lo) if lo>=0 else None,threshold=c["lower"],
                           next_bound=bound(r,hi) if hi<=r["n"] else None)


def verify(build=False):
    items = list(counts())
    content = tables.render(items)
    if build:
        l.save(COUNTS,content)
    l.require(COUNTS.read_bytes()==content,"Label budgets")
    return len(items)


if __name__=="__main__":
    l.require(sys.argv[1:] in ([],["--geometry"],["--build"],["--refit"]),"Arguments")
    if sys.argv[1:]==["--geometry"]:
        l.save(GEOMETRY,l.encode(calculate()))
        print("Saved validation geometry")
    else:
        if sys.argv[1:]==["--refit"]:
            l.require(GEOMETRY.read_bytes()==l.encode(calculate()),"Validation geometry")
        print("Verified",verify(sys.argv[1:]==["--build"]),"budgets")
