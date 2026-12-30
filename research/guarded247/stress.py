"""Post hoc. Which exchange budgets make any move away from the anchor futile?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247 import ledger as l
from research.guarded247.ledger import require

FILE = l.OUT/"blocking.jsonl"
TOL = 1.e-10


def audit(f,y,k):
    import numpy as np
    from scipy.special import expit
    from boostpaths.guarded_paths.block import block,witness
    from research.guarded247 import data

    r = block(f,y,k)
    p,a,b = witness(f,y,k)
    require(0.<=p<=1.,"Invalid probability")
    slopes = []
    for ids in (a,b):
        require(len(ids)==len(np.unique(ids))<=2*k and int(y[ids].sum())*2==len(ids)
                and np.all((0<=ids)&(ids<len(y))),"Invalid blocking exchange")
        y2 = y.copy()
        y2[ids] = 1-y[ids]
        slopes.append((expit(f[:,0])-y2)@(f[:,1:]-f[:,0:1])/len(y))
    u,v = p*slopes[0]+(1.-p)*slopes[1]
    require(abs(min(u,v)-r.lower)<TOL,"Dual exchange failed")
    # Independent upper bound with a complete sort of both classes.
    dx = (f[:,1]-f[:,0])*r.z+(f[:,2]-f[:,0])*(1.-r.z)
    gain = np.sort(dx[y==1])[::-1][:k]-np.sort(dx[y==0])[:k]
    primal = ((expit(f[:,0])-y)@dx+np.maximum(0.,gain).sum())/len(y)
    require(abs(primal-r.upper)<TOL,"Direction failed")
    return dict(**asdict(r),p=float(p),a=float(u),b=float(v),witness=data.digest(a,b))


def measure(job):
    from boostpaths.guarded_paths.block import threshold
    from research.guarded247 import search,data
    key,grid,info,expected = job
    t,j,_ = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    r,_,_,f = search.fit(key,grid,train,valid)
    search.same(r,expected)
    y = valid[1]
    budget = r["k"]
    limit = min(int(y.sum()),len(y)-int(y.sum()))
    stop = threshold(f,y)
    probe = {0,budget,limit if stop is None else stop}
    if stop:
        probe.add(stop-1)
    return dict(key=list(key),threshold=stop,limit=limit,k=budget,digest=r["digest"],
                probes={str(k):audit(f,y,k) for k in sorted(probe)})


def check(line,r,info):
    h,k,n = line["threshold"],line["k"],line["limit"]
    require(line["key"]==r["key"] and k==r["k"] and r["digest"]==line["digest"]
            and n==min(info["positive"][1],info["n"][1]-info["positive"][1]),"Matching paths")
    require(h is None or l.integer(h,0,n),"Blocking count")
    g = {int(i):p for i,p in line["probes"].items()}
    want = {0,k,n if h is None else h}
    if h:
        want.add(h-1)
    require(sorted(g)==sorted(want),"Missing budgets")
    prev = -float("inf")
    for i in sorted(g):
        p = g[i]
        require(all(l.finite(p[f]) for f in ("lower","upper","left","right","a","b","z","p"))
                and 0<=p["z"]<=1 and 0<=p["p"]<=1 and l.digest(p["witness"])
                and 0<p["rays"] and prev<=p["upper"]+TOL,"Dual record")
        require(abs(min(p["a"],p["b"])-p["lower"])<TOL and
                -1.e-13<=p["upper"]-p["lower"]<=TOL and
                p["upper"]<=min(p["left"],p["right"])+TOL,"Blocking gap")
        require((p["lower"]>=-TOL)==(h is not None and h<=i),"Boundary transition")
        prev = p["lower"]
    require(r["pools"]["guard"]["cost"]>=min(0.,g[k]["lower"])-TOL,"Convex tangent")


def verify():
    doc,rows = l.verify_search()
    results = l.read(FILE)
    require(list(results)==[k for k in rows if k[2]=="flat"],"Flat coverage")
    for key,line in results.items():
        check(line,rows[key],doc["meta"][key[0]][key[1]])
    return results


def rebuild(workers,replay):
    from research.guarded247 import records,search
    doc,rows = records.verify_lock()
    if replay:
        verify()
    elif FILE.exists():
        raise FileExistsError(FILE)
    jobs = [(key,doc["grid"][t][j][m],doc["meta"][t][j],rows[key])
            for key in rows for t,j,m in [key] if m=="flat"]
    with ProcessPoolExecutor(max_workers=workers,initializer=search.init) as pool:
        out = list(pool.map(measure,jobs))
    for job,line in zip(jobs,out,strict=True):
        check(line,job[3],job[2])
    blob = b"".join(l.encode(row) for row in out)
    if not replay:
        l.save(FILE,blob)
    require(FILE.read_bytes()==blob,"Changed blocking measurements")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--replay",action="store_true")
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    if args.replay or args.build:
        rebuild(args.workers,args.replay)
    print("Verified",len(verify()),"post hoc blocking profiles")
