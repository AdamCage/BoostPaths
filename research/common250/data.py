"""Materialize three disjoint-role designs per source. Never save raw rows in Git."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from research.capped246.data import digest,disjoint
from research.common250 import ledger as l
from research.common250.ledger import require

BASE = l.CACHE/"arrays"
META = l.CACHE/"meta.json"


def modules():
    from research.common250 import uci,bench,extra
    return (uci,bench,extra)


def file(t,j,role,var):
    return BASE/f"{t}-{j}-{role}-{var}.npy"


def prepare(t,j,arrays,write=False):
    x,y,a,b,c = arrays
    idx = (a,b,c)
    n,p = x.shape
    require(x.dtype==np.float64 and 4<=p<=64 and np.isfinite(x).all(),"Expected finite features")
    require(y.dtype==np.int64 and y.shape==(n,) and np.isin(y,[0,1]).all(),"Labels")
    require(all(i.dtype==np.int64 and i.ndim==1 and i.size>=100 for i in idx) and
            np.array_equal(np.sort(np.concatenate(idx)),np.arange(n)),"Partition")
    require(disjoint(x,idx),f"Overlap after binary32 conversion in {t} split {j}")
    # Identical external data must get the same test queries across internal splits.
    token = int.from_bytes(sha256(t.encode()).digest()[:4],"little")
    rng = np.random.default_rng([l.SEED,token])
    groups = []
    for z,i in enumerate(idx):
        perm = np.sort(i) if z<2 else rng.permutation(i)
        u,v = np.ascontiguousarray(x[perm]),np.ascontiguousarray(y[perm])
        require(v.min()==0 and v.max()==1,"Single-class subset")
        groups.append(digest(u,v))
        if write:
            BASE.mkdir(exist_ok=True,parents=True)
            for letter,matrix in (("x",u),("y",v)):
                np.save(file(t,j,z,letter),matrix,allow_pickle=False)
    return dict(width=p,n=[len(i) for i in idx],positive=[int(y[i].sum()) for i in idx],
                source=digest(*arrays),groups=groups)


def part(t,j,z,info):
    xy = tuple(np.load(file(t,j,z,s),allow_pickle=False) for s in ("x","y"))
    require(digest(*xy)==info["groups"][z],"Changed input cache")
    return xy


def fieldmap(t,p):
    mod, = (m for m in modules() if t in m.TASKS)
    labels = list(getattr(mod,"FIELD_GROUPS",{}).get(t,range(p)))
    require(len(labels)==p and len(set(labels))>=4 and
            set(labels)==set(range(max(labels)+1)),"Field grouping")
    return labels


def materialize():
    summary = {}
    for module in modules():
        for t in module.TASKS:
            require(t not in summary and t.isalnum(),"Duplicate or invalid task name")
            groups = [prepare(t,j,module.load(t,j),True) for j in l.REPS]
            require(len({(g["groups"][0],g["groups"][1]) for g in groups})==3,"Repeated split")
            require(len({g["width"] for g in groups})==len({g["groups"][2] for g in groups})==1,
                    "Changed width or external rows")
            for info in groups:
                info["groups_x"] = fieldmap(t,info["width"])
            summary[t] = groups
            print(t,groups[0]["width"],[g["n"] for g in groups],flush=True)
    return summary


if __name__=="__main__":
    meta = materialize()
    if l.PLAN.exists():
        require(meta==json.loads(l.PLAN.read_bytes())["meta"],"Changed dataset")
    l.save(META,l.encode(meta))
    print("Verified",len(meta),"sources")
