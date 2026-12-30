"""Materialize three disjoint-role designs per source. Never save raw rows in Git."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from research.capped246.data import digest,disjoint
from research.gate252 import ledger as l
from research.gate252.ledger import require

BASE = l.CACHE/"arrays"
META = l.CACHE/"meta.json"


def file(t,j,role,var):
    return BASE/f"{t}-{j}-{role}-{var}.npy"


def prepare(t,j,arrays,write=False):
    x,y,a,b,c = arrays
    idx = (a,b,c)
    n,p = x.shape
    require(x.dtype==np.float64 and 4<=p<=256 and np.isfinite(x).all(),"Expected finite features")
    require(y.dtype==np.int64 and y.shape==(n,) and np.isin(y,[0,1]).all(),"Labels")
    require(all(i.dtype==np.int64 and i.ndim==1 and i.size>=100 for i in idx) and
            np.array_equal(np.sort(np.concatenate(idx)),np.arange(n)),"Partition")
    require(disjoint(x,idx),f"Overlap after binary32 conversion in {t} split {j}")
    # Shuffle each outer fold without using its labels.
    token = int.from_bytes(sha256(t.encode()).digest()[:4],"little")
    rng = np.random.default_rng([l.SEED,token,j])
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


def materialize():
    from research.gate252 import arena
    summary = {}
    for t in sorted(arena.TASKS):
        require(t.isalnum(),"Invalid dataset key")
        items = []
        for j in l.REPS:
            *arrays,fields = arena.load(t,j)
            d = prepare(t,j,arrays,True)
            require(len(fields)==d["width"] and len(set(fields))>=4 and
                    set(fields)==set(range(max(fields)+1)),"Field grouping")
            items.append(dict(**d,groups_x=list(map(int,fields))))
        require(all(len({s["groups"][z] for s in items})==3 for z in range(3)),"Repeated role")
        summary[t] = items
        print(t,[i["width"] for i in items],[i["n"] for i in items],flush=True)
    return summary


if __name__=="__main__":
    meta = materialize()
    if l.PLAN.exists():
        require(meta==json.loads(l.PLAN.read_bytes())["meta"],"Changed dataset")
    l.save(META,l.encode(meta))
    print("Verified",len(meta),"sources")
