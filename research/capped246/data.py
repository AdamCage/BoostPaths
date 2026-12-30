"""Materialize disjoint train/validation/test arrays with an independently checked row digest."""
from functools import lru_cache
import json
from hashlib import sha256
import numpy as np

from research.capped246 import ledger as l
from research.capped246 import mot, uci, extra

FILES = (mot,uci,extra)
BASE = l.CACHE/"panels"


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape,a.dtype.str)).encode("ascii"))
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def disjoint(x,parts):
    """Match complete profiles, even after converting the inputs to binary32."""
    z = np.ascontiguousarray(x,dtype=np.float32)
    l.require(np.isfinite(z).all(),"Nonfinite input after casting")
    z[z==0.] = 0.
    key = z.view(f"V{z.strides[0]}").ravel()
    phase = np.empty(len(x),dtype=np.int8)
    for i,ids in enumerate(parts):
        phase[ids] = i
    order = np.argsort(key,kind="stable")
    return not np.any((key[order[:-1]]==key[order[1:]])&(np.diff(phase[order])!=0))


def prepare(t,arrays,write=False):
    x,y,*idx = arrays
    n,p = x.shape
    l.require(x.dtype==np.float64 and p>=4 and np.isfinite(x).all(),"Unexpected design")
    l.require(y.dtype==np.int64 and y.shape==(n,) and np.isin(y,[0,1]).all(),"Response")
    l.require(len(idx)==3 and all(i.dtype==np.int64 and i.ndim==1 and len(i)>=32 for i in idx)
              and np.array_equal(np.sort(np.concatenate(idx)),np.arange(n)),"Partition")
    l.require(disjoint(x,idx),f"Overlap between {t} parts")
    rng = np.random.default_rng([l.SEED,l.TASKS.index(t)])
    groups = []
    for j,i in enumerate(idx):
        # Sort the training and validation rows for agreement with the public API.
        perm = np.sort(i) if j!=2 else rng.permutation(i)
        a,b = np.ascontiguousarray(x[perm]),np.ascontiguousarray(y[perm])
        l.require(b.min()==0 and b.max()==1,"Single-class subset")
        groups.append(digest(a,b))
        if write:
            BASE.mkdir(exist_ok=True,parents=True)
            for letter,z in (("x",a),("y",b)):
                np.save(BASE/f"{t}-{j}-{letter}.npy",z,allow_pickle=False)
    return dict(width=p,n=[len(i) for i in idx],positive=[int(y[i].sum()) for i in idx],
                source=digest(*arrays),groups=groups)


def materialize():
    l.require(tuple(t for module in FILES for t in module.TASKS)==l.TASKS,"Source list changed")
    result = {}
    for module in FILES:
        for t in module.TASKS:
            result[t] = prepare(t,module.load(t),True)
            print(t,result[t]["n"],result[t]["positive"],flush=True)
    return result


@lru_cache(maxsize=3)
def part(t,j):
    meta = json.loads(l.PLAN.read_bytes())["meta"][t]
    pair = tuple(np.load(BASE/f"{t}-{j}-{s}.npy",allow_pickle=False) for s in ("x","y"))
    l.require(digest(*pair)==meta["groups"][j],"Corrupt input cache")
    return pair


if __name__=="__main__":
    meta = materialize()
    if l.PLAN.exists():
        l.require(meta==json.loads(l.PLAN.read_bytes())["meta"],"Changed data")
    print("verified",len(meta))
