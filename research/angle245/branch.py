"""Frozen contrast searches on exactly the 16 earlier partitions."""
from functools import lru_cache
from time import process_time_ns
import numpy as np

from research.angle245 import controls as c
from boostpaths.angle_paths import AnglePath
from boostpaths.angle_paths.model import SETTINGS

REGISTER = c.OUT/"branch.json"
CURVES = c.OUT/"branches.jsonl"


def signature():
    files = ("research/angle245/branch.py","results/245/protocol.json",
             *(f"src/boostpaths/angle_paths/{s}.py" for s in ("model","kernel","__init__")),
             *(f"src/boostpaths/horizon_paths/{s}.py" for s in ("model","radius","__init__","dual")))
    if tuple(c.GRID[s] for s in c.SLOTS)!=SETTINGS:
        raise ValueError("Inconsistent choices")
    return dict(control=c.stamp(c.REGISTER,c.signature()),files={f:c.source.hash_file(f) for f in files})


def keys():
    return [(t,s,m,slot) for t,s in c.old.CASES for m in c.BRANCH
            for slot in ("E" if m=="residual" else c.SLOTS)]


@lru_cache(maxsize=1)
def warm():
    c.old.warm()
    x = np.arange(600,dtype=float).reshape((200,3))%13.
    y = (x[:,2]>6).astype(int)
    AnglePath(n_estimators=2).fit(x[:160],y[:160],eval_set=(x[160:],y[160:]))


def validate_path(k,pack):
    warm()
    x,y,_,_,tr,va,_ = pack
    p = c.settings(*k[2:])
    start = process_time_ns()
    model = AnglePath(**p).fit(x[tr],y[tr],eval_set=(x[va],y[va]))
    ns = process_time_ns()-start
    trial = c.old.race._trial(p,model.validation_curve_,c.CAP)
    if trial["rounds"]!=model.n_estimators_:
        raise ValueError("Wrong validation minimum")
    return dict(key=list(k),ns=ns,trial=trial)


def job(k):
    t,s,_,_ = k
    pack,meta = c.search.inputs(t,s)
    if meta!=c.search.load_rows(c.search.JOURNAL)[t,s,"canopy"]["meta"]:
        raise ValueError("Changed inputs")
    return validate_path(k,pack)


if __name__=="__main__":
    c.compute(c.arguments(),REGISTER,signature,keys(),CURVES,job,c.validate)
