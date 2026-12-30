"""Independent data block. Freeze two external partitions before training."""
from functools import lru_cache
import json

from research.angle245 import branch, data
from research.angle245 import controls as c

REGISTER = c.OUT/"transfer.json"
CURVES = c.OUT/"fresh.jsonl"
CASES = [(t,245011) for t in ("nino","video")]


@lru_cache(maxsize=1)
def inputs(t,s):
    return data.load(t,s)


def signature():
    files = ("research/angle245/data.py","research/angle245/sources.md","research/angle245/fresh.py",
             "results/245/branch.json")
    if REGISTER.exists():
        saved = json.loads(REGISTER.read_bytes())["meta"]
    else:
        saved = [inputs(t,s)[1] for t,s in CASES]
    params = {}
    for (t,s),r in zip(CASES,saved,strict=True):
        if (r["task"],r["seed"],r["source_sha256"])!=(t,s,data.SOURCES[t][1]):
            raise ValueError("Source changed")
        params[t] = {m:[c.old.race.proposal(m,r["n_inner"],s,i) for i in range(5)]
                     for m in c.old.LIBS}
    return dict(branch=c.stamp(branch.REGISTER,branch.signature()),meta=saved,proposals=params,
                files={f:c.source.hash_file(f) for f in files})


def keys():
    return [(t,s,m,slot) for t,s in CASES for m in (*c.LEAF,*c.BRANCH,*c.old.LIBS)
            for slot in ("01234" if m in c.old.LIBS else "E" if m=="residual" else c.SLOTS)]


def registered(t,s):
    pack,meta = inputs(t,s)
    if meta!=json.loads(REGISTER.read_bytes())["meta"][CASES.index((t,s))]:
        raise ValueError("Changed metadata")
    return pack


def validate(k,r):
    t,s,m,slot = k
    if m in c.old.LIBS:
        params = json.loads(REGISTER.read_bytes())["proposals"][t][m][int(slot)]
        base = dict(params=params,curve=r["trial"]["curve"][:384])
        c.search.check(r,k,base)
    else:
        c.validate(k,r)


def job(k):
    t,s,m,slot = k
    pack = registered(t,s)
    if m in c.BRANCH:
        return branch.validate_path(k,pack)
    c.old.warm()
    x,y,_,_,tr,va,_ = pack
    p = (c.old.race.proposal(m,len(tr),s,int(slot)) if m in c.old.LIBS else c.settings(m,slot))
    trial,ns = c.search.validate(m,p,x,y,tr,va)
    return dict(key=list(k),ns=ns,trial=trial)


if __name__=="__main__":
    c.compute(c.arguments(),REGISTER,signature,keys(),CURVES,job,validate)
