"""202. Paired smoke run on four known sources before 203."""
from pathlib import Path
import json

from research.wide194 import run as historical
from research.cpu202 import bench

source,seal = bench.source,bench.seal
OUT = Path("results/202")
TASKS = ("entries","suitepower","soilrise","farmmarket")
CAP = 64


def signature():
    bench.locked.verify()
    data,train = {},{}
    for t in TASKS:
        d,data[t] = historical.load(t)
        train[t] = {str(s):bench.design(d,t,s)[1] for s in seal.SEEDS}
    files = (*bench.FILES,"research/cpu202/run.py","results/194/protocol.json")
    return dict(order=list(TASKS),panels=dict(all=list(TASKS)),cap=CAP,data=data,train=train,
                seeds=list(seal.SEEDS),files={p:source.hash_file(p) for p in files})


def jobs():
    return bench.jobs(OUT)


def fit(job):
    return bench.fit(job,*historical.load(job[0]),CAP,check_prefix=True)


def tables(rows):
    return bench.tables(rows,OUT,check_prefix=True)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
