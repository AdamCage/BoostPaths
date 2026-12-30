"""191. Transfer signed interaction screening to real tasks."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from research.transfer189 import run as pilot
from boostpaths.route_evidence import RouteEvidenceBoost, RouteRule

source = pilot.source
OUT = Path("results/191")
ARMS = {"scan":"held","scan_gaussian":"gaussian"}
MODELS = (*ARMS,"gaussian","held","uniform",*pilot.lock.LIBS)
PAIRS = (("scan","held"),("scan_gaussian","gaussian"),("scan","scan_gaussian"),
         ("scan","uniform"),("scan_gaussian","uniform"))


def signature():
    cfg = pilot.signature()
    if cfg!=json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/screen191/run.py","research/screen191/plan.md","src/boostpaths/route_evidence.py",
             "src/boostpaths/bit_screen.py","src/boostpaths/ranked_routes.py","results/189/protocol.json",
             "results/189/runs.jsonl","results/190/protocol.json","results/190/means.csv")
    return dict(order=cfg["order"],rules={m:RouteRule(v)._asdict() for m,v in ARMS.items()},
                files={f:source.hash_file(f) for f in files})


def jobs():
    return [(*k[:3],m) for k in pilot.jobs() if k[-1]=="held" for m in ARMS]


@lru_cache(maxsize=1)
def warm():
    x = np.random.default_rng(191).normal(size=(250,7))
    RouteEvidenceBoost(n_estimators=2).fit(x,np.arange(len(x))%2)


def fit(job):
    t,s,o,m = job
    warm()
    rules = (RouteRule(ARMS[m]),)*6
    return pilot.measure(job,RouteEvidenceBoost(random_state=s,rules=rules))


def prior():
    data = pilot.original()
    for r in map(json.loads,(pilot.OUT/"runs.jsonl").read_bytes().splitlines()):
        data[r["task"],r["seed"],r.get("outer",0),r["model"]] = r
    return data


def tables(rows):
    records = prior()
    for key,r in zip(jobs(),rows,strict=True):
        pilot.validate(key,r)
        ref = records[*key[:3],ARMS[key[-1]]]
        if any(ref[k][i]!=r[k][i] for k in ("path_losses","evaluated","rounds","gates") for i in (0,2,4)):
            raise ValueError("Non-interaction paths changed")
        records[key] = r
    return pilot.aggregate(records,json.loads((OUT/"protocol.json").read_bytes())["order"],MODELS,PAIRS)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
