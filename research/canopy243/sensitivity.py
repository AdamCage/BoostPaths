"""Descriptive diagnostics from existing logs. No new fits or tuning."""
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys


OUT = Path(__file__).resolve().parents[2]/"results/243"
TASKS = ("year","sgemm","cook")
LIBS = ("catboost","lightgbm","xgboost")
MODELS = ("canopy","axis","corner","free",*LIBS)


def dump(rows):
    f = StringIO()
    w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k:f"{v:.12g}" if type(v) is float else v for k,v in r.items()})
    return f.getvalue().encode()


def tables():
    rows = list(map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines()))
    trials,identical,leave = [],[],[]
    losses = {}
    for task in TASKS:
        for m in MODELS:
            pair = [r for r in rows if r["task"]==task and r["model"]==m]
            a,b = pair
            losses[task,m] = mean(r["logloss"] for r in pair)
            identical.append(dict(task=task,model=m,predictions=a["pred_hash"]==b["pred_hash"],
                                  attributions=a["attribution"]["hash"]==b["attribution"]["hash"]))
            if task=="cook":
                continue
            for r in pair:
                d = r["details"]
                t = d["trials"][d["indices"][0]]
                z = t["curve"]
                if len(z)!=384:
                    raise ValueError("Unexpected validation length")
                trials.append(dict(task=task,seed=r["seed"],model=m,index=d["indices"][0],
                                   rounds=t["rounds"],evaluated=len(z),
                                   valid320=z[319],valid352=z[351],valid384=z[383],
                                   drop64=z[319]-z[383],drop32=z[351]-z[383]))
    for omitted in ("none",*TASKS):
        for m in MODELS:
            v = mean(losses[t,m] for t in TASKS if t!=omitted)
            leave.append(dict(omitted=omitted,model=m,logloss=v,
                              delta=mean(losses[t,"canopy"] for t in TASKS if t!=omitted)-v))
    return dict(boundary=dump(trials),identical=dump(identical),omission=dump(leave))


def verify(build=False):
    for name,expected in tables().items():
        p = OUT/(name+".csv")
        if build:
            p.write_bytes(expected)
        if p.read_bytes()!=expected:
            raise ValueError("Changed "+name)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--build"]):
        raise SystemExit("Use --build to regenerate, or no flag to check")
    verify(sys.argv[1:]==["--build"])
    print("Validated schedule boundaries, identities and leave-one-task-out scores.")
