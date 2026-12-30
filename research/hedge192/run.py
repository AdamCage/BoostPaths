"""192. Choose a six-path rule on historical data before the wide-panel test."""
import json
from pathlib import Path
from statistics import mean

from research.screen191 import run as screen
from boostpaths.route_profiles import estimator, PROFILES
import numpy as np
import pandas as pd

pilot,source = screen.pilot,screen.source
OUT = Path("results/192")
CONTROLS = ("uniform","gaussian","held","swap","reuse",*pilot.lock.LIBS)
MODELS = (*PROFILES,*CONTROLS)
PAIRS = (("balanced","shared"),*((m,c) for m in PROFILES for c in CONTROLS))


def signature():
    cfg = pilot.signature()
    if cfg != json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/hedge192/run.py","research/hedge192/plan.md","src/boostpaths/route_profiles.py",
             "src/boostpaths/route_evidence.py","src/boostpaths/ranked_routes.py","src/boostpaths/bit_screen.py",
             "research/screen191/run.py","results/189/protocol.json","results/189/runs.jsonl")
    return dict(order=cfg["order"],profiles={k:[r._asdict() for r in v] for k,v in PROFILES.items()},
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(*k[:3],m) for k in pilot.jobs() if k[-1]=="held" for m in PROFILES]


def fit(job):
    screen.warm()
    return pilot.measure(job,estimator(job[-1],random_state=job[1]))


def select(df):
    # Penalize deterioration of the shared diagnostics relative to the strongest
    # library on each metric. The external trial uses the original hard gates.
    rows = []
    for panel in ("field","small"):
        frame = df.query("panel==@panel").groupby("model").mean(numeric_only=True)
        other = frame.loc[list(pilot.lock.LIBS)]
        for m in PROFILES:
            x = frame.loc[m]
            gap = x.logloss-other.logloss.min()
            harm = sum(max(0.,z-.01) for z in (other.top3.max()-x.top3,
                       other.mask_win.max()-x.mask_win,x.fraction90-other.fraction90.min()))
            rows.append(dict(panel=panel,model=m,gap=gap,harm=harm,value=gap+.05*harm))
    for m in PROFILES:
        rows.append(dict(panel="mean",model=m,value=mean(r["value"] for r in rows if r["model"]==m)))
    table = pd.DataFrame(rows)
    table["selected"] = False
    table.loc[table[table.panel=="mean"].value.idxmin(),"selected"] = True
    return table


def tables(rows):
    records = screen.prior()
    for key,r in zip(jobs(),rows,strict=True):
        pilot.validate(key,r)
        for i,path in enumerate(r["structure"]["paths"]):
            if not PROFILES[key[-1]][i].second and path["uses_two"]:
                raise ValueError("Invalid transformation count")
        records[key] = r
    tables = pilot.aggregate(records,json.loads((OUT/"protocol.json").read_bytes())["order"],MODELS,PAIRS)
    return dict(**tables,selection=select(tables["tasks"]))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
