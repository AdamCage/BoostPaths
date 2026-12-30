"""186. Cross conditional ridge with the strength of the gain contribution to evidence."""
import json
from pathlib import Path
from unittest.mock import patch

from boostpaths import subtree
from boostpaths.subtree_kernel import integrate
from research.subtree177 import repair
import pandas as pd

p = repair.p
source = p.source
OUT = Path("results/186")
# effective ridge multiplier, gain coefficient
ARMS = {"ridge": (2.,1.), "gain": (1.,.5)}
MODELS = ("nested","gain","ridge","half")
PAIRS = (("gain","nested"),("half","ridge"),("ridge","nested"),("half","gain"))


def signature():
    cfg = repair.verified()
    files = ("research/power186/run.py", "research/power186/plan.md",
             "results/177/validation.json","results/177/runs.jsonl")
    return dict(order=cfg["order"], seeds=cfg["seeds"], methods={k:list(v) for k,v in ARMS.items()},
                files={f:source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t,s,m) for t in panel["order"] for s in p.SEEDS for m in ARMS]


def fit(job):
    t,s,m = job
    data, meta = p.inputs(t,s)
    p.warm()
    multiple, coefficient = ARMS[m]

    def crossed(ids, fanout, g, h, ridge, power, prior, nested):
        if coefficient != power or not nested:
            raise ValueError("Unexpected configuration")
        return integrate(ids, fanout, g, h, ridge*multiple*coefficient, power, prior, nested)

    with patch.object(subtree, "integrate", crossed):
        return p.measure(job, data, meta, p.SEEDS, subtree.SubtreeBoost(random_state=s, power=coefficient))


def tables(rows):
    records = {(r["task"],r["seed"],r["model"]):r
               for r in map(json.loads,(p.OUT/"runs.jsonl").read_bytes().splitlines()) if r["model"] in MODELS}
    for key,r in zip(jobs(),rows,strict=True):
        t,s,m = key
        old = records[t,s,"nested"]
        meta = {k:old[k] for k in (*p.exp.SHARED,"n_valid","n_inner","split_hash")}
        p.check(key,r,meta)
        records[key] = r
    order = json.loads((OUT/"protocol.json").read_bytes())["order"]
    df = pd.DataFrame([p.score([records[t,s,m] for s in p.SEEDS]) for t in order for m in MODELS])
    df["rank"] = df.groupby("task").logloss.rank()
    return dict(tasks=df, means=df.groupby("model",as_index=False).mean(numeric_only=True),
                effects=pd.DataFrame(p.base.effects(df,"small",PAIRS)))


if __name__ == "__main__":
    source.run(OUT,signature,jobs,fit,tables)
