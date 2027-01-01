"""Construction of a public, immutable comparison manifest."""
import json
import math
from .adapters import BASIC, EARLY, GRID, MIXES, RIVALS, SINGLE, TABLE
from .inventory import BASE,HERE,OUT
from .registry import read_csv

MAIN=("symmetric060","maxbias061","compact090","adaptive131","aligned198","pure231",
      "axis237","flat245","shared249","axis252","cycle252","local-4","strand261","weave262","bare262")
CHECK=("axis131","off198","refit238","common252","clip252","tree261")
PROFILES=MAIN+CHECK+RIVALS+BASIC
NUMERIC=("adaptive131","axis252","common252","cycle252","local-4","weave262","bare262")+RIVALS
EQUAL=tuple(m for m in PROFILES if m in SINGLE+RIVALS and m!="local-4")
ADDITIONAL=("pursuit070","off070")
PILOT_ONLY=("geometry110","paired118","fork165","scale212","main230","axis-local","local-2","shared-pool")


def budget(n,p):
    return math.ceil(12+.0015*n+.000115*n*p+.07*p)


def source(method):
    if method in MIXES:
        return ".".join(MIXES[method][:2])
    return dict(symmetric060="symmetric.SymmetricBoost",maxbias061="maxbias.MaxBiasBoost",
        pursuit070="pursuitpair.PursuitPairBoost",off070="pursuitpair.PursuitPairBoost",
        flat245="angle_paths.model.AnglePath",shared249="shared_paths.SharedBoost",
        axis252="cycle_paths.CycleBoost",common252="cycle_paths.CycleBoost",
        cycle252="cycle_paths.CycleBoost",clip252="cycle_paths.CycleBoost",
        strand261="strand_paths.StrandBoost",tree261="strand_paths.StrandBoost",
        weave262="weave_paths.WeaveBoost",bare262="weave_paths.WeaveBoost",
        catboost="catboost.CatBoostClassifier",lightgbm="lightgbm.LGBMClassifier",
        xgboost="xgboost.XGBClassifier",constant="Jeffreys",logistic="sklearn.linear_model.LogisticRegression"
        ).get(method,"expression_paths.ExpressionBoost")


def profiles(m):
    if m in BASIC:
        return [(1,1,0)]
    if m in ("symmetric060","pursuit070","off070"):
        return [(512,50,0)]
    if m=="maxbias061":
        return [(256,50,0),(512,50,0)]
    if m in TABLE:
        return [(256,50,0),(768,50,0)]
    if m in MIXES:
        return [(192,50,0),(768,50,0)]
    if m.startswith(("local-","axis-local","shared-pool")):
        return [(96,24,0),(96,24,1)]
    return [(512,50,j) for j in range(6)]


def define():
    pilot={r["method"]:r for r in read_csv(OUT/"pilot.csv") if r["task"]=="fixture"}
    names=PROFILES+ADDITIONAL+PILOT_ONLY
    if set(names)!=set(pilot) or not all(r["status"]=="ok" for r in pilot.values()):
        raise RuntimeError("Missing pilot")
    entries=[]
    for m in names:
        count=6 if m in TABLE or m in MIXES and m!="geometry110" else 3 if m in EARLY else 1
        if m in ADDITIONAL:
            count="7 paths + optional projection"
        entries.append(dict(id=m,source=source(m),revision=BASE,procedure="protocol adaptation",
                            profiles=profiles(m),models=count,native=m in RIVALS,
                            group="principal" if m in MAIN else "control" if m in CHECK else
                            "reference" if m in BASIC+RIVALS else "non-temporal" if m in ADDITIONAL else "pilot",
                            eligible=m in MAIN+CHECK,parity=float(pilot[m]["gap"]),
                            common=m in NUMERIC,six=m in EQUAL))
    data=dict(candidates=entries,grid=GRID,grid_fields=["depth","rate","l2","bins","minimum","fraction"],
              validation="adapters.py",seed=266011,rule="decision_rule.yaml",panel="panels.json",
              version=1,python="3.13.1",environment="env/regularization/uv.lock",max_threads=1)
    p=HERE/"candidates.json"
    b=(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Existing plan differs")
    if not p.exists():
        p.write_bytes(b)


if __name__=="__main__":
    define()
