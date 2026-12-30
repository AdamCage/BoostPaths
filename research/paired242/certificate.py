"""An upper bound on the continuous entropy optimum from a validation tangent."""
import csv
import json
from io import StringIO
from math import exp, fsum, log, sqrt
from pathlib import Path
from statistics import median
import sys

OUT = Path(__file__).resolve().parents[2]/"results/242"


def support(g, limit):
    """Entropy upper bound when g'w <= limit, by minimizing the tilted dual."""
    low = min(g)
    d = [v-low for v in g]
    a = limit-low
    if a < -2.e-12:
        raise ValueError("Infeasible supporting halfspace")
    if a >= fsum(d)/len(d):
        return log(len(d))
    if a <= 0.:
        return log(d.count(0.))
    def slope(t):
        return fsum((a-v)*exp(-t*v) for v in d)
    left,right = 0.,1.
    while slope(right)<0.:
        right *= 2.
    for _ in range(80):
        m = .5*(left+right)
        if slope(m)<0.:
            left = m
        else:
            right = m
    return min(log(len(d)), log(fsum(exp(-right*v) for v in d))+right*a)


def bound(row, base):
    prefix = "" if base=="axis" else "hinge_"
    z = row["records"][base]
    stats = row["stats"]
    cap = min(z["path_losses"])+z["slack"]
    g = [v/z["n_valid"] for v in row["losses"][base]["gradient"]]
    stack = prefix+"stack"
    a = row["records"][stack]["weights"]
    lim = fsum(x*y for x,y in zip(g,a,strict=True))+cap-stats[stack]["loss"]
    upper = support(g,lim)
    subset = [base,*(prefix+r for r in ("pair","four","tight","matched","stack","uniform"))]
    feasible = [stats[m]["entropy"] for m in subset if stats[m]["loss"]<=cap]
    if not feasible or max(feasible)>upper+2.e-12:
        raise ArithmeticError("Entropy bracketing failed")
    out = dict(task=row["task"],seed=row["seed"],base=base,
               active=int(stats[prefix+"uniform"]["loss"]>cap),
               lower=max(feasible),upper=upper)
    for k,m in zip((1,2,4),subset[:3],strict=True):
        if stats[m]["loss"]>cap+2.e-12:
            raise ArithmeticError("Reference point must be feasible")
        gap = max(0.,upper-stats[m]["entropy"])
        out["gap"+str(k)] = gap
        out["tv"+str(k)] = min(1.,sqrt(.5*gap))
    return out


def render():
    data = [bound(r,b) for r in map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines())
            for b in ("axis","hinge")]
    if len(data)!=466:
        raise ValueError("Unexpected job count")
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=data[0].keys(),lineterminator="\n")
    writer.writeheader()
    for r in data:
        writer.writerow({k:f"{v:.12g}" if type(v) is float else v for k,v in r.items()})
    return stream.getvalue().encode(),data


def report(rows):
    shift = set(json.loads((OUT/"protocol.json").read_bytes())["shift"])
    for other in (False,True):
        for base in ("axis","hinge"):
            for active in (False,True):
                part = [r for r in rows if (r["task"] in shift)==other and r["base"]==base
                        and (not active or r["active"])]
                med = [median(r[f"tv{k}"] for r in part) for k in (1,2,4)] if part else []
                print("shift" if other else "main",base,"active" if active else "all",
                      len(part),*(f"{v:.6f}" for v in med))


def verify(build=False):
    data,rows = render()
    path = OUT/"bounds.csv"
    if build:
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError("Changed tangent certificates")
    report(rows)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--build"]):
        raise SystemExit("Use --build to create the table or no flag to verify")
    verify(bool(sys.argv[1:]))
