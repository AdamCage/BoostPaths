"""Post hoc comparison with the sharp bounds on admissible four-cell grids."""
import argparse
import csv
from io import StringIO
import json
from math import fsum, isclose, log
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.canopy243.envelope import extremal, evaluate, sharp

OUT = ROOT / "results/243"
PATH = OUT / "nodes.csv"
LABELS = OUT / "coverage.csv"
GATES = (12,10,1,2,4,8,6)


def ratios(p, y, rho, mask, task):
    mu,e,best = evaluate(p,y,rho)
    ids = [i for i in range(4) if (mask>>i)&1]
    mass = fsum(p[i] for i in ids)
    g = fsum(p[i]*y[i] for i in ids)
    score = g*g/(mass+rho)+(mu-g)**2/(1.-mass+rho)
    if mask not in GATES[2:] or not isclose(score,best,abs_tol=1.e-9,rel_tol=1.e-9):
        raise ValueError("Selected gate not optimal on its own grid")
    if best<=mu*mu/(1.+rho):
        raise ValueError("No raw improvement")
    z = best-mu*mu/(1.+2.*rho)
    order = sorted(range(4),key=y.__getitem__)
    order_limit,_ = extremal([p[i] for i in order],rho,mu,best)
    bound = sharp(4,min(p),rho)[0]
    if e>order_limit*(1.+1.e-9) or order_limit>z*bound*(1.+1.e-9):
        raise ValueError("Violated compression bound")
    # The split score and toll are in units of the total Hessian (2/rho).
    width = dict(year=90,sgemm=14,cook=9,jannis=54)[task]
    mass = p[0]+p[1]
    g = p[0]*y[0]+p[1]*y[1]
    anchor = g*g/(mass+rho)+(mu-g)**2/(1.-mass+rho)
    test = max(anchor,mu*mu/(1.+rho))+rho*log(5*(width-1))
    if best<test-1.e-9:
        raise ValueError("Selected gate failed penalty")
    limit,_ = extremal([p[i] for i in order],rho,mu,test)
    return dict(observed=e/z,ordered=order_limit/z,unknown=bound,
                tight=e/order_limit,universal=e/(z*bound),
                fixed_pass=int(e>limit+1.e-9),
                mass_pass=int(e>bound*(test-mu*mu/(1.+2.*rho))+1.e-9))


def _tree(x, y, raw, cuts, rules, values, reg, minimum, key):
    import numpy as np
    from scipy.special import expit
    pred = expit(raw)
    gradient = y-pred
    hessian = pred*(1.-pred)
    active = [(0,np.arange(len(y)))]
    rows = []
    skipped = 0
    while active:
        i,ids = active.pop()
        if i>=len(rules) or rules[i,0]<0:
            raw[ids] += values[i]
            continue
        a,u,b,v,mask = map(int,rules[i])
        addr = 2*(x[ids,a]>cuts[a][u])+(x[ids,b]>cuts[b][v])
        flag = ((mask>>addr)&1).astype(bool)
        active.extend([(2*i+2,ids[flag]),(2*i+1,ids[~flag])])
        if mask==12:
            continue
        n = np.bincount(addr,minlength=4)
        g = np.bincount(addr,gradient[ids],minlength=4)
        h = np.bincount(addr,hessian[ids],minlength=4)
        if n.min()<minimum or h.min()<=1.e-10:
            skipped += 1
            continue
        rho = float(reg/h.sum())
        p,means = (h/h.sum()).tolist(),(g/h).tolist()
        rows.append(dict(**key,node=i,mask=mask,rho=rho,
                         **{f"p{j}":v for j,v in enumerate(p)},
                         **{f"y{j}":v for j,v in enumerate(means)},**ratios(p,means,rho,mask,key["task"])))
    return rows,skipped


def collect(records):
    import numpy as np
    from research.canopy243 import run as r
    rows,summary = [],[]
    for item in records:
        if item["model"]!="canopy":
            continue
        t,s,d = item["task"],item["seed"],item["details"]
        x,y,*_ = (r.panel.load(t,s-r.START) if t=="jannis" else r.data.load(t,s))[0]
        params = dict(d["trials"][d["indices"][0]]["params"],n_estimators=min(6,d["rounds"][0]))
        model = r.CanopyBoost(**params).fit(x,y)
        raw = np.full(len(y),model.intercept_)
        start,skipped = len(rows),0
        for j,(rule,value) in enumerate(zip(model.rules_,model.values_,strict=True)):
            found,k = _tree(x,y,raw,model.thresholds_,rule,value,model.l2,model.min_leaf,
                            dict(task=t,seed=s,tree=j))
            rows.extend(found)
            skipped += k
        np.testing.assert_array_equal(raw,model.decision_function(x))
        count = int(model.counts_[:,1:3].sum())
        if len(rows)-start+skipped!=count:
            raise ValueError("Missing gates")
        summary.append(dict(task=t,seed=s,trees=model.n_estimators_,total=count,used=count-skipped,
                            skipped=skipped,hash=r.source.digest(raw)))
    return rows,summary


def encode(rows):
    text = StringIO()
    writer = csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def verify():
    with LABELS.open(encoding="utf-8") as f:
        coverage = list(csv.DictReader(f))
    summary = {(r["task"],r["seed"]):r for r in coverage}
    expected = {(t,s) for t in ("cook","year","sgemm") for s in ("243011","243029")}
    expected.update(("jannis",str(j)) for j in range(239011,239021))
    if (set(summary)!=expected or len(coverage)!=len(expected) or
            any(r["trees"]!="6" or int(r["skipped"])<0 for r in coverage)):
        raise ValueError("Unexpected diagnostic fits or lengths")
    seen = set()
    counts = dict.fromkeys(summary,0)
    with PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = r["task"],r["seed"]
            pair = (*key,r["tree"],r["node"])
            if (pair in seen or key not in summary or int(r["node"]) not in range(255)
                    or int(r["tree"]) not in range(int(summary[key]["trees"]))):
                raise ValueError("Duplicate or unknown node")
            seen.add(pair)
            p,y = ([float(r[f"{col}{i}"]) for i in range(4)] for col in ("p","y"))
            values = ratios(p,y,float(r["rho"]),int(r["mask"]),r["task"])
            if not all(isclose(v,float(r[k]),rel_tol=1.e-10) for k,v in values.items()):
                raise ValueError("Changed diagnostic")
            counts[key] += 1
    if len(summary)!=16 or any(int(r["used"])!=counts[k] or
            int(r["total"])!=int(r["skipped"])+counts[k] for k,r in summary.items()):
        raise ValueError("Invalid coverage")
    return len(seen),sum(int(r["total"]) for r in summary.values())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.build or args.replay:
        rows,covered = collect(map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines()))
        for path,table in ((PATH,rows),(LABELS,covered)):
            if args.build:
                path.write_bytes(encode(table))
            elif path.read_bytes()!=encode(table):
                raise ValueError("Changed "+path.name)
    print("Joint nodes passing support, total",verify())
