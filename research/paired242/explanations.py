"""Post hoc stability audit. Native scores stay separate from the common game."""
import csv
from io import StringIO
import json
from itertools import product
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import require, student
from research.paired242.check import MODES, METRICS, PAIRS, RULES

OUT = ROOT/"results/242"


def overlap(a,b,signed=False):
    """Same nonzero ID in either order. Direction is optional."""
    require(len(a)==len(b)==32,"Expected 32 test examples")
    total = 0
    for u,v in zip(a,b,strict=True):
        sides = []
        for triple in (u,v):
            require(len(triple)==3 and all(type(j) is int for j in triple),"Signed top groups")
            valid = [j for j in triple if j!=0]
            require(len({abs(j) for j in valid})==len(valid),"Duplicate field in triple")
            sides.append(set(valid) if signed else set(map(abs,valid)))
        total += len(sides[0]&sides[1])
    return total/96.


def tv(a,b):
    return .5*fsum(abs(x-y) for x,y in zip(a,b,strict=True))


def exact(first,second,method):
    t = first["task"]
    a,b = (r["records"][method]["attribution"] for r in (first,second))
    require(t==second["task"] and a["eligible"] and b["eligible"] and
            a["groups"]==b["groups"] and a["design_hash"]==b["design_hash"],"Different probes")
    common = overlap(a["top"],b["top"])
    native = overlap(a["exact_top"],b["exact_top"])
    base = RULES[method][0]
    matched = "matched" if base=="axis" else "hinge_matched"

    def change(other):
        return mean(tv(r["records"][method]["weights"],r["records"][other]["weights"])
                    for r in (first,second))
    return dict(task=t,model=method,common=common,native=native,
                common_signed=overlap(a["top"],b["top"],True),
                native_signed=overlap(a["exact_top"],b["exact_top"],True),
                native_size=(a["exact_size"]+b["exact_size"])/(64*a["groups"]),
                native_mask=(a["exact_points"]+b["exact_points"])/8192.,
                error=max(a["group_error"],b["group_error"]),
                tv_from_base=change(base),tv_from_matched=change(matched))


def audit():
    sources = json.loads((OUT/"protocol.json").read_bytes())["shift"]
    rows = [r for r in map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines()) if r["task"] not in sources]
    with (OUT/"tasks.csv").open("r",encoding="utf-8",newline="") as stream:
        tab = {(r["task"],r["model"]):r for r in csv.DictReader(stream)}
    data = [exact(a,b,m) for a,b in zip(rows[::2],rows[1::2],strict=True) for m in MODES]
    tasks = sorted({r["task"] for r in data})
    require(len(data)==1512 and len(tasks)==108,"Panel")
    for r in data:
        require(isclose(float(tab[r["task"],r["model"]]["top3"]),r["common"],abs_tol=1.e-12),
                "Common attribution summary changed")
    size = len(PAIRS)*len(METRICS)
    q = student(len(tasks)-1,1.-.025/size)/sqrt(len(tasks))
    out = []
    for metric,(model,other) in product(METRICS,PAIRS):
        d = [float(tab[t,model][metric])-float(tab[t,other][metric]) for t in tasks]
        m,h = mean(d),q*stdev(d)
        out.append(dict(metric=metric,model=model,rival=other,n=len(tasks),tests=size,delta=m,
                        low=m-h,high=m+h,less=sum(x< -1.e-12 for x in d),more=sum(x>1.e-12 for x in d)))
    return {"native":data,"sensitivity":out}


def verify(build=False):
    result = audit()
    for name,rows in result.items():
        f = StringIO()
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k:f"{v:.12g}" if type(v) is float else v for k,v in row.items()})
        path = OUT/(name+".csv")
        blob = f.getvalue().encode()
        if build:
            with path.open("xb") as stream:
                stream.write(blob)
        require(path.read_bytes()==blob,("242 explanation audit",name))
    print("242 native and sensitivity checks:",len(result["native"]),len(result["sensitivity"]))
    if __name__=="__main__":
        for m in MODES:
            subset = [r for r in result["native"] if r["model"]==m]
            print(m,*(f"{key}={mean(r[key] for r in subset):.6f}" for key in
                      ("common","native","native_signed","native_size","native_mask")))


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"]),"Use --build to create the tables")
    verify(bool(sys.argv[1:]))
