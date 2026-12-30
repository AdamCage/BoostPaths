"""Descriptive robustness checks, from task summaries with twelve significant digits."""
from csv import DictReader, DictWriter
from io import StringIO
from itertools import combinations
from math import comb, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import student


def inspect(panel, model, rival, tasks):
    d = {t: v[model]-v[rival] for t,v in tasks.items()}
    w = sum(v < -1e-10 for v in d.values())
    l = sum(v > 1e-10 for v in d.values())
    p = min(1.,2.*sum(comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    n = len(d)
    m = mean(d.values())
    radius = student(n-1,1-.025/4)*stdev(d.values())/sqrt(n)
    loo = {t:(sum(d.values())-v)/(n-1) for t,v in d.items()}
    two = [(sum(d.values())-a-b)/(n-2) for a,b in combinations(d.values(),2)]
    cut = n//10
    return dict(panel=panel,model=model,rival=rival,n=n,delta=m,median=median(d.values()),
                trimmed=mean(sorted(d.values())[cut:n-cut]),wins=w,losses=l,sign_p=p,
                lower4=m-radius,upper4=m+radius,min_loo=min(loo.values()),max_loo=max(loo.values()),
                omit_for_min=min(loo,key=loo.get),omit_for_max=max(loo,key=loo.get),
                min_drop2=min(two),max_drop2=max(two))


def report(tag):
    root = ROOT/f"results/{tag}"
    data = {}
    with (root/"tasks.csv").open(encoding="utf-8") as file:
        for row in DictReader(file):
            for panel in (("all",row["panel"]) if "panel" in row else ("small",)):
                data.setdefault(panel,{}).setdefault(row["task"],{})[row["model"]] = float(row["logloss"])
    pairs = {185:[("uniform",k) for k in ("adaptive","plain","catboost","lightgbm","xgboost")],
             186:[("gain","nested"),("half","ridge"),("ridge","nested"),("half","gain")],
             187:[("uniform","axis"),("uniform","shared"),("shared","axis")]}[tag]
    rows = [inspect(panel,a,b,d) for panel,d in sorted(data.items()) for a,b in pairs]
    out = StringIO()
    writer = DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in r.items()})
    return root/"robustness.csv",out.getvalue().encode()


def verify(build=False):
    for tag in (185,186,187):
        f,raw = report(tag)
        if build:
            f.write_bytes(raw)
        if raw != f.read_bytes().replace(b"\r\n",b"\n"):
            raise ValueError(f)


if __name__ == "__main__":
    verify(sys.argv[1:] == ["--build"])
