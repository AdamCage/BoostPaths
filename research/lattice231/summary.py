"""Planned nine-contrast explanation family and descriptive path diagnostics."""
from collections import defaultdict
from csv import DictReader, DictWriter
from io import StringIO
import json
from math import sqrt
from pathlib import Path
from statistics import median, mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import student


OUT = ROOT/"results/231"


def rows(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as stream:
        return list(DictReader(stream))


def csv_bytes(data):
    stream = StringIO()
    writer = DictWriter(stream,fieldnames=data[0].keys(),lineterminator="\n")
    writer.writeheader()
    for r in data:
        writer.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in r.items()})
    return stream.getvalue().encode()


def metrics():
    # The input is the published task table, at the same precision for every method.
    tasks = defaultdict(dict)
    for r in rows("tasks"):
        tasks[r["task"]][r["model"]] = r
    library = ("catboost","lightgbm","xgboost")
    results = {}
    n = len(tasks)
    if n!=108:
        raise ValueError("Wrong task count")
    intervals = []
    for field,direction in (("fraction90",1),("top3",-1),("mask_win",-1)):
        for name in library:
            d = [direction*(float(r["joint"][field])-float(r[name][field])) for r in tasks.values()]
            center = mean(d)
            width = student(n-1,1.-.025/9)*stdev(d)/sqrt(n)
            intervals.append(dict(metric=field,rival=name,n=n,harm=center,low=center-width,
                                  high=center+width,margin=.03,passes=int(center+width<.03)))
    results["explanations"] = intervals
    pairs = []
    for r in rows("effects"):
        if r["panel"]!="all" or r["metric"]!="logloss":
            continue
        name = r["rival"]
        d = {t:float(v["joint"]["logloss"])-float(v[name]["logloss"]) for t,v in tasks.items()}
        best,worst = min(d,key=d.get),max(d,key=d.get)
        pairs.append(dict(rival=name,n=n,median=median(d.values()),best=best,best_delta=d[best],
                          worst=worst,worst_delta=d[worst],
                          without_best=mean(v for k,v in d.items() if k!=best),
                          without_worst=mean(v for k,v in d.items() if k!=worst)))
    results["influence"] = pairs
    groups = defaultdict(list)
    for r in rows("choices"):
        groups[r["model"]].append(r)
    paths = []
    for mode,group in groups.items():
        def total(k):
            return sum(float(r[k]) for r in group)
        ntrees = int(total("n"))
        blocks = sum(int(r["bits"]) for r in group)
        paths.append(dict(model=mode,fits=len(group),trees=ntrees,rounds=ntrees/len(group),
                          weight=total("weight")/len(group),loss=total("path_loss")/len(group),
                          bits=blocks/ntrees,accepted=int(total("proposals")),
                          per_tree=total("proposals")/ntrees,root=total("root")/ntrees,
                          root_pair=total("root_pair")/ntrees,splits=total("splits")/ntrees,
                          pairs=total("pairs")/ntrees,mapped=int(total("mapped"))))
    results["hierarchies"] = paths
    return results


def validate(build=False):
    for name,data in metrics().items():
        dest = OUT/(name+".csv")
        blob = csv_bytes(data)
        if build:
            with dest.open("xb") as stream:
                stream.write(blob)
        if blob!=dest.read_bytes():
            raise ValueError(name)
        if name=="explanations":
            print("231 explanation upper bounds below .03",sum(r["passes"] for r in data),
                  "of 9, maximum",max(r["high"] for r in data))
    records = [json.loads(s)["records"]["joint"]["attribution"]
               for s in (OUT/"runs.jsonl").read_bytes().splitlines()]
    print("Maximum logit reconstruction error",max(r["group_error"] for r in records))
    for k in ("groups","columns"):
        errors = [r["oracle"][k]["error"] for r in records if "error" in r["oracle"][k]]
        print("Exact enumeration",k,len(errors),max(errors))


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--build"]):
        raise SystemExit("Unexpected argument")
    validate(sys.argv[1:]==["--build"])
