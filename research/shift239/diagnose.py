"""Descriptive sensitivity checks added after opening the scores, without new fits."""
import csv
import json
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[2]/"results"


def runs(n):
    return list(map(json.loads, (RESULTS/str(n)/"runs.jsonl").read_bytes().splitlines()))


def paths():
    cfg = json.loads((RESULTS/"238/protocol.json").read_bytes())
    old, fresh = runs(238), runs(239)
    groups = {k:[r for r in old if r["task"] in cfg["cohorts"][k]] for k in ("cap","large")}
    groups["small"] = [r for r in old if r["task"] not in cfg["cohorts"]["large"]]
    groups.update({t:[r for r in fresh if r["task"]==t] for t in ("jannis","fires","trees")})
    for key, subset in groups.items():
        for i in (1,3):
            records = [r["records"] for r in subset]
            ds = [r["shrink"]["path_losses"][i]-r["axis"]["path_losses"][i] for r in records]
            yield (key, i+1, len(ds), sum(d<0 for d in ds), mean(ds),
                   *(mean(r[m][x][i] for r in records)
                     for x in ("weights","rounds") for m in ("axis","shrink")))


def sensitivity():
    with (RESULTS/"239/folds.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"]=="tuned"]
    for m in sorted(set(r["model"] for r in rows)):
        part = [r for r in rows if r["model"]==m]
        tasks = {t:mean(float(r["logloss"]) for r in part if r["task"]==t)
                 for t in ("jannis","fires","trees")}
        n = sum(int(r["n_test"]) for r in part)
        pooled = sum(float(r["logloss"])*int(r["n_test"]) for r in part)/n
        yield m, mean(tasks.values()), mean([tasks["jannis"],tasks["trees"]]), pooled


if __name__=="__main__":
    print("Group / path (one-based) / jobs / validation wins / loss difference / "
          "weight before, after / rounds before, after")
    for group, i, n, wins, *values in paths():
        print(group, i, n, wins, *(f"{v:.7f}" for v in values))
    print("Primary, without fires, weighted by row")
    for name, *values in sensitivity():
        print(name, *(f"{v:.6f}" for v in values))
