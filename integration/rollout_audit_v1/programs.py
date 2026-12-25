"""Standalone calculations over the recorded top-40 intersections."""

PRIMARY = r'''
import csv, json, pathlib
from fractions import Fraction

methods = ("model", "raw", "scaled", "context", "leaves", "bag", "ordered", "permuted",
           "naive", "ratio", "score", "step", "amount")
pairs = {}
with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["n_high"] != "9":
            continue
        i = int(row["replicate"])
        hits = pairs.setdefault(i, dict(replicate=i, hits={}))["hits"]
        group = hits.setdefault(row["world"], {})
        group[row["algorithm"]] = {m: int(row[m]) for m in methods}
ordered = [pairs[i] for i in range(48)]
metrics = {}
for world in ("null", "repeat", "fade", "new"):
    for left, right in (("ordered", "context"), ("ordered", "permuted"), ("scaled", "raw"), ("ordered", "scaled")):
        differences = []
        for pair in ordered:
            counts = pair["hits"][world].values()
            differences.append(sum(Fraction(h[left]-h[right], 40) for h in counts) / 3)
        metrics[f"{world}_{left}_{right}"] = float(sum(differences) / len(ordered))
pathlib.Path("raw.json").write_text(json.dumps(ordered, sort_keys=True), encoding="utf-8")
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()


REANALYSIS = r'''
import json, pathlib
from decimal import Decimal, getcontext

getcontext().prec = 80
data = pathlib.Path("input.dat").read_bytes()
pairs = json.loads(data)
metrics = {}
for world in ("repeat", "fade", "null", "new"):
    totals = {}
    for method in ("scaled", "raw", "ordered", "permuted", "context"):
        totals[method] = sum(pair["hits"][world][alg][method]
                             for alg in ("catboost", "lightgbm", "xgboost") for pair in pairs)
    for name in ("ordered_context", "ordered_permuted", "scaled_raw", "ordered_scaled"):
        left, right = name.split("_")
        metrics[world+"_"+name] = float(Decimal(totals[left]-totals[right]) / (40*3*48))
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()
