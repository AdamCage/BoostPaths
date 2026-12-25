"""Standalone calculations over the recorded top-40 intersections."""

PRIMARY = r'''
import csv, json, pathlib
from fractions import Fraction

methods = ("model", "amount", "history", "leaves", "bag", "ordered", "permuted", "raw_amount", "rarity")
pairs = {}
with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["n_high"] != "9" or row["target"] != "error":
            continue
        i = int(row["replicate"])
        hits = pairs.setdefault(i, dict(replicate=i, hits={}))["hits"]
        group = hits.setdefault(row["world"], {})
        group[row["algorithm"]] = {m: int(row[m]) for m in methods}
ordered = [pairs[i] for i in range(24)]
metrics = {}
for world in ("null", "up", "down"):
    for left, right in (("history", "model"), ("history", "amount"), ("ordered", "permuted")):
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
for world in ("up", "down", "null"):
    totals = {}
    for method in ("history", "model", "amount", "ordered", "permuted"):
        totals[method] = sum(pair["hits"][world][alg][method]
                             for alg in ("catboost", "lightgbm", "xgboost") for pair in pairs)
    for name in ("history_model", "history_amount", "ordered_permuted"):
        left, right = name.split("_")
        metrics[world+"_"+name] = float(Decimal(totals[left]-totals[right]) / (40*3*24))
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()
