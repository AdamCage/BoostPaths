"""Two standalone procedures executed by EpistemeOS using the standard library."""

PRIMARY = r'''
import csv, json, pathlib
from decimal import Decimal, getcontext

getcontext().prec = 800
pairs = {}
chosen = {"raw_0", "platt_50", "platt_300", "offset_50"}
with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        label = f"{row['calibrator']}_{int(row['budget'])}"
        if label not in chosen:
            continue
        d, i = row["dataset"], int(row["replicate"])
        pair = pairs.setdefault((d, i), dict(dataset=d, replicate=i, standard={}, length={}))
        pair[row["method"]][row["mechanism"]+"_"+label] = row["expected"]
ordered = [pairs[d, i] for d in ("linear", "interaction", "credit") for i in range(32)]
metrics = {}
for k in ordered[0]["standard"]:
    differences = [Decimal(r["length"][k])-Decimal(r["standard"][k]) for r in ordered]
    metrics[k] = float(sum(differences) / len(ordered))
pathlib.Path("raw.json").write_text(json.dumps(ordered, sort_keys=True), encoding="utf-8")
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()


REANALYSIS = r'''
import json, pathlib
from fractions import Fraction

data = pathlib.Path("input.dat").read_bytes()
pairs = json.loads(data)
metrics = {}
for name in pairs[0]["standard"]:
    delta = Fraction(0)
    for dataset in ("linear", "interaction", "credit"):
        group = [r for r in pairs if r["dataset"] == dataset]
        if sorted(r["replicate"] for r in group) != list(range(32)):
            raise ValueError("unpaired repetitions")
        length = sum(Fraction(r["length"][name]) for r in group)
        standard = sum(Fraction(r["standard"][name]) for r in group)
        delta += (length - standard) / len(group)
    metrics[name] = float(delta / 3)
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()
