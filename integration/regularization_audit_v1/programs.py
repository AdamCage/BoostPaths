"""Two standalone programs for the primary and secondary EpistemeOS processes."""

PRIMARY = r'''
import csv, json, pathlib
from decimal import Decimal, getcontext

getcontext().prec = 800
names = ("log_loss", "expected_loss", "ece", "instability", "response_mae")
pairs = {}
with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        if int(row["n_high"]) == 9 and row["method"] in {"adaptive", "standard"}:
            i = int(row["replicate"])
            pairs.setdefault(i, {"replicate": i})[row["method"]] = {k: row[k] for k in names}
ordered = [pairs[i] for i in range(16)]
metrics = {}
for k in names:
    differences = [Decimal(r["adaptive"][k]) - Decimal(r["standard"][k]) for r in ordered]
    metrics[k] = float(sum(differences) / len(ordered))
pathlib.Path("raw.json").write_text(json.dumps(ordered, sort_keys=True), encoding="utf-8")
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()


REANALYSIS = r'''
import json, pathlib
from fractions import Fraction

data = pathlib.Path("input.dat").read_bytes()
pairs = json.loads(data)
if [r["replicate"] for r in pairs] != list(range(16)):
    raise ValueError("unpaired repetitions")
metrics = {}
for name in pairs[0]["standard"]:
    def mean(method):
        return sum(Fraction(row[method][name]) for row in pairs) / 16
    metrics[name] = float(mean("adaptive") - mean("standard"))
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()
