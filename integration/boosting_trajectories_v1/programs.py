"""Two frozen stdlib programs, dispatched by EpistemeOS on the same data."""

PRIMARY = r'''
import csv, json, math, pathlib

with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    groups = {}
    for row in csv.DictReader(stream):
        key = (row["world"], int(row["n_train"]), int(row["replicate"]))
        groups.setdefault(key, []).append(row)
ranks, gains = [], []
for key, rows in sorted(groups.items()):
    k = len(rows) // 10
    ids = {}
    for col in ("instability", "full", "combined", "permuted"):
        ordered = sorted(rows, key=lambda x: (-float(x[col]), int(x["row"])))
        ids[col] = [int(x["row"]) for x in ordered[:k]]
    ranks.append(dict(group=key, n=len(rows), ids=ids))
    truth = set(ids["instability"])
    gains.append((len(truth & set(ids["full"])) - len(truth & set(ids["combined"]))) / k)
pathlib.Path("raw.json").write_text(json.dumps(ranks, sort_keys=True), encoding="utf-8")
pathlib.Path("metrics.json").write_text(json.dumps(dict(macro_recall_gain=math.fsum(gains)/len(gains))), encoding="utf-8")
'''.encode()


REANALYSIS = r'''
import json, math, pathlib

data = pathlib.Path("input.dat").read_bytes()
gains = []
for record in json.loads(data):
    top = record["ids"]
    k = record["n"] // 10
    if not all(len(set(selected)) == len(selected) == k for selected in top.values()):
        raise ValueError("invalid top-k selection")
    full, baseline = set(top["full"]), set(top["combined"])
    gains.append(sum((i in full) - (i in baseline) for i in top["instability"]) / k)
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(dict(macro_recall_gain=math.fsum(gains)/len(gains))), encoding="utf-8")
'''.encode()
