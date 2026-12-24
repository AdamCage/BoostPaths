"""Separate EpistemeOS runner programs for scoring and recounting selections."""

PRIMARY = r'''
import csv, json, pathlib

groups = {}
with pathlib.Path("input.dat").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        group = row["dataset"], row["algorithm"], int(row["n_train"]), int(row["replicate"])
        groups.setdefault(group, []).append(row)
ranks = []
deltas = {"support_minus_base": 0, "full_minus_support": 0, "full_minus_permuted": 0}
for key, rows in sorted(groups.items()):
    top = {}
    for col in ("instability", "base", "support", "full", "permuted"):
        ordered = sorted(rows, key=lambda row: (-float(row[col]), int(row["row"])))
        top[col] = [int(x["row"]) for x in ordered[:25]]
    ranks.append(dict(group=key, top=top))
    hits = {m: len(set(top["instability"]) & set(ids)) for m, ids in top.items()}
    for name in deltas:
        a, b = name.split("_minus_")
        deltas[name] += hits[a] - hits[b]
metrics = {name: delta/(25*len(groups)) for name, delta in deltas.items()}
pathlib.Path("raw.json").write_text(json.dumps(ranks, sort_keys=True), encoding="utf-8")
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()


REANALYSIS = r'''
import json, pathlib

data = pathlib.Path("input.dat").read_bytes()
rows = json.loads(data)
if len(rows) != 96:
    raise ValueError("missing cohorts")
metrics = {}
for a, b in (("support", "base"), ("full", "support"), ("full", "permuted")):
    gain = 0
    for record in rows:
        top = record["top"]
        if any(len(set(ids)) != 25 or len(ids) != 25 for ids in top.values()):
            raise ValueError("malformed ranking")
        pos = set(top[a]) - set(top[b])
        neg = set(top[b]) - set(top[a])
        gain += sum((i in pos) - (i in neg) for i in top["instability"])
    metrics[a + "_minus_" + b] = gain/2400
pathlib.Path("raw.json").write_bytes(data)
pathlib.Path("metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
'''.encode()
