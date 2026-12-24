"""Recompute the paired contrast independently of the primary runner's sort."""
import csv
from hashlib import sha256
import heapq
import json
import math
import re


PACK_ID = "boosting_trajectories_v1"
METRIC = "macro_recall_gain"
HEADER = ("world,n_train,replicate,row,instability,score,tail,bag,order,shuffle,"
          "leaves,combined,full,permuted").split(",")
RANKED = ("instability", "combined", "full", "permuted")


def parse(files):
    if set(files) != {"scores.csv", "manifest.json"}:
        raise ValueError("the scores and the experiment manifest are required")
    manifest = json.loads(files["manifest.json"])
    protocol = manifest.get("protocol_sha256")
    if not isinstance(protocol, str) or not re.fullmatch("[0-9a-f]{64}", protocol):
        raise ValueError("invalid upstream protocol_sha256")
    expected = manifest.get("scores_sha256")
    if expected is not None and expected != sha256(files["scores.csv"]).hexdigest():
        raise ValueError("scores_sha256 mismatch")
    rows = csv.reader(files["scores.csv"].decode("utf-8-sig").splitlines(), strict=True)
    if next(rows, []) != HEADER:
        raise ValueError("unexpected scores.csv header")
    groups = {}
    for cells in rows:
        if len(cells) != len(HEADER):
            raise ValueError("bad scores.csv width")
        world, n, rep, row = cells[:4]
        n, rep, row = int(n), int(rep), int(row)
        values = list(map(float, cells[4:]))
        if (not world or n <= 0 or rep < 0 or row < 0 or values[0] < 0
                or not all(map(math.isfinite, values))):
            raise ValueError("invalid scores.csv values")
        cohort = groups.setdefault((world, n, rep), {})
        if row in cohort:
            raise ValueError("duplicate row in cohort")
        cohort[row] = (values[0], *values[-3:])
    if not groups or any(len(c) < 10 or set(c) != set(range(len(c))) for c in groups.values()):
        raise ValueError("each cohort needs contiguous row IDs from 0 and at least ten rows")
    return groups, protocol


def recompute(files):
    groups, protocol = parse(files)
    ranks, gain, control = [], [], []
    for key, cohort in sorted(groups.items()):
        k = len(cohort) // 10
        ids = {name: heapq.nlargest(k, cohort, key=lambda i: (cohort[i][j], -i))
               for j, name in enumerate(RANKED)}
        ranks.append({"group": list(key), "n": len(cohort), "ids": ids})
        truth = set(ids["instability"])
        hits = {name: len(truth.intersection(rows)) for name, rows in ids.items()}
        gain.append((hits["full"] - hits["combined"]) / k)
        control.append((hits["full"] - hits["permuted"]) / k)
    return ranks, math.fsum(gain)/len(gain), math.fsum(control)/len(control), protocol
