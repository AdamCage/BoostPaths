"""Reconstruct experiment 005 from individual predictions with no ML dependencies."""
import csv
import hashlib
import heapq
import itertools
import json
import math
import re


PACK = "transfer_audit_v1"
METHODS = ("instability", "base", "support", "full", "permuted")
HEADER = ("dataset,algorithm,n_train,replicate,row,instability,score,distance,shap,bag,"
          "order,leaves,base,support,full,permuted").split(",")
GROUPS = tuple(itertools.product(("german", "banknote", "wine", "bank"),
                                 ("catboost", "xgboost", "lightgbm"), (300, 700), range(4)))
N, K = 250, 25
PAIRS = (("support", "base"), ("full", "support"), ("full", "permuted"))
MAIN = "support_minus_base"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_manifest(files):
    manifest = json.loads(files["manifest.json"])
    protocol = manifest["protocol_sha256"]
    actual = digest(files["scores.csv"])
    if (manifest.get("id", "005") != "005" or not re.fullmatch("[a-f0-9]{64}", protocol)
            or manifest["scores_sha256"] != actual
            or manifest.get("files", {}).get("scores.csv", actual) != actual):
        raise ValueError("experiment 005 manifest does not match scores or protocol")
    if "protocol_lock_sha256" in manifest:
        lock = files["protocol.lock.json"]
        if digest(lock) != manifest["protocol_lock_sha256"] or json.loads(lock)["protocol_sha256"] != protocol:
            raise ValueError("experiment 005 lock differs from recorded protocol")
    return protocol


def rankings(data):
    """Heap selection on (score, -row) is independent of the primary full sort."""
    groups = {g: {} for g in GROUPS}
    records = csv.reader(data.decode("utf-8-sig").splitlines(), strict=True)
    if next(records, []) != HEADER:
        raise ValueError("unexpected header in experiment 005")
    for fields in records:
        if len(fields) != len(HEADER):
            raise ValueError("invalid row width")
        key = fields[0], fields[1], int(fields[2]), int(fields[3])
        row = int(fields[4])
        if key not in groups or not 0 <= row < N or row in groups[key]:
            raise ValueError(f"unexpected or duplicate row {row} in {key}")
        values = list(map(float, fields[5:]))
        if not all(map(math.isfinite, values)) or values[0] < 0:
            raise ValueError("invalid numerical data in scores.csv")
        groups[key][row] = (values[0], *values[-4:])
    ranks = []
    for key, cohort in sorted(groups.items()):
        if len(cohort) != N:
            raise ValueError(f"incomplete cohort {key}")
        top = {name: heapq.nlargest(K, cohort, key=lambda i: (cohort[i][j], -i))
               for j, name in enumerate(METHODS)}
        ranks.append({"group": list(key), "top": top})
    return ranks


def contrasts(ranks):
    """The denominator is fixed, so sum the integer hit differences exactly."""
    counts = dict.fromkeys(METHODS[1:], 0)
    for record in ranks:
        top = record["top"]
        for name in counts:
            counts[name] += sum(i in top[name] for i in top["instability"])
    return {f"{a}_minus_{b}": (counts[a] - counts[b]) / (len(GROUPS) * K) for a, b in PAIRS}
