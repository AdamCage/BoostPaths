"""Frozen design and exact arithmetic for experiment 015."""
import csv
from fractions import Fraction
import hashlib
from itertools import product
import json
import re


PACK = "support_audit_v1"
ALGORITHMS = ("catboost", "xgboost", "lightgbm")
WORLDS = ("null", "up", "down")
METHODS = ("model", "amount", "history", "leaves", "bag", "ordered", "permuted", "raw_amount", "rarity")
OTHER_COUNTS = {"path", "joint", "ratio", "score"}
COMPARISONS = (("history", "model"), ("history", "amount"), ("ordered", "permuted"))
PAIRS = range(24)
K = 40
DESIGN = frozenset(product(ALGORITHMS, PAIRS, (0, 9, 100), WORLDS, ("error", "response")))
CELLS = len(DESIGN)
MAIN = "up_history_model"
INPUTS = ("manifest.json", "protocol.lock.json", "metrics.csv")
REQUIRED = {"algorithm", "replicate", "n_high", "world", "target", "k", *METHODS}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_manifest(files):
    if set(files) != set(INPUTS):
        raise ValueError("unexpected set of inputs")
    manifest = json.loads(files["manifest.json"])
    lock = files["protocol.lock.json"]
    protocol = manifest.get("protocol_sha256", "")
    if (manifest.get("id") != "015" or not re.fullmatch(r"[a-f0-9]{64}", protocol)
            or manifest.get("protocol_lock_sha256") != digest(lock)
            or json.loads(lock).get("protocol_sha256") != protocol):
        raise ValueError("experiment 015 lock differs from protocol in manifest")
    if manifest.get("files", {}).get("metrics.csv") != digest(files["metrics.csv"]):
        raise ValueError("metrics.csv differs from manifest")
    return protocol


def integer(value):
    if not re.fullmatch(r"0|[1-9][0-9]{0,2}", value):
        raise ValueError("expected a nonnegative integer")
    return int(value)


def paired_rows(files):
    """Check all panels, grouping three algorithms into one paired replicate."""
    reader = csv.reader(files["metrics.csv"].decode("utf-8-sig").splitlines(keepends=True), strict=True)
    names = tuple(next(reader, ()))
    if len(set(names)) != len(names) or not REQUIRED <= set(names):
        raise ValueError("incorrect CSV header")
    optional = OTHER_COUNTS.intersection(names)
    seen = set()
    rows = [dict(replicate=i, hits={w: {} for w in WORLDS}) for i in PAIRS]
    for fields in reader:
        if len(fields) != len(names):
            raise ValueError("incorrect row width")
        r = dict(zip(names, fields))
        i, n = integer(r["replicate"]), integer(r["n_high"])
        key = r["algorithm"], i, n, r["world"], r["target"]
        if key not in DESIGN or integer(r["k"]) != K:
            raise ValueError("unplanned experimental group or review budget")
        if key in seen:
            raise ValueError("duplicate observation")
        seen.add(key)
        hits = {m: integer(r[m]) for m in METHODS}
        if max(hits.values()) > K or any(integer(r[m]) > K for m in optional):
            raise ValueError("hit count exceeds review budget")
        if n == 9 and r["target"] == "error":
            rows[i]["hits"][r["world"]][r["algorithm"]] = hits
    if seen != DESIGN:
        raise ValueError("incomplete result table")
    return rows


def contrasts(rows):
    if [r["replicate"] for r in rows] != list(PAIRS):
        raise ValueError("missing or reordered pairs")
    values = {}
    for world, (left, right) in product(WORLDS, COMPARISONS):
        total = 0
        for row in rows:
            engines = row["hits"][world]
            if set(engines) != set(ALGORITHMS):
                raise ValueError("missing or unexpected algorithm")
            total += sum(counts[left]-counts[right] for counts in engines.values())
        values[f"{world}_{left}_{right}"] = float(Fraction(total, K*len(ALGORITHMS)*len(rows)))
    return values


def nested(values):
    return {w: {f"{a}_{b}": values[f"{w}_{a}_{b}"] for a, b in COMPARISONS} for w in WORLDS}
