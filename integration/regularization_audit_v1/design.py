"""Frozen pairing and tuning design for experiment 011, independent of model code."""
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
from itertools import product
import json
import re


PACK = "regularization_audit_v1"
REPLICATES = range(16)
LEVELS = (0, 9, 100)
METHODS = ("standard", "length", "direction", "curvature", "adaptive", "shrink", "business",
           "xgb", "dart")
TRIALS = range(6)
KEYS = ("replicate", "n_high", "method", "trial")
TARGETS = ("log_loss", "expected_loss", "ece", "instability", "response_mae")
MAIN = "expected_loss"
GROUPS = set(product(REPLICATES, LEVELS, METHODS))
INPUTS = ("manifest.json", "protocol.lock.json", "metrics.csv", "tuning.csv")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_manifest(files):
    if set(files) != set(INPUTS):
        raise ValueError("unexpected set of inputs")
    manifest = json.loads(files["manifest.json"])
    lock = files["protocol.lock.json"]
    protocol = manifest.get("protocol_sha256", "")
    if (manifest.get("id") != "011" or not re.fullmatch("[a-f0-9]{64}", protocol)
            or manifest.get("protocol_lock_sha256") != digest(lock)
            or json.loads(lock).get("protocol_sha256") != protocol):
        raise ValueError("experiment 011 lock differs from protocol in manifest")
    for name in ("metrics.csv", "tuning.csv"):
        if manifest.get("files", {}).get(name) != digest(files[name]):
            raise ValueError(f"{name} differs from manifest")
    return protocol


def _records(data, tuning):
    reader = csv.reader(data.decode("utf-8-sig").splitlines(), strict=True)
    names = tuple(next(reader, ()))
    required = KEYS + (("val_loss",) if tuning else TARGETS)
    if (len(names) != len(set(names)) or not set(required) <= set(names)
            or (tuning and names != required)):
        raise ValueError("incorrect CSV header")
    for fields in reader:
        if len(fields) != len(names):
            raise ValueError("incorrect row width")
        row = dict(zip(names, fields))
        key = int(row["replicate"]), int(row["n_high"]), row["method"]
        trial = int(row["trial"])
        if key not in GROUPS or trial not in TRIALS:
            raise ValueError(f"unplanned group or trial {key}, {trial}")
        for name in required[4:]:
            text = row[name]
            if (len(text) > 48 or not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]{1,3})?", text)):
                raise ValueError(f"invalid numeric field {name}")
            x = Decimal(text)
            if (x < 0 or not -360 <= x.adjusted() <= 308
                    or (name in {"ece", "response_mae"} and x > 1)):
                raise ValueError(f"out of range {name}")
        yield key, trial, row


def paired_rows(files):
    """Check all settings before selecting the 16 pairs with nine high applications."""
    budgets = {k: {} for k in GROUPS}
    for key, trial, row in _records(files["tuning.csv"], True):
        if trial in budgets[key]:
            raise ValueError(f"duplicate trial for {key}")
        budgets[key][trial] = Decimal(row["val_loss"])
    if any(len(entries) != len(TRIALS) for entries in budgets.values()):
        raise ValueError("incomplete tuning budget")
    chosen = {}
    for key, trial, row in _records(files["metrics.csv"], False):
        if key in chosen:
            raise ValueError(f"duplicate selected model for {key}")
        winner = min(TRIALS, key=lambda i: (budgets[key][i], i))
        if trial != winner:
            raise ValueError(f"selected trial differs from validation minimum for {key}")
        chosen[key] = {name: row[name] for name in TARGETS}
    if set(chosen) != GROUPS:
        raise ValueError("incomplete result table")
    return [dict(replicate=i, standard=chosen[i, 9, "standard"], adaptive=chosen[i, 9, "adaptive"])
            for i in REPLICATES]


def contrasts(rows):
    """Exact decimal input fractions. Convert only the final averages to float."""
    return {col: float(sum(Fraction(r["adaptive"][col]) - Fraction(r["standard"][col])
                           for r in rows) / len(REPLICATES)) for col in TARGETS}
