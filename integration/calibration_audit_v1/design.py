"""Frozen design and independent arithmetic for the 013 calibration audit."""
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
from itertools import product
import json
import re


PACK = "calibration_audit_v1"
DATASETS = ("linear", "interaction", "credit")
PAIRS = tuple(product(DATASETS, range(32)))
MECHANISMS = ("clean", "symmetric", "asymmetric", "localized")
METHODS = ("standard", "length")
DESIGN = (("raw", 0), *product(("offset", "platt"), (9, 25, 50, 100, 300, 1000)))
CELLS = len(PAIRS)*len(MECHANISMS)*len(METHODS)*len(DESIGN)
REPORTED = ("raw_0", "platt_50", "platt_300", "offset_50")
MAIN = "localized_platt_50"
INPUTS = ("manifest.json", "protocol.lock.json", "metrics.csv")
REQUIRED = {"dataset", "replicate", "mechanism", "method", "budget", "calibrator", "expected"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_manifest(files):
    if set(files) != set(INPUTS):
        raise ValueError("unexpected set of inputs")
    manifest = json.loads(files["manifest.json"])
    lock = files["protocol.lock.json"]
    protocol = manifest.get("protocol_sha256", "")
    if (manifest.get("id") != "013" or not re.fullmatch(r"[a-f0-9]{64}", protocol)
            or manifest.get("protocol_lock_sha256") != digest(lock)
            or json.loads(lock).get("protocol_sha256") != protocol):
        raise ValueError("experiment 013 lock differs from protocol in manifest")
    if manifest.get("files", {}).get("metrics.csv") != digest(files["metrics.csv"]):
        raise ValueError("metrics.csv differs from manifest")
    return protocol


def paired_rows(files):
    """Check all cells before extracting matched pairs for the selected comparisons."""
    reader = csv.reader(files["metrics.csv"].decode("utf-8-sig").splitlines(keepends=True), strict=True)
    names = tuple(next(reader, ()))
    if len(set(names)) != len(names) or not REQUIRED <= set(names):
        raise ValueError("incorrect CSV header")
    seen = set()
    rows = {k: dict(dataset=k[0], replicate=k[1], standard={}, length={}) for k in PAIRS}
    for fields in reader:
        if len(fields) != len(names):
            raise ValueError("incorrect row width")
        r = dict(zip(names, fields))
        mechanism, method = r["mechanism"], r["method"]
        pair = r["dataset"], int(r["replicate"])
        calibration = r["calibrator"], int(r["budget"])
        if (pair not in rows or method not in METHODS or mechanism not in MECHANISMS
                or calibration not in DESIGN):
            raise ValueError("unplanned experimental group")
        cell = pair, mechanism, method, calibration
        if cell in seen:
            raise ValueError("duplicate observation")
        seen.add(cell)
        value = r["expected"]
        if (len(value) > 48 or not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]{1,3})?", value)
                or Decimal(value) < 0 or not -360 <= Decimal(value).adjusted() < 308):
            raise ValueError("invalid expected log loss")
        suffix = f"{calibration[0]}_{calibration[1]}"
        if suffix in REPORTED:
            rows[pair][method][f"{mechanism}_{suffix}"] = value
    if len(seen) != CELLS:
        raise ValueError("incomplete result table")
    return list(rows.values())


def contrasts(rows):
    """Use exact fractions of the recorded decimals for all 96 paired differences."""
    if [(r["dataset"], r["replicate"]) for r in rows] != list(PAIRS):
        raise ValueError("missing or reordered pairs")
    values = {}
    for mechanism, suffix in product(MECHANISMS, REPORTED):
        name = f"{mechanism}_{suffix}"
        difference = sum(Fraction(r["length"][name])-Fraction(r["standard"][name]) for r in rows)
        values[name] = float(difference / len(PAIRS))
    return values


def nested(values):
    return {m: {suffix: values[f"{m}_{suffix}"] for suffix in REPORTED} for m in MECHANISMS}
