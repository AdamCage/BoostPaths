"""Build the standalone comparison of stages 052 and 053 from aggregate CSVs."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean


METHODS = ("lightgbm", "path", "weak", "zero", "shuffle", "l2", "catboost", "xgboost", "sklearn")
SIZES = (1000, 3000, 5000, 10000)
MODES = ("fixed", "selected")
SCENARIOS = ("stationary", "shift", "joint")
WINDOWS = {"sba": 14, "prosper": 2}
FIELDS = ("rounds", "train_loss", "validation_loss", "test_loss", "holdout_loss",
          "train_auc", "validation_auc", "test_auc", "holdout_auc", "S", "D",
          "future", "auc_gap", "auc_sd", "train_C", "holdout_C", "holdout_Cpi", "constant")


def _read(folder, name):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    raw = (folder / name).read_bytes()
    if (manifest["stage"] != int(folder.name)
            or sha256(raw).hexdigest() != manifest["artifacts"][name]):
        raise ValueError(f"{folder}/{name} does not match the manifest")
    return csv.DictReader(raw.decode("utf-8").splitlines())


def _key(panel, n, mode, window="all"):
    return f"{panel}:{n}:{mode}:{window}"


def collect(root):
    panels = [(s, "all") for s in (*SCENARIOS, *WINDOWS)]
    panels += [(s, str(w)) for s, count in WINDOWS.items() for w in range(count)]
    data = {_key(p, n, m, w): {} for (p, w), n, m in product(panels, SIZES, MODES)}
    for folder, name in (("052", "means.csv"), ("053", "means.csv"), ("053", "windows.csv")):
        for r in _read(root / folder, name):
            panel = r["horizon"] if folder == "052" else r["source"]
            if not (folder == "052" and r["source"] == "sim" and panel in SCENARIOS
                    or folder == "053" and r["horizon"] == "real" and panel in WINDOWS):
                raise ValueError("Invalid source or horizon")
            window = r["window"] if name == "windows.csv" else "all"
            key = _key(panel, r["n"], r["mode"], window)
            method = r["method"]
            if key not in data or method not in METHODS or method in data[key]:
                raise ValueError(f"Unknown or duplicate row for {key} {method}")
            row = {k: float(r[k]) for k in FIELDS}
            if not all(map(math.isfinite, row.values())) or not 0 <= row["constant"] <= 1:
                raise ValueError(f"Invalid measurements for {key} {method}")
            data[key][method] = row
    for key, group in data.items():
        if set(group) != set(METHODS):
            raise ValueError(f"Incomplete group {key}")
    for panel, n, mode, method in product(WINDOWS, SIZES, MODES, METHODS):
        mean = data[_key(panel, n, mode)][method]
        rows = [data[_key(panel, n, mode, w)][method] for w in range(WINDOWS[panel])]
        for field in FIELDS:
            if not math.isclose(mean[field], fmean(r[field] for r in rows), abs_tol=1e-10):
                raise ValueError(f"Inconsistent window mean {panel} {n} {mode} {method} {field}")
    return data


def context(root, data):
    """Only the prespecified simulation comparison has simultaneous intervals."""
    focus = data[_key("shift", 1000, "fixed")]
    metrics = ("S", "D", "holdout_loss", "holdout_auc")
    bounds = {}
    for r in _read(root / "052", "intervals.csv"):
        k = r["contrast"]
        if k not in metrics:
            continue
        point = focus["path"][k] - focus["lightgbm"][k]
        lo, hi = float(r["lower"]), float(r["upper"])
        if (k in bounds or not math.isclose(point, float(r["delta"]), abs_tol=1e-10)
                or not math.isfinite(lo) or not math.isfinite(hi) or hi < lo):
            raise ValueError(f"Invalid primary comparison for {k}")
        bounds[k] = [lo, hi]
    drift = {}
    for r in _read(root / "053", "drift.csv"):
        if r["period"] != "holdout":
            continue
        key = f'{r["source"]}:{r["window"]}'
        if key in drift:
            raise ValueError(f"Duplicate drift row {key}")
        drift[key] = [float(r["psi_mean"]), float(r["rate_change"])]
    expected = {f"{s}:{w}" for s, count in WINDOWS.items() for w in range(count)}
    if set(drift) != expected or set(bounds) != set(metrics):
        raise ValueError("Incomplete primary intervals or drift estimates")
    return {"bounds": bounds, "drift": drift}


def render(root=Path("results")):
    data = collect(root)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    aux = json.dumps(context(root, data), separators=(",", ":"), allow_nan=False)
    template = Path("templates/penalty.html").read_text(encoding="utf-8")
    if ("<" in payload or "<" in aux or template.count("__PENALTY_DATA__") != 1
            or template.count("__PENALTY_CONTEXT__") != 1):
        raise ValueError("Invalid HTML template")
    template = template.replace("__PENALTY_CONTEXT__", aux)
    return template.replace("__PENALTY_DATA__", payload).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    target = Path("results/053/explorer.html")
    if cli.parse_args().check:
        if target.read_bytes() != render():
            raise ValueError("Explorer differs from the frozen tables or template")
    else:
        target.write_bytes(render())
