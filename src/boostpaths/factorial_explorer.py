"""Build the offline report from the frozen aggregate tables from 048 to 050."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def select(stage, name, columns, count, **filters):
    folder = Path("results") / f"{stage:03}"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    raw = (folder / name).read_bytes()
    if sha256(raw).hexdigest() != manifest["files"][name]:
        raise ValueError(f"{folder}/{name} does not match the manifest")
    fields = columns.split()
    data = []
    for r in csv.DictReader(raw.decode("utf8").splitlines()):
        if all(r[k] == v for k, v in filters.items()):
            data.append({k: r[k] if k in ("method", "profile", "world", "horizon", "source", "target")
                         else float(r[k]) for k in fields})
    if len(data) != count:
        raise ValueError("Incomplete report inputs")
    return data


def render():
    model = "train_n tune_n cal_n horizon "
    unit = model + "diag_n "
    data = dict(
        means=select(48, "means.csv", model + "profile train validation test holdout "
                     "train_auc validation_auc test_auc H_auc H_C H_C_relative spread absolute", 48),
        gains=select(48, "gains.csv", unit + "gain low high base order", 48, source="expected"),
        parts=select(49, "cells.csv", unit + "method variance squared_bias expected_mse", 240),
        forecast=select(50, "errors.csv", "horizon world target source method histories mean_target "
                        "mean_prediction rmse mae sign positive_target", 720))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path("templates/factorial.html").read_text(encoding="utf-8")
    if "<" in payload or template.count("__FACTS__") != 1:
        raise ValueError("Invalid HTML template")
    return template.replace("__FACTS__", payload).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    file = Path("results/050/explorer.html")
    raw = render()
    if args.check:
        if raw != file.read_bytes():
            raise ValueError("Explorer differs")
    else:
        file.write_bytes(raw)
