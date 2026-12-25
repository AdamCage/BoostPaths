"""Descriptive follow-up to 053. Remove Train from the dispersion measure, keeping the same models."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from .penalty_verify import digest

ROOT = Path("results/053")
PERIODS = ("validation", "test", "holdout")
KEY = ("source", "n", "mode", "method")


def summarize(rows):
    by_draw = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = tuple(row[k] for k in KEY)
        values = [np.std([float(row[f"{p}_{stat}"]) for p in PERIODS])
                  for stat in ("loss", "auc")]
        by_draw[key][row["window"]].append(values)
    result = []
    means = {key: np.mean([np.mean(block, axis=0) for block in windows.values()], axis=0)
             for key, windows in by_draw.items()}
    for key, (loss, auc) in means.items():
        ref = means[(*key[:3], "lightgbm")]
        result.append(dict(zip(KEY, key, strict=True), S_later=loss, auc_sd_later=auc,
                           delta_S_later=loss-ref[0], delta_auc_sd_later=auc-ref[1]))
    return result


def build():
    import json
    from io import StringIO
    source = ROOT / "runs.csv.gz"
    if digest(source) != json.loads((ROOT / "manifest.json").read_bytes())["artifacts"][source.name]:
        raise ValueError("Unverified run table")
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        rows = summarize(csv.DictReader(stream))
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    target = ROOT / "later.csv"
    if cli.parse_args().check:
        if build() != target.read_bytes():
            raise ValueError("Different later-period dispersion")
    else:
        target.write_bytes(build())
