"""Descriptive sensitivity to source, task size and weighting for 088 and 090."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from research.holdout088 import panel

ROOT = Path("results/090")
SOURCES = {"openml.org": "OpenML", "archive.ics.uci.edu": "UCI",
           "raw.githubusercontent.com": "Rdatasets"}
LIBS = ["catboost", "lightgbm", "xgboost"]


def verified(folder):
    base = Path("results") / folder
    checks = json.loads((base/"checksums.json").read_bytes())
    path = base/"tasks.csv"
    if sha256(path.read_bytes()).hexdigest() != checks[path.name]:
        raise ValueError(f"Different table {path}")
    return pd.read_csv(path)


def summarize():
    first = verified("088").query("stage == 'first'").set_index(["task", "model"])
    scores = verified("090").set_index(["task", "model"])
    if first.index.has_duplicates or scores.index.has_duplicates:
        raise ValueError("Duplicate rows")
    prior = first.loc[scores.index]
    np.testing.assert_allclose(prior.logloss, scores.two, rtol=0., atol=1e-10)
    size = prior.xs("compact", level="model")[["n_train", "n_test"]]
    source = pd.Series({k: SOURCES[urlparse(v.url).hostname] for k, v in panel._SOURCES.items()})
    if set(size.index) != set(source.index) or len(size) != 30:
        raise ValueError("Different tasks")
    groups = {"all": size.index, "train<=2000": size.index[size.n_train <= 2000],
              "train>2000": size.index[size.n_train > 2000]}
    for label in SOURCES.values():
        groups[label] = source.index[source == label]
        groups["omit_"+label] = source.index[source != label]
    rows = []
    for variant in ["two", "six"]:
        matrix = scores[variant].unstack("model")
        for group, names in groups.items():
            for library in LIBS:
                d = (matrix.compact-matrix[library]).loc[names]
                if not np.isfinite(d).all():
                    raise ValueError("Missing matchup")
                wins, losses = int(sum(d < -1e-12)), int(sum(d > 1e-12))
                p = binomtest(wins, wins+losses, p=.5).pvalue if wins+losses else 1.
                rows.append(dict(paths=variant, group=group, model=library, n=len(d),
                                 mean=d.mean(), median=d.median(), wins=wins, losses=losses,
                                 weighted_by_test_size=np.average(d, weights=size.loc[names, "n_test"]),
                                 sign_p=p, sign_p_three=min(1., 3*p)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    df = summarize()
    out = ROOT/"sensitivity.csv"
    data = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if args.build:
        out.write_bytes(data)
    elif data != out.read_bytes():
        raise ValueError("Different sensitivity estimates")
    print(df.query("paths == 'six'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
