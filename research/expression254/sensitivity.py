"""Descriptive post-test diagnostics, never inputs to fitting or selection."""

import argparse
import csv
import gzip
from statistics import fmean
from collections import defaultdict

from .tables import OUT, render
from .audit import _text


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def deletion(metrics):
    loss = {
        (r["key"], r["method"]): float(r["loss"])
        for r in metrics
        if r["panel"] == "real" and r["regime"] == "budget"
    }
    keys = sorted({k for k, m in loss})
    for control in (
        "axis-local",
        "global-FE",
        "local-2",
        "shared-pool",
        "catboost",
        "lightgbm",
        "xgboost",
    ):
        delta = {k: loss[k, "local-4"] - loss[k, control] for k in keys}
        for label in keys + sorted({k.split("-")[1] for k in keys}):
            values = defaultdict(list)
            for k, d in delta.items():
                source, seed = k.split("-")
                if label not in (k, seed):
                    values[source].append(d)
            yield dict(
                control=control,
                dropped=label,
                mean=fmean(fmean(v) for v in values.values()),
                wins=sum(fmean(v) < -1e-12 for v in values.values()),
            )


def discovery(metrics):
    signals = defaultdict(dict)
    for r in read("recovery"):
        if r["panel"] == "synthetic" and r["source"] in (
            "ros",
            "segment",
            "triple",
            "quad",
            "prodtriple",
        ):
            signals[r["source"] + "-" + r["seed"]][r["truth"]] = r["target"]
    for key, truth in sorted(signals.items()):
        models = {
            r["method"]: r
            for r in metrics
            if r["key"] == key
            and r["method"]
            in ("local-4", "global-FE", "ratio-local", "local-2", "forced", "oracle")
        }
        events = defaultdict(list)
        with gzip.open(OUT / "nodes" / (key + ".csv.gz"), "rt", encoding="utf-8") as f:
            next(f)
            for line in f:
                r = line.split(",")
                if r[0] in models and r[5] != "0":
                    expr = _text(tuple(map(int, r[5:10])))
                    if expr in truth:
                        events[r[0], expr].append((int(r[2]), len(r[4]), int(r[14])))
        for method, rec in models.items():
            for expr, target in truth.items():
                hits = events[method, expr]
                n_trees = int(rec["best"])
                yield dict(
                    key=key,
                    law=key.split("-")[0],
                    method=method,
                    target=target,
                    truth=expr,
                    trees=n_trees,
                    uses=len(hits),
                    first_tree=hits[0][0] if hits else None,
                    first_depth=hits[0][1] if hits else None,
                    at_root=sum(d == 0 for t, d, n in hits),
                    root_share=sum(d == 0 for t, d, n in hits) / n_trees,
                    row_weight=sum(n for t, d, n in hits) / (1200 * n_trees),
                )


def main(build):
    metrics = read("metrics")
    for name, rows in [
        ("deletion", list(deletion(metrics))),
        ("discovery", list(discovery(metrics))),
    ]:
        path = OUT / (name + ".csv")
        blob = render(rows)
        if build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(path)
        print(name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    main(p.parse_args().build)
