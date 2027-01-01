"""Rebuild paired contrasts and diagnostics from the sealed external records."""

import argparse
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

OUT = Path("results/254")
SCORES = (
    "loss",
    "labeled",
    "auc",
    "brier",
    "cpu",
    "spent",
    "over",
    "cap",
    "attempts",
    "best",
    "attempted",
    "one_ns",
    "batch_ns",
    "bytes",
    "reads",
    "depth",
    "shift",
    "peak",
    "arithmetic_rate",
    "at_cap",
    "global_seconds",
)
STAGES = (
    "fields_proposed",
    "fields_screened",
    "fields_won",
    "proposed",
    "screened",
    "won",
    "similarity",
    "agreement",
    "coverage",
    "root_hits",
    "child_hits",
)
EXTRA = (
    ("ratio-local", "axis-local"),
    ("local-2", "ratio-local"),
    ("local-3", "local-2"),
    ("scaled-fee", "local-4"),
    ("forced", "local-4"),
    ("global-FE", "axis-local"),
    ("catboost-FE", "catboost"),
    ("xgboost-FE", "xgboost"),
    ("lightgbm-FE", "lightgbm"),
)


def groups(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    yield from sorted(out.items())


def avg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return fmean(vals) if vals else None


def reduce_scores(rows, keys):
    for ids, part in groups(rows, *keys):
        yield dict(zip(keys, ids), n=len(part), **{k: avg(part, k) for k in SCORES})


def comparisons(summary, metrics):
    for panel, table in (
        ("real", [r for r in summary if r["panel"] == "real" and r["source"] != "all"]),
        ("synthetic", [r for r in metrics if r["panel"] == "synthetic"]),
        ("small", [r for r in metrics if r["panel"] == "small"]),
    ):
        cols = ["regime"] if panel == "real" else ["regime", "source"]
        for ids, part in groups(table, *cols):
            axis = "source" if panel == "real" else "seed"
            source = "all" if panel == "real" else ids[1]
            lookup = {(r[axis], r["method"]): r for r in part}
            units = sorted({r[axis] for r in part})
            controls = sorted({r["method"] for r in part} - {"local-4"})
            for test, other in [("local-4", m) for m in controls] + list(EXTRA):
                if not all((u, test) in lookup and (u, other) in lookup for u in units):
                    continue
                left = [lookup[u, test] for u in units]
                right = [lookup[u, other] for u in units]
                delta = [a["loss"] - b["loss"] for a, b in zip(left, right)]
                n = len(delta)
                loo = [fmean(delta[:i] + delta[i + 1 :]) for i in range(n)]
                wins = sum(d < -1e-12 for d in delta)
                losses = sum(d > 1e-12 for d in delta)
                sample = np.random.default_rng(254007).choice(
                    np.array(delta), size=(20000, n)
                )
                lo, hi = np.quantile(sample.mean(axis=1), [0.025, 0.975])
                cost = avg(right, "cpu")
                ratio = avg(left, "cpu") / cost if cost else None
                yield dict(
                    panel=panel,
                    source=source,
                    regime=ids[0],
                    candidate=test,
                    control=other,
                    n=n,
                    mean=fmean(delta),
                    median=median(delta),
                    lo=lo,
                    hi=hi,
                    wins=wins,
                    ties=n - wins - losses,
                    losses=losses,
                    worst=max(delta),
                    worst_unit=units[delta.index(max(delta))],
                    loo_min=min(loo),
                    loo_max=max(loo),
                    cpu_ratio=ratio,
                    gate=int(
                        fmean(delta) <= -0.002
                        and wins * 2 > n
                        and max(loo) < 0.0
                        and ratio is not None
                        and ratio <= 1.5
                    )
                    if panel == "real"
                    and test == "local-4"
                    and ids[0] == "budget"
                    and other in ("axis-local", "global-FE")
                    else None,
                )


def compute():
    cases = json.loads((OUT / "protocol.json").read_bytes())["cases"]

    def read(name):
        with gzip.open(OUT / (name + ".jsonl.gz")) as stream:
            for line in stream:
                yield json.loads(line)

    costs = {}
    trials = []
    bank = []
    for s in read("decisions"):
        key = s["key"]
        costs[key] = s["selection"] / 1e9
        for rank, (expr, score) in enumerate(zip(s["bank"], s["scores"]), 1):
            bank.append(
                dict(
                    key=key,
                    rank=rank,
                    op=expr[0],
                    a=expr[1],
                    b=expr[2],
                    c=expr[3],
                    d=expr[4],
                    score=score,
                    seconds=costs[key],
                    pairs=s["counts"][0],
                    triples=s["counts"][1],
                    quads=s["counts"][2],
                )
            )
        for method, path in s["trials"].items():
            for t in path:
                trials.append(
                    dict(
                        key=key,
                        method=method,
                        **t,
                        admitted=int(
                            method not in s["choices"] or t["total"] <= s["cap"]
                        ),
                        budget_winner=int(s["choices"].get(method) == t["i"]),
                        prep_ns=s["prep"],
                        selection_ns=s["selection"] if method.endswith("-FE") else 0,
                    )
                )
    metrics, orders, freq, top, recover = [], [], [], [], []
    for state in read("external"):
        key = state["key"]
        c = cases[key]
        panel = "real" if c["real"] else "small" if c["small"] else "synthetic"
        for record in state["records"]:
            row = record["row"]
            m = row["method"]
            idx = dict(
                panel=panel,
                source=c["name"],
                seed=c["seed"],
                method=m,
                regime=row["regime"],
            )
            rate = None
            if "orders" in record:
                o = record["orders"]
                wins = sum(a["won"] for a in o)
                rate = (wins - o[0]["won"]) / wins if wins else 0.0
                orders.extend(dict(idx, **a) for a in o)
                freq.extend(dict(idx, op=q, n=n) for q, n in record["families"].items())
                top.extend(dict(idx, expression=q, n=n) for q, n in record["top"])
                recover.extend(
                    dict(idx, loss=row["loss"], **a) for a in record["recovery"]
                )
            metrics.append(
                dict(
                    idx,
                    **row,
                    arithmetic_rate=rate,
                    at_cap=int(row["attempted"] == 96),
                    global_seconds=costs[key] if m.endswith("-FE") else 0.0,
                )
            )
    keys = ["panel", "source", "regime", "method"]
    summary = list(reduce_scores(metrics, keys))
    pooled = [
        dict(r, source="all")
        for r in summary
        if r["panel"] == "real" and not r["method"].endswith("-native")
    ]
    summary.extend(reduce_scores(pooled, keys))
    contrasts = list(comparisons(summary, metrics))
    lookup = {
        (r["panel"], r["source"], r["seed"], r["method"]): r["loss"]
        for r in metrics
        if r["regime"] == "fixed"
    }
    for r in recover:
        for control in ("oracle", "axis-local"):
            r["minus_" + control] = (
                r["loss"] - lookup[r["panel"], r["source"], r["seed"], control]
            )
    hit = []
    for ids, part in groups(recover, *keys, "target"):
        miss = [r for r in part if not r["won"]]
        hit.append(
            dict(
                zip([*keys, "target"], ids),
                n=len(part),
                **{k: avg(part, k) for k in STAGES},
                comparisons=sum(r["coverage"] is not None for r in part),
                loss=avg(part, "loss"),
                misses=len(miss),
                loss_if_missed=avg(miss, "loss"),
                missed_minus_oracle=avg(miss, "minus_oracle"),
                missed_minus_axis=avg(miss, "minus_axis-local"),
            )
        )
    return dict(
        metrics=metrics,
        summary=summary,
        contrasts=contrasts,
        orders=orders,
        families=freq,
        top=top,
        recovery=recover,
        hit_rates=hit,
        dictionaries=bank,
        trials=trials,
    )


def render(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: format(v, ".15g") if isinstance(v, float) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode()


def main(build=False):
    for name, rows in compute().items():
        path = OUT / (name + ".csv")
        blob = render(rows)
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"{name} differs")
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
