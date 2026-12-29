"""Additional replay of known 068 splits. No model or threshold changes."""

import argparse
import csv
import gzip
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "confirm068"
OUT = HERE.parents[1] / "outputs" / "policy069" / "geo"


def run(data):
    import geo69 as g

    _, task, x, y = data
    rows = []
    lengths = {
        r: len(te) for scheme, r, _, te, _ in g.splits(task, x) if scheme == "random"
    }
    with g.threadpool_limits(limits=1):
        for r in range(6):
            rng = g.np.random.default_rng(
                [680201, int.from_bytes(task.encode(), "little"), r]
            )
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            te = order[128:]
            test = x[te]
            for n in (64, 128):
                tr = order[:n]
                folds = g.data66.old.split(x, y, tr, seed)
                xx, yy = x[tr].astype(float), y[tr].astype(float)
                off, model, _, _ = g.train(xx, yy, folds, seed)
                cat = g.catwide65.fit(xx, yy, folds, seed)
                z = off.decision_function(test)
                c = cat.decision_function(test)
                a = model.correct(test, z)
                m = model.local.predict(test)
                flat = z + model.eta * (model.local.b - z)
                fixed = z + 0.25 * (m - z)
                values = {"off": z, "cat": c, "auto": a, "fixed": fixed, "flat": flat}
                q = lengths[r]
                row = {
                    "task": task,
                    "repeat": r,
                    "n": n,
                    "seed": seed,
                    "ntest": len(te),
                    "nshort": q,
                    "eta": model.eta,
                    "active": int(model.eta > 0),
                    "fallback": int(off.fallback_),
                }
                for key, v in values.items():
                    row[key] = g.loss(y[te], v)
                    row["short_" + key] = g.loss(y[te[:q]], v[:q])
                for name, v in {"off": z, "cat": c}.items():
                    row[name + "_digest"] = hashlib.sha256(
                        g.np.ascontiguousarray(v, dtype="<f8").tobytes()
                    ).hexdigest()
                rows.append(row)
    return rows


def records(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verify(rows):
    by_key = {(row["task"], int(row["repeat"]), int(row["n"])): row for row in rows}
    assert len(rows) == len(by_key) == 204
    matched = set()
    with gzip.open(
        OLD / "external_curve.csv.gz", "rt", encoding="utf-8", newline=""
    ) as src:
        for old in csv.DictReader(src):
            if old["model"] not in ("Off", "CatWide") or int(old["step"]) != 1 - int(
                old["fallback"]
            ):
                continue
            key = old["task"], int(old["repeat"]), int(old["B"])
            if key not in by_key:
                continue
            row = by_key[key]
            method = "off" if old["model"] == "Off" else "cat"
            assert int(row["fallback"]) == int(old["fallback"])
            assert int(row["seed"]) == int(old["seed"])
            assert int(row["ntest"]) == int(old["test_count"])
            assert abs(float(row[method]) - float(old["loss"])) < 1e-10, (key, method)
            assert row[method + "_digest"] == old["digest"], (key, method)
            assert (key, method) not in matched
            matched.add((key, method))
    assert len(matched) == 408


def aggregate(rows, current):
    previous = {
        (r["task"], r["rule"], r["other"]): r
        for r in records(OLD / "external_tasks.csv")
        if r["scope"] == "normal" and r["metric"] == "loss" and r["B"] == "0"
    }
    out = []
    for task in sorted({r["task"] for r in rows}):
        old = [r for r in rows if r["task"] == task]
        new = [r for r in current if r["task"] == task and r["scheme"] == "random"]
        assert len(old) == 12 and len(new) == 16

        def delta(data, l, r):
            return fmean(float(x[l]) - float(x[r]) for x in data)

        def contrast(k, rule="cpu"):
            return float(previous[k, rule, "Off"]["right"]) - float(
                previous[k, rule, "CatWide"]["right"]
            )

        cpu = contrast(task)
        first = delta(old, "off", "cat")
        assert abs(first - contrast(task, "first")) < 1e-10
        short = delta(old, "short_off", "short_cat")
        fresh = delta(new, "off", "cat")
        out.append(
            {
                "task": task,
                "blend_cat_cpu": float(previous[task, "cpu", "CatWide"]["delta"]),
                "off_cat_cpu": cpu,
                "off_cat_first": first,
                "off_cat_short": short,
                "off_cat_new": fresh,
                "cpu_to_first": first - cpu,
                "first_to_short": short - first,
                "short_to_new": fresh - short,
                "active_old": fmean(float(r["active"]) for r in old),
                "auto_off_old": delta(old, "auto", "off"),
                "auto_cat_old": delta(old, "auto", "cat"),
                "auto_flat_old": delta(old, "auto", "flat"),
                "fixed_off_old": delta(old, "fixed", "off"),
                "auto_off_short": delta(old, "short_auto", "short_off"),
                "auto_off_new": delta(new, "auto", "off"),
            }
        )
    return out


def write_csv(name, data):
    with (OUT / name).open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    import geo69 as g

    tasks = [row for row in g.tasks() if row[0] == "registry"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [record for block in pool.map(run, tasks) for record in block]
    verify(rows)
    write_csv("geo_replay.csv", rows)
    write_csv("geo_bridge.csv", aggregate(rows, records(OUT / "geo_rows.csv")))
    print("Matched 408 stored margins and test losses.")


if __name__ == "__main__":
    main()
