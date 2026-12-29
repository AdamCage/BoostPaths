"""Reference and fold interventions with one frozen final Off and one frozen term."""

import argparse
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

for lib in ("MKL", "OPENBLAS", "OMP", "NUMEXPR", "NUMBA", "VECLIB"):
    os.environ[lib + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "signal066"), str(HERE.parent / "policy069")]
import data66
import inject69 as inj
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths.blend_components import term
from boostpaths.decisionpair import baseline
from boostpaths.pair_screen import assess, path
from boostpaths.probepair import ProbePairBoost
from boostpaths.signalpair import columns, fit_block

KEY = ["task", "law", "repeat", "balanced", "B"]
STAGES = ("real", "injected")


class Anchor(ProbePairBoost):
    def _anchor(self, x, y, parts):
        self.cv_ = super()._anchor(x, y, parts)
        return self.cv_


def loss(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


def start():
    return time.process_time_ns(), time.perf_counter_ns()


def charge(rec, label, t0):
    for clock, a, b in zip(("cpu", "wall"), t0, start(), strict=True):
        field = label + "_" + clock
        rec[field] = rec.get(field, 0) + (b - a)


def splits(x, y, original, seed, j):
    if j == 0:
        return original
    state = int(np.random.default_rng([700303, seed, j]).integers(1 << 30))
    return list(StratifiedKFold(3, shuffle=True, random_state=state).split(x, y))


def candidate(x, y, seed):
    key = path(x, y, seed)
    obj = term(x, y, key) if key is not None else None
    assert (key is None) == (obj is None)
    return key, obj


def evaluate(x, y, parts, seed, j, base, final_key, record):
    proxy = np.empty(len(y))
    nested = np.empty(len(y))
    seen = np.zeros(len(y), dtype=int)
    support = fallback = wrap = 0
    s_a = s_n = v = 0.0
    for i, (a, b) in enumerate(parts):
        assert np.array_equal(np.sort(np.r_[a, b]), np.arange(len(y)))
        seen[b] += 1
        xx, yy, xv = x[a], y[a], x[b]
        local_seed = seed + 8192 * i
        inner = local_seed - 24576
        wrap += int(inner < 0)
        if inner < 0:
            inner += 1 << 30
        t = start()
        cv = (
            base.cv_[b]
            if not j
            else columns(fit_block(xx, yy, local_seed, "off"), xv, baseline(yy))
        )
        proxy[b] = baseline(yy) + cv[:, 1:3] @ [0.7, 0.3]
        charge(record, f"proxy{j}", t)
        t = start()
        fit = ProbePairBoost(rule="off", seed=inner).fit(xx, yy)
        nested[b] = fit.base_margin(xv)
        charge(record, f"nested{j}", t)
        fallback += int(fit.fallback_)
        if not fit.fallback_ and local_seed >= 24576:
            assert np.allclose(
                columns(fit.fitted_, xv, baseline(yy)), cv, atol=1e-13, rtol=0.0
            )
        t = start()
        key, obj = candidate(xx, yy, local_seed)
        d = obj.margin(xv) if obj is not None else np.zeros(len(b))
        charge(record, f"nominate{j}", t)
        support += int(key is not None and key == final_key)
        v += float(0.25 * (d @ d))
        s_a += float(d @ (y[b] - expit(proxy[b])))
        s_n += float(d @ (y[b] - expit(nested[b])))
    assert np.all(seen == 1)
    values = {
        "support": support,
        "sa": s_a,
        "sn": s_n,
        "radius": v,
        "inner_fallback": fallback,
        "wrap": wrap,
        "proxy_loss": loss(y, proxy),
        "nested_loss": loss(y, nested),
        "ref_mse": np.mean((nested - proxy) ** 2),
    }
    record.update({label + str(j): num for label, num in values.items()})


def one(item):
    task, law, r, balanced, pair, batch = item
    x, y, test, yt, folds, seed = batch
    y = np.asarray(y, dtype=np.float64)
    assert len(y) in (64, 128)
    row = {
        "task": task,
        "law": law,
        "repeat": r,
        "balanced": balanced,
        "B": len(y),
        "seed": seed,
        "p": x.shape[1],
        "held": len(yt),
        "fallback": int(not folds),
    }
    t = start()
    base = Anchor(rule="off", seed=seed).fit(x, y, folds=folds)
    charge(row, "base", t)
    t = start()
    key, obj = candidate(x, y, seed + 24576) if folds else (None, None)
    charge(row, "final", t)
    row.update(candidate=int(key is not None), hit=int(key is not None and key == pair))
    for j in range(3):
        if folds:
            parts = splits(x, y, folds, seed, j)
            evaluate(x, y, parts, seed, j, base, key, row)
        else:
            for label in (
                "support",
                "sa",
                "sn",
                "radius",
                "inner_fallback",
                "wrap",
                "proxy_loss",
                "nested_loss",
                "ref_mse",
            ):
                row[label + str(j)] = 0.0
            for label in ("nominate", "proxy", "nested"):
                for suffix in ("cpu", "wall"):
                    row[f"{label}{j}_{suffix}"] = 0
    weights = {}
    for k in (1, 3):
        support = sum(row["support" + str(i)] for i in range(k))
        radius = sum(row["radius" + str(i)] for i in range(k)) / k
        for ref in ("A", "N"):
            score = sum(row["s" + ref.lower() + str(i)] for i in range(k)) / k
            w = (
                float(np.clip((score - np.sqrt(radius)) / (4 + radius), 0, 1))
                if key is not None
                else 0.0
            )
            weights[ref + str(k)] = w
            weights[ref + str(k) + "s"] = w if support >= 2 * k else 0.0
    # Independent reference check, never charged as part of the estimator.
    row["checked"] = int(bool(folds) and r == 0 and len(y) == 64)
    if row["checked"]:
        old = assess(x, y, folds, seed, base.cv_, "path")
        assert old.pair == key and old.support == row["support0"]
        assert abs(weights["A1"] - old.weight("soft")) < 1e-12
        assert abs(weights["A1s"] - old.weight("stable")) < 1e-12
    z = base.base_margin(test)
    direction = obj.margin(test) if obj is not None else np.zeros(len(yt))
    row["off"] = loss(yt, z)
    for name, w in weights.items():
        row[name + "_w"] = w
        row[name] = loss(yt, z + w * direction)
    return row


def inputs(stage):
    if stage == "real":
        for job in data66.jobs("pilot", 700301, 3):
            yield job[1], "real", job[2], -1, None, data66.unpack(job)
    else:
        for task, x in inj.tables():
            for rep in range(2):
                for balanced in (True, False):
                    history = inj.make(task, x, rep, 700302, balanced=balanced)
                    for law in inj.LAWS:
                        key = (
                            history.pair if law in ("weak", "strong", "mixed") else None
                        )
                        for b in (64, 128):
                            yield (
                                task,
                                law,
                                rep,
                                int(balanced),
                                key,
                                history.split(b, law),
                            )


def warm():
    global _threads
    _threads = threadpool_limits(limits=1)
    rnd = np.random.default_rng(700304)
    x = rnd.normal(size=(64, 8))
    y = np.tile([0.0, 1.0], 32)
    parts = list(StratifiedKFold(3, shuffle=True, random_state=55666).split(x, y))
    base = Anchor(rule="off", seed=55666).fit(x, y, folds=parts)
    evaluate(x, y, parts, 55666, 1, base, candidate(x, y, 55666)[0], {})


def compute(pool, stage, workers):
    source = iter(inputs(stage))
    pending = set()
    rows = []
    t = time.monotonic()
    size = 402 if stage == "real" else 720
    while True:
        while len(pending) < 3 * workers:
            job = next(source, None)
            if job is None:
                break
            pending.add(pool.submit(one, job))
        if not pending:
            break
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            rows.append(future.result())
            if not len(rows) % 50 or len(rows) == size:
                print(
                    f"{stage} {len(rows)} / {size} after {time.monotonic() - t:.1f} s",
                    flush=True,
                )
    assert len(rows) == size
    return pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    cli.add_argument("--stage", choices=STAGES)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
        for stage in STAGES if args.stage is None else [args.stage]:
            dest = HERE / f"nested_{stage}.csv.gz"
            if dest.exists() and not args.replay:
                raise FileExistsError(dest)
            frame = compute(pool, stage, args.workers)
            if not args.replay:
                frame.to_csv(
                    dest,
                    index=False,
                    mode="x",
                    compression={"method": "gzip", "mtime": 0},
                )
            use = [col for col in frame if not col.endswith(("_cpu", "_wall"))]
            pd.testing.assert_frame_equal(
                pd.read_csv(dest)[use],
                frame[use],
                check_dtype=False,
                rtol=1e-11,
                atol=1e-12,
            )
            print(f"{stage} verified", flush=True)


if __name__ == "__main__":
    run()
