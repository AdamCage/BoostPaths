"""First-seed decomposition for 064b on exactly the same data, folds, and paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from analysis64 import SPLIT, compare, save
from budget import digest
from inputs64 import HERE, ss
from replicate64 import experiments

from boostpaths.autopair import combine
from boostpaths.prefixpair import (
    RankSmoother,
    checkpoints,
    gate_paths,
    pair_parts,
    parameters,
    paths,
    pilots,
    replay_decision,
)


def prediction(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    rows = []

    def add(model, z, rho):
        rows.append(
            {
                **meta,
                "model": model,
                "rho": rho,
                "replay": use,
                "hash": digest(z),
                **ss.study.metrics(yt, z),
            }
        )

    if not folds:
        use = False
        for model in [
            "PrefixPair",
            "AutoPair",
            "Early",
            "Fresh",
            "Always",
            "NoPairs",
            "NoKernel",
        ]:
            add(model, np.full(len(test), init), 0.0)
        return rows
    xx = pilots(x, y, folds, seed)
    _, _, use = replay_decision(y, xx[:, 2] + xx[:, 3], xx[:, 4] + xx[:, 5])
    sub = seed + 24576
    g = checkpoints(gate_paths(x, y, sub), test)
    kernel = RankSmoother.fit(x, y).margin(test)
    for selected in (False, True):
        full = pair_parts(
            paths(x, y, sub, "coverage" if selected else "fresh", members=2), test
        )

        def record(name, rho, c, full=full):
            values = np.column_stack([g @ np.array([1.0 - rho, rho]), full, kernel])
            add(name, values @ c[:-1] + c[-1], rho)

        _, rho, c = parameters(xx, y, selected)
        record("Always" if selected else "Fresh", rho, c)
        if selected != use:
            continue
        record("PrefixPair", rho, c)
        _, _, coef = parameters(xx, y, selected, False)
        record("AutoPair", 1.0, coef)
        design = xx[:, [1, 4, 5, 6] if selected else [1, 2, 3, 6]].copy()
        design[:, 0] = xx[:, 0]
        record("Early", 0.0, combine(design, y))
        # Conditional ablations: keep the original rho, refit slopes on retained columns.
        design[:, 0] = xx[:, :2] @ np.array([1.0 - rho, rho])
        record("NoPairs", rho, combine(design, y, paired=False))
        record("NoKernel", rho, combine(design, y, smooth=False))
    return rows


def analyze(tag, check):
    f = pd.read_csv(HERE / (tag + "_parts.csv.gz"))
    curve = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
    b = curve.query("model=='PrefixPair' and (step==1 or fallback==1)")
    matched = b.merge(
        f.query("model=='PrefixPair'"),
        on=SPLIT,
        validate="one_to_one",
        suffixes=("", "_part"),
    )
    assert len(matched) == len(b) and len(f) == 7 * len(b)
    assert (matched.digest == matched.hash).all()
    assert (matched.rho == matched.rho_part).all()
    for col in ["seed", "train_hash", "fold_hash", "test_hash"]:
        assert (matched[col] == matched[col + "_part"]).all()
    print("first seed hashes", len(matched), flush=True)
    records = []
    for panel, block in f.groupby("panel"):
        w = block.pivot(index=SPLIT, columns="model", values="loss")
        sel = block.query("model=='PrefixPair'").set_index(SPLIT).sort_index()
        assert np.array_equal(w.PrefixPair, np.where(sel.replay, w.Always, w.Fresh))
        prob = sel.replay.groupby(level="B").transform("mean")
        w["Randomized"] = prob * w.Always + (1 - prob) * w.Fresh
        for n in (64, 128, 0):
            cur = w if not n else w[w.index.get_level_values("B") == n]
            tasks = cur.groupby(level="task").mean()
            meta = sel.loc[cur.index]
            for other in tasks:
                if other == "PrefixPair":
                    continue
                records.append(
                    {
                        "panel": panel,
                        "B": n,
                        "other": other,
                        "rho": meta.rho.mean(),
                        "replay": meta.replay.mean(),
                        **compare(tasks.PrefixPair, tasks[other]),
                    }
                )
    save(tag + "_parts_effects", pd.DataFrame(records), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["prefix", "further", "third"], default="prefix")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.fit:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for i, b in enumerate(pool.map(prediction, experiments(args.group)), 1):
                rows.extend(b)
                if i % 120 == 0:
                    print("parts", i, flush=True)
        pd.DataFrame(rows).to_csv(
            HERE / (args.group + "_parts.csv.gz"),
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    else:
        analyze(args.group, args.check)
