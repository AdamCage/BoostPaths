"""081. Compare entire-logit reference attributions against the 079 exact oracle."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

from research.explain079.run import ROOT, a, fit, source, SEEDS
from boostpaths.shapley import explain_shapley
import numpy as np
import pandas as pd

OUT = Path("results/081")
TASK = "retinopathy"


def measure(seed):
    with gzip.open(ROOT / "retinopathy.json.gz", "rt") as file:
        oracle = next(r for r in json.load(file) if r["seed"] == seed)
    with gzip.open(ROOT / "runs.jsonl.gz", "rt") as file:
        prior = next(r for r in map(json.loads, file)
                     if r["model"] == "pulse" and r["task"] == TASK and r["seed"] == seed)
    x, y, test, _ = source.data.load_split(TASK, SEEDS[0])
    xq = test[:a.N_TEST]
    design = a.make_design(TASK, x, xq)
    refs = x[design.background]
    m, _ = fit("pulse", x, y, *source.inner_split(x, seed), seed)
    f = m.decision_function(xq)
    np.testing.assert_allclose(f, prior["f"], atol=1e-10, rtol=0)
    explain_shapley(m, xq[:1], background=refs[:1], pairs=2)
    rows = []
    for game, groups in (("exact", None), ("merged", np.r_[0, np.ones(6, int), np.arange(2, 12)])):
        target = np.array(oracle[game]).sum(axis=2)
        settings = [(p, decompose, s) for p in (4, 64) for s in (81011, 81012)
                    for decompose in (True, False)] + [(0, True, 81011)]
        for pairs, decompose, s in settings:
            cpu, wall = time.process_time(), time.perf_counter()
            result = explain_shapley(m, xq, background=refs, groups=groups,
                                     pairs=pairs or 2, exact_until=2 if pairs else 17,
                                     random_state=s, decompose=decompose)
            cpu, wall = time.process_time()-cpu, time.perf_counter()-wall
            if not pairs:
                assert result.exact.all() and not result.standard_error.any()
                np.testing.assert_allclose(result.values, target, atol=1e-10, rtol=0)
            np.testing.assert_allclose(result.base + result.values.sum(axis=1), f, atol=1e-9, rtol=0)
            error = result.values - target
            rows.append(dict(seed=seed, game=game, pairs=pairs, repeat=s,
                             approach="split" if decompose else "direct", cpu=cpu, wall=wall,
                             evaluations=int(result.evaluations.sum()),
                             relative_l1=np.abs(error).sum()/np.abs(target).sum(),
                             top3=a.stability(result.values, target)[0],
                             rmse=np.mean(error**2)**0.5,
                             estimated_rmse=np.mean(result.standard_error**2)**0.5,
                             max_error=np.abs(result.base+result.values.sum(axis=1)-f).max(),
                             values=result.values.tolist(), errors=result.standard_error.tolist()))
    return rows


def summary(rows, build):
    if len(rows) != 36:
        raise ValueError("Incomplete 081 archive")
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("values", "errors")} for r in rows])
    with gzip.open(ROOT / "retinopathy.json.gz", "rt") as file:
        targets = {r["seed"]: r for r in json.load(file)}
    with gzip.open(ROOT / "runs.jsonl.gz", "rt") as file:
        originals = {r["seed"]: r for r in map(json.loads, file)
                     if r["model"] == "pulse" and r["task"] == TASK}
    missing = {(s, g, p, a1, r) for s in SEEDS for g in ("exact", "merged")
               for p in (0, 4, 64) for a1 in ("direct", "split") for r in (81011, 81012)
               if p or (a1 == "split" and r == 81011)}
    for row in rows:
        missing.remove(tuple(row[k] for k in ("seed", "game", "pairs", "approach", "repeat")))
        ref = targets[row["seed"]]
        target = np.array(ref[row["game"]]).sum(axis=2)
        values, se = np.asarray(row["values"]), np.asarray(row["errors"])
        data = originals[row["seed"]]
        delta = np.asarray(data["f"]) - np.mean(data["base"])
        if (values.shape != target.shape or se.shape != target.shape or np.any(se < 0)
                or not np.isfinite(values).all() or not np.isfinite(se).all()):
            raise ValueError("Bad attribution array")
        np.testing.assert_allclose(values.sum(axis=1), delta, atol=1e-9, rtol=0)
        error = values - target
        np.testing.assert_allclose(
            [row[k] for k in ("relative_l1", "top3", "rmse", "estimated_rmse", "max_error")],
            [np.abs(error).sum()/np.abs(target).sum(), a.stability(values, target)[0],
             np.mean(error**2)**0.5, np.mean(se**2)**0.5, np.abs(values.sum(axis=1)-delta).max()],
            atol=1e-12, rtol=0)
        if not row["pairs"]:
            np.testing.assert_allclose(values, target, atol=1e-10, rtol=0)
            assert not se.any()
    if missing:
        raise ValueError("Missing comparisons")
    grouped = table.drop(columns=["seed", "repeat"]).groupby(["game", "pairs", "approach"]).mean()
    for name, frame in (("measurements", table), ("summary", grouped.reset_index())):
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target_file = OUT / (name + ".csv")
        if build:
            target_file.write_bytes(blob)
        elif blob != target_file.read_bytes():
            raise ValueError(f"Summary mismatch {name}")
    print(grouped.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    archive = OUT / "runs.json.gz"
    if args.build:
        with ProcessPoolExecutor(2) as pool:
            rows = [r for part in pool.map(measure, SEEDS) for r in part]
        archive.write_bytes(gzip.compress(json.dumps(rows, sort_keys=True, allow_nan=False).encode(), mtime=0))
    with gzip.open(archive, "rt") as f:
        summary(json.load(f), args.build)
