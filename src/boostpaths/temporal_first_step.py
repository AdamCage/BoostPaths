"""Post hoc 041 sensitivity to the first tree, with the original predictions frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import logit

from . import temporal_core as c, temporal_real as real, temporal_windows as windows
from .temporal_inference import average, minus, read


def trace_window(key):
    source, i = key
    blocks = real.cohorts(source, i)[0]
    train = blocks["train"]
    result = []
    for method, start, model, _, _ in real.models("profiles", blocks, real.seed_for(source, i)):
        v, leaves = c.trace(model, train.X)
        first = model.dump_model(num_iteration=1)["tree_info"][0]["num_leaves"]
        prior = logit(train.y.mean())
        if first == 1:
            np.testing.assert_allclose(v[:, 0], prior, atol=1e-8, rtol=0.)
        curvature = np.square(np.diff(v, axis=1))
        result.append(dict(source=source, window=i, method=method, start=start,
                           leaves=leaves, first_leaves=first, prior_logit=prior,
                           first_mean=v[:, 0].mean(), first_jump=curvature[:, 0].mean(),
                           C=curvature.sum(axis=1).mean(),
                           after_first=curvature[:, 1:].sum(axis=1).mean()))
    return result


def compare(group, attribute, same):
    results, n = [], 0
    for series in group.values():
        diffs = []
        for a, b in combinations(series, 2):
            if (abs(a["train"]-b["train"]) > .006 or abs(a["validation"]-b["validation"]) > .010
                    or a[attribute] == b[attribute] or (same and a["single"] != b["single"])):
                continue
            diffs.append(minus(a, b) if a[attribute] > b[attribute] else minus(b, a))
        if diffs:
            results.append(average(diffs))
            n += len(diffs)
    return dict(pairs=n, profiles=len(results), **average(results))


def analyze(folder):
    keys = ("source", "window", "method", "start")
    traces = read(folder, "first_step.csv", keys)
    metrics = read(folder, "metrics.csv", keys+("period",))
    gaps = read(folder, "gaps.csv", keys+("horizon",))
    contrasts = read(folder, "contrasts.csv", ("source", "window", "horizon", "contrast"))
    if len(traces) != sum(real.SIZES.values())*len(c.PROFILES)*8:
        raise ValueError("Incomplete traces")
    result = []
    for source, n in real.SIZES.items():
        for i in range(n):
            group = {}
            for method in c.PROFILES:
                group[method] = []
                for start in range(8):
                    key = (source, str(i), method, str(start))
                    trace = traces[key]
                    scores = windows.training_metrics(metrics, gaps, key, "far")
                    if trace["C"] != scores["C"] or trace["leaves"] != scores["leaves"]:
                        raise ValueError(f"Different fitted model {key}")
                    np.testing.assert_allclose(trace["first_jump"] + trace["after_first"],
                                               trace["C"], atol=1e-12, rtol=0.)
                    group[method].append(dict(**scores, after_first=trace["after_first"],
                                              single=int(trace["first_leaves"] == 1)))
            for attr in ("C", "after_first"):
                for same in (False, True):
                    diff = compare(group, attr, same)
                    if attr == "C" and not same:
                        main = contrasts[source, str(i), "far", "C"]
                        for k in ("pairs", "profiles", "spread", "absolute"):
                            if diff[k] != main[k]:
                                raise ValueError(f"Different main contrast {k}")
                    result.append(dict(source=source, window=i, attribute=attr, same_type=int(same),
                                       **{k: diff[k] for k in ("pairs", "profiles", "spread", "absolute",
                                                               "test", "holdout")}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "refit"))
    parser.add_argument("--out", type=Path, default=Path("results/041"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    folder = args.out
    windows.verify_inputs(folder)
    if args.action != "verify":
        jobs = [(s, i) for s, n in real.SIZES.items() for i in range(n)]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            traces = [r for block in pool.map(trace_window, jobs) for r in block]
        raw = c.csv_bytes(traces)
        if args.action == "run":
            (folder/"first_step.csv").write_bytes(raw)
        if (folder/"first_step.csv").read_bytes() != raw:
            raise ValueError("Refitted traces differ")
    data = analyze(folder)
    if args.action == "run":
        (folder/"sensitivity.csv").write_bytes(c.csv_bytes(data))
    if (folder/"sensitivity.csv").read_bytes() != c.csv_bytes(data):
        raise ValueError("Sensitivity differs")
    for s in real.SIZES:
        for attr in ("C", "after_first"):
            for same in (0, 1):
                g = [r for r in data if (r["source"], r["attribute"], r["same_type"]) == (s, attr, same)]
                print(s, attr, same, sum(r["pairs"] for r in g),
                      *(np.mean([r[k] for r in g]) for k in ("spread", "absolute")))


if __name__ == "__main__":
    main()
