"""Audit 231 from the local archives using only the Python standard library.

The smooth control is paired against the complete fit from 230. For the
other models, check the unchanged boosting paths before projection and the
summaries of the fitted ensemble. Reconstructing new cuts and predictions
from the original observations still requires replay.
"""
from itertools import combinations, product
from math import exp, fsum, isclose, isfinite, log1p, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import RESULTS, archive, close, require, student, table
from research.reuse223 import check as ref
from research.start230 import check as prev
from research.start230.verify import STAMP as PREVIOUS


MODES = ("smooth", "chain", "order", "pure", "joint")
CONTROLS = ("scaled", *ref.LIBS)
RIVALS = (*CONTROLS, "smooth", "pure", "order", "chain")
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")
POSITION = 3


def _references():
    require(_sha(230) == PREVIOUS, "230 protocol changed")
    order, seeds, originals, controls = prev._registry()
    rows = archive(230, 216)
    previous = prev._points(rows, order, seeds, originals, controls)
    prev._summaries(previous, order)
    return order, seeds, rows, {k: v for k, v in previous.items() if k[1] in CONTROLS}


def _record(key, r, smooth):
    if key[2] == "smooth":
        require(r == smooth, (key, "smooth differs from 230"))
    ref.validate(r, key)
    ref._hashes(r, ref.HASHES, key)
    a, b = r["attribution"], smooth["attribution"]
    require(r.keys() == smooth.keys() and a.keys() == b.keys()
            and all(r.get(k) == smooth.get(k) for k in ref.DESIGN)
            and all(a["oracle"][u]["changed"] == b["oracle"][u]["changed"]
                    for u in ("groups", "columns"))
            and r["geometry"] is None and 0 <= r["shift"] < float("inf")
            and all(0 <= z < float("inf") for z in r["path_losses"]), (key, "schema or inputs"))
    # Blending weights and the subsequent correction depend on all paths.
    # Only the pre-projection statistics are locked on the five shared paths.
    require(all(len(r[k]) == 6 and all(r[k][i] == smooth[k][i] for i in (0, 1, 2, 4, 5))
                for k in ref.PATH) and all(0 <= w <= 1 for w in r["weights"])
            and all(type(n) is type(end) is type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "other paths, patience or alignment"))
    close(fsum(r["weights"]), 1.)


def _registry():
    cfg = _protocol(231)
    order, seeds, originals, controls = _references()
    design = dict(order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
                  position=POSITION, depth=6, ridge=3., power=.5, rate=.16, prior=.65)
    require(cfg == dict(**design, files=cfg["files"]), "231 panels, settings or controls")
    return order, seeds, originals, controls


def _phase(key, stage, info, n):
    require(set(info) == {"n", "bits", "proposals", "splits", "pairs", "root",
                          "root_pair", "evidence", "mapped"}, (key, stage, "trace schema"))
    bits, count, mapped = info["bits"], info["proposals"], info["mapped"]
    require(all(type(v) is int for v in (info["n"], bits, count, mapped))
            and info["n"] == n and 0 <= bits <= 6*n and 0 <= count <= bits//2
            and (key[2] == "joint" or count == 0) and 0 <= mapped <= min(n, bits//2),
            (key, stage, "depth, proposals or coordinate maps"))
    splits, pairs, root, pair, evidence = (info[k] for k in
                                            ("splits", "pairs", "root", "root_pair", "evidence"))
    require(all(type(x) in (float, int) and isfinite(x) for x in (splits, pairs, root, pair, evidence)),
            (key, stage, "nonfinite trace"))
    tol = 1e-10*n
    require(0 <= root <= min(n, bits)+tol and 0 <= pair <= min(pairs, root)+tol
            and 0 <= pairs <= splits+tol and root-pair <= splits-pairs+tol
            and (key[2] in ("pure", "joint") or pairs == pair == 0.),
            (key, stage, "split or pair probabilities"))
    # In a sampled tree each binary split adds one leaf, each four-way
    # split adds three. There are at most 64 leaves if the root splits
    # and otherwise one. Also 2^d-1 <= 63*d/6 for d in 0..6.
    require(splits+2*pairs <= 63*min(root, bits/6)+tol, (key, stage, "expected leaf count"))
    # For every feasible root, P(stop) = (1-prior)*exp(-logZ).
    # If there is no split then logZ=0 and P(stop)=1. Jensen on the
    # exponential gives a necessary inequality for the archived totals.
    require(evidence >= n*log1p(-.65)-tol
            and root <= n*(1.-.35*exp(-evidence/n))+tol, (key, stage, "root and log evidence"))
    if not bits:
        require(splits == pairs == root == pair == evidence == 0., (key, stage, "zero depth"))


def _choice(key, r, trace):
    require(set(trace) == {"inner", "full"}, (key, "trace phases"))
    full = trace["full"]
    length = r["rounds"][POSITION]
    _phase(key, "inner", trace["inner"], r["evaluated"][POSITION])
    _phase(key, "full", full, length)
    nodes, mass, below, z = r["gates"][POSITION]
    # At depth d the 2^d fully determined addresses cannot split, and
    # the remaining 3^d - 2^d partial addresses can be visited at most
    # once in a sampled tree. A chain admits at most 2^d - 1 parents.
    bound = 63 if key[2] == "chain" else 3**6-2**6
    require(full["mapped"] == r["aligned"][POSITION] and mass == full["splits"]
            and z == full["evidence"] and int(nodes) == nodes <= bound*min(length, full["bits"]/6)+1e-8
            and int(below) == below and .5*(nodes-below)-1e-8 <= mass <= nodes-.5*below+1e-8,
            (key, "gate statistics, evidence or aligned count"))
    return dict(task=key[0], seed=key[1], model=key[2], rounds=length,
                weight=r["weights"][POSITION], path_loss=r["path_losses"][POSITION], **full)


def _coupling(key, records, histories):
    # Pair proposals use a separate RNG. Where none replace the sequential
    # thresholds, joint must agree with pure for the entire corresponding fit.
    a, b = histories["joint"], histories["pure"]
    joint, pure = records["joint"], records["pure"]
    if not a["inner"]["proposals"]:
        require(a["inner"] == b["inner"] and joint["curves_hash"] == pure["curves_hash"],
                (key, "changed search despite no accepted joint proposal"))
    if not a["full"]["proposals"] and a["full"]["n"] == b["full"]["n"]:
        require(a["full"] == b["full"] and joint["gates"] == pure["gates"],
                (key, "changed refit despite no accepted joint proposal"))
        if joint["curves_hash"] == pure["curves_hash"]:
            normalized = dict(joint, model="pure", attribution=dict(joint["attribution"], method="pure"))
            require(normalized == pure, (key, "changed outputs for identical paths"))


def _points(rows, order, seeds, originals, controls):
    points, records, choices = dict(controls), {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and set(row["records"]) == set(row["traces"]) == set(MODES)
                and row["traces"]["smooth"] is None, (key, "231 grid or control trace"))
        for mode in MODES:
            job = t, s, mode
            r = row["records"][mode]
            _record(job, r, src["records"]["smooth"])
            records[job] = r
            if mode != "smooth":
                choices.append(_choice(job, r, row["traces"][mode]))
        for a, b in combinations(MODES, 2):
            prev._paired((*key, a, b), records[t, s, a], records[t, s, b])
        _coupling(key, row["records"], row["traces"])
    require(len(records) == 1080 and len(choices) == 864, "231 fit coverage")
    _table(231, "choices", "task seed model", choices)
    for panel, tasks in order.items():
        for t in tasks:
            for mode in MODES:
                points[t, mode] = ref._point([records[t, s, mode] for s in seeds[t]], mode, panel)
    require(len(points) == 972, "231 task grid")
    _table(231, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 8)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, rival in product(METRICS, RIVALS):
            d = [points[t, "joint"][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 27 and len(effects) == 144, "231 summary grid")
    _table(231, "means", "panel model", means)
    primary = effects["all", "logloss", "scaled"]
    for row in table(231, "effects", len(effects)):
        key = row["panel"], row["metric"], row["rival"]
        require(key in effects, (key, "duplicate or unexpected comparison"))
        expected = effects.pop(key)
        require(row.keys() == expected.keys(), (key, "contrast columns"))
        for k, v in expected.items():
            if type(v) is float:
                # The CSVs have twelve significant digits. Allow for distinct
                # implementations of the t quantiles and cancellation near zero.
                prefix = "adj" if k.startswith("adj") else ""
                width = expected[prefix+"high"]-expected[prefix+"low"] if k != "delta" else 0.
                ok = isclose(float(row[k]), v, abs_tol=1e-10*width+2e-15, rel_tol=8e-12)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "231 missing contrasts")
    return primary


def _libraries(seeds, originals, controls):
    # The published comparisons consume controls at CSV precision.
    # Recover unrounded library scores independently for the second
    # (explanation) family, including both signed top-three lists.
    baseline = {(row["task"], row["seed"]): row["records"]["smooth"] for row in originals}
    records = {}
    for tag, size in ((182, 250), (183, 1020), (194, 240), (203, 50)):
        rows = archive(tag, size)
        if tag == 203:
            data = (row["records"]["fixed_"+m] for row in rows for m in ref.LIBS)
        else:
            data = (r for r in rows if r["model"] in ref.LIBS and r.get("outer", 143011) == 143011)
        for r in data:
            t, s, m = key = r["task"], r["seed"], r["model"]
            require(key not in records and (t, s) in baseline, (tag, key, "control identity"))
            ref.validate(r, key)
            ref._hashes(r, ref.HASHES, key)
            target = baseline[t, s]
            require(all(r.get(k) == target.get(k) for k in ref.DESIGN if k != "cutoff"),
                    (tag, key, "unpaired library control"))
            records[key] = r
    require(len(records) == 648, "231 original library fits")
    raw = {}
    for t, m in product(seeds, ref.LIBS):
        row = controls[t, m]
        values = ref._point([records[t, s, m] for s in seeds[t]], m, row["panel"])
        require(all(isclose(row[k], values[k], rel_tol=8e-12, abs_tol=1e-15) for k in METRICS),
                (t, m, "231 rounded vs original library scores"))
        raw[t, m] = values
    return raw


def _bounds(points, tasks):
    require(len(tasks) == len(set(tasks)) == 108, "231 explanation panel")
    harm = {"fraction90": 1., "top3": -1., "mask_win": -1.}
    factor = student(len(tasks)-1, 1.-.025/9)/sqrt(len(tasks))
    out = {}
    for metric, rival in product(harm, ref.LIBS):
        d = [harm[metric]*(points[t, "joint"][metric]-points[t, rival][metric]) for t in tasks]
        middle, half = mean(d), factor*stdev(d)
        out[metric, rival] = dict(metric=metric, rival=rival, n=len(d), harm=middle, low=middle-half,
                                  high=middle+half, margin=.03, passes=int(middle+half < .03))
    return out


def _explanations(points, seeds, originals, controls):
    scores = dict(points)
    scores.update(_libraries(seeds, originals, controls))
    exact = _bounds(scores, seeds)
    published = {(r["task"], r["model"]): {k: float(r[k]) for k in METRICS}
                 for r in table(231, "tasks", 972)}
    rounded = _bounds(published, seeds)
    for k, row in exact.items():
        require(row["passes"] == rounded[k]["passes"]
                and all(abs(row[v]-rounded[k][v]) <= 2e-12 for v in ("harm", "low", "high")),
                (k, "231 rounding sensitivity"))
        print(f'231 {k[0]} vs {k[1]} harm {row["harm"]:+.9g} [{row["low"]:+.9g}, {row["high"]:+.9g}]')
    if (RESULTS/"231/explanations.csv").is_file():
        _table(231, "explanations", "metric rival", list(rounded.values()))
    print("231 upper bounds below .03 on unrounded pairs", sum(v["passes"] for v in exact.values()),
          "of 9, maximum", max(v["high"] for v in exact.values()))


def check_runs():
    """Compare every job with the 230 journal and recalculate all four CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(231, 216), order, seeds, originals, controls)
    result = _summaries(points, order)
    _explanations(points, seeds, originals, controls)
    print("231 verified 216 smooth replicas, 864 choices, 972 task rows, "
          "27 means and 144 paired comparisons with both intervals.")
    print(f'Joint minus scaled across {result["n"]} tasks, log loss {result["delta"]:+.9g} '
          f'[{result["low"]:+.9g}, {result["high"]:+.9g}], '
          f'adjusted [{result["adjlow"]:+.9g}, {result["adjhigh"]:+.9g}]. '
          f'Lower on {result["less"]}, higher on {result["more"]}.')


if __name__ == "__main__":
    check_runs()
