"""Audit 237 from the archived journals under Python -BS.

The archived traces permit checks on support, proposal counts, integrated
split probabilities and path equality. Regenerating the actual thresholds,
pair confirmations, curves and prediction hashes requires the replay.
"""
from itertools import combinations, product
from math import ceil, comb, exp, fsum, isclose, isfinite, log1p, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.feasible236 import check as prev
from research.feasible236.verify import STAMP as PREVIOUS
from research.joint115.verify import archive, close, require, student, table
from research.lattice231.check import _phase as _global
from research.reuse223 import check as ref
from research.start230.check import _paired


MODES = ("global", "shared", "axis", "joint")
CONTROLS = ("pure", "multi", "catboost", "lightgbm", "xgboost")
PAIRS = (*(("joint", m) for m in (*MODES[:-1], *CONTROLS)), ("axis", "shared"), ("axis", "pure"))
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")
PHASES = ("inner", "full")
COUNTS = ("n", "tables", "axis", "pair", "constant", "offered", "won", "distinct", "wide", "bits", "mapped")
TOTALS = ("splits", "pairs", "root", "root_pair", "evidence", "continued")


def _references():
    require(_sha(236) == PREVIOUS, "236 registration changed")
    order, seeds, originals, controls = prev._registry()
    rows = archive(236, 216)
    prior = prev._points(rows, order, seeds, originals, controls)
    prev._summaries(prior, order)
    # Use the same published CSV precision as the runner. The original
    # paired fit records from 235 are retained for the path comparisons.
    points = {}
    for row in table(236, "tasks", 864):
        t, m = key = row["task"], row["model"]
        if m in CONTROLS:
            points[key] = dict(task=t, model=m, panel=row["panel"],
                               **{k: float(row[k]) for k in METRICS})
    require(points.keys() == set(product(seeds, CONTROLS)), "237 control grid")
    return order, seeds, originals, points


def _record(key, r, base):
    ref.validate(r, key)
    ref._hashes(r, ref.HASHES, key)
    a, b = r["attribution"], base["attribution"]
    require(r.keys() == base.keys() and a.keys() == b.keys()
            and all(r.get(k) == base.get(k) for k in ref.DESIGN)
            and all(a["oracle"][u]["changed"] == b["oracle"][u]["changed"]
                    for u in ("groups", "columns"))
            and r["geometry"] is None and 0 <= r["shift"] < float("inf")
            and all(0 <= z < float("inf") for z in r["path_losses"]), (key, "schema or inputs"))
    # Before fitting blend weights and projecting, paths 1 through 5
    # must match the pure control, including its original path 3.
    require(all(len(r[k]) == 6 and r[k][1:] == base[k][1:] for k in ref.PATH)
            and all(0 <= w <= 1 for w in r["weights"])
            and all(type(n) is type(end) is type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "other paths, patience or alignment"))
    close(fsum(r["weights"]), 1.)


def _registry():
    cfg = _protocol(237)
    paths = {"research/context237/run.py", "research/context237/plan.md",
             "results/236/manifest.json", "results/236/protocol.json", "results/236/tasks.csv",
             "results/235/runs.jsonl", "research/feasible236/run.py"}
    paths.update("src/boostpaths/context_paths/" + f + ".py" for f in
                 ("__init__", "model", "kernel", "gate", "pack"))
    order, seeds, originals, controls = _references()
    require(cfg["files"].keys() == paths and cfg == dict(
        order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
        position=0, pairs=list(map(list, PAIRS)), files=cfg["files"]), "237 design or sources")
    return order, seeds, originals, controls


def _context(key, t, n, active):
    mode = key[2]
    require(t.keys() == set(COUNTS+TOTALS) and t["n"] == n and
            all(type(t[f]) is int and t[f] >= 0 for f in COUNTS) and
            all(type(t[f]) in (int, float) and isfinite(t[f]) for f in TOTALS),
            (key, "context schema, length or totals"))
    axis, pair, constant = t["axis"], t["pair"], t["constant"]
    distinct, wide, bits = t["distinct"], t["wide"], t["bits"]
    roots = axis+pair
    width = min(24, max(min(6, active), ceil(.85*active)))
    offered = roots*comb(min(8, width), 2) if mode == "joint" else 0
    require(roots+constant == n and t["tables"] == 2*roots+constant
            and t["offered"] == offered and pair <= t["won"] <= min(roots, offered),
            (key, "root types, proposal count or admission"))
    # More than six fields requires different tails and at least five
    # tail tests with a grid root or six with an axis root.
    require(wide <= distinct <= roots and (width > 6 or not wide)
            and distinct+5*wide-min(wide, pair) <= bits <= 10*axis+8*pair
            and t["mapped"] <= min(roots, bits//2)
            and (mode != "shared" or (not distinct and bits%2 == 0)),
            (key, "branch support, depth or coordinate maps"))
    splits, pairs, root, joint, z, cont = (t[k] for k in TOTALS)
    tol = 1e-10*n
    require(0 <= root <= roots+tol and 0 <= joint <= min(root, pair)+tol
            and root-joint <= axis+tol and 0 <= cont <= joint+tol
            and 0 <= pairs <= splits-root+tol and cont <= splits-root+tol,
            (key, "posterior masses or continuation"))
    # A two-way context contributes one split. A nested four-child
    # interaction adds three leaves, the other nested splits add one.
    # An open axis root can add up to 2*(2**5-1) leaves in its tails.
    # A grid root can add up to 2*(2**4-1), only if a tail continues.
    extra = splits-root+2*pairs
    require(extra <= min(62*(root-joint)+30*cont, 31*bits/5)+tol,
            (key, "expected number of additional leaves"))
    if roots:
        # The stopped mass is .35*exp(-logZ) for each nonconstant
        # context. Jensen gives a check without per-round records.
        minimum = roots*log1p(-.65)
        require(z >= minimum-tol and 1.-exp(minimum-z)-tol <= root <= roots*(1.-.35*exp(-z/roots))+tol,
                (key, "root versus log evidence"))
    else:
        require(all(t[f] == 0 for f in TOTALS), (key, "nonzero constant tree statistics"))


def _gate(key, r, t):
    nodes, mass, below, z = r["gates"][0]
    tol = 1e-10*t["n"]
    require(t["mapped"] == r["aligned"][0] and mass == t["splits"] and z == t["evidence"]
            and int(nodes) == nodes and int(below) == below and 0 <= below <= nodes,
            (key, "gate statistics, evidence or maps"))
    if key[2] == "global":
        floor, limit, discount = 0, (3**6-2**6)*t["bits"]/6, 0.
    else:
        # At depth d the 2**d fully specified states cannot split.
        # The remaining 3**d-2**d states each contribute at most one node.
        axis, pair = t["axis"], t["pair"]
        floor = axis+pair
        limit = floor+min(2*(211*axis+65*pair), 211*t["bits"]/5)
        # nodes and below refer to the unweighted subtrees. Their split
        # masses are multiplied by q, losing at most (1-q) times the
        # maximum number of descendant splits in the two subtrees.
        discount = 62*(axis-t["root"]+t["root_pair"]) + 30*(pair-t["root_pair"])
    require(floor <= nodes <= limit+tol
            and .5*(nodes-below)-discount-tol <= mass <= nodes-.5*below+tol,
            (key, "visited states or weighted gate mass"))


def _phase(key, stage, r, t, active):
    task, seed, mode = key
    n = r["evaluated" if stage == "inner" else "rounds"][0]
    if mode == "global":
        _global((task, seed, "pure"), stage, t, n)
    else:
        _context((*key, stage), t, n, active)
    if stage == "full":
        _gate(key, r, t)
    # The joint CSV leaves fields blank when a statistic is unavailable.
    fields = {k: t.get(k) for k in (*COUNTS, *TOTALS, "proposals")}
    return dict(task=task, seed=seed, model=mode, phase=stage, weight=r["weights"][0], **fields)


def _coupling(key, row):
    records, traces = row["records"], row["traces"]
    for a, b in combinations(MODES, 2):
        _paired((*key, a, b), records[a], records[b])
    # Failed proposals may change proposal counts but must preserve
    # the axis path, including every validation prediction and refit.
    joint, axis = records["joint"], records["axis"]
    for phase in PHASES:
        left, right = traces["joint"][phase], traces["axis"][phase]
        if left["pair"]:
            continue
        if phase == "inner":
            require(joint["curves_hash"] == axis["curves_hash"], (key, "changed validation path"))
        elif left["n"] != right["n"]:
            continue
        else:
            require(joint["gates"] == axis["gates"] and joint["aligned"] == axis["aligned"],
                    (key, "changed refit"))
        require(all(left[k] == right[k] for k in left.keys()-{"offered", "won"}),
                (key, phase, "different growth despite no pair admission"))
    if not any(traces["joint"][phase]["pair"] for phase in PHASES):
        canonical = dict(joint, model="axis", attribution=dict(joint["attribution"], method="axis"))
        require(canonical == axis, (key, "different outputs despite no pair admission"))


def _points(rows, order, seeds, originals, controls):
    records, choices = {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and row["records"].keys() == row["traces"].keys() == set(MODES), (key, "237 grid"))
        base = src["records"]["pure"]
        for mode in MODES:
            job = t, s, mode
            r, trace = row["records"][mode], row["traces"][mode]
            _record(job, r, base)
            records[job] = r
            require(trace.keys() == set(PHASES), (job, "trace phases"))
            for phase in PHASES:
                # The 235 screen reported every active column on this panel.
                active = src["traces"]["conditional"][phase]["screen"]["width"]
                choices.append(_phase(job, phase, r, trace[phase], active))
        _coupling(key, row)
    require(len(records) == 864 and len(choices) == 1728, "237 fit coverage")
    _table(237, "choices", "task seed model phase", choices)
    points = dict(controls)
    for panel, tasks in order.items():
        for t, m in product(tasks, MODES):
            points[t, m] = ref._point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 972 and points.keys() == set(product(seeds, (*CONTROLS, *MODES))),
            "237 task grid")
    _table(237, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 10)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, (model, rival) in product(METRICS, PAIRS):
            d = [points[t, model][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, model, rival] = dict(
                panel=panel, metric=metric, model=model, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 27 and len(effects) == 180, "237 summary grid")
    _table(237, "means", "panel model", means)
    primary = [effects["all", "logloss", model, rival] for model, rival in PAIRS]
    for row in table(237, "effects", len(effects)):
        key = row["panel"], row["metric"], row["model"], row["rival"]
        require(key in effects, (key, "duplicate or unexpected comparison"))
        expected = effects.pop(key)
        require(row.keys() == expected.keys(), (key, "contrast columns"))
        for k, v in expected.items():
            if type(v) is float:
                # Account for CSV rounding, distinct t quantile implementations
                # and cancellation when differences are close to zero.
                prefix = "adj" if k.startswith("adj") else ""
                width = expected[prefix+"high"]-expected[prefix+"low"] if k != "delta" else 0.
                ok = isclose(float(row[k]), v, abs_tol=1e-10*width+2e-15, rel_tol=8e-12)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "237 missing contrasts")
    return primary


def check_runs():
    """Verify all 216 paired jobs and all four real-data CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(237, 216), order, seeds, originals, controls)
    results = _summaries(points, order)
    print("237 verified 216 jobs, 1728 phases, 972 task rows, "
          "27 means and 180 paired comparisons.")
    for r in results:
        print(f'{r["model"]} minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
