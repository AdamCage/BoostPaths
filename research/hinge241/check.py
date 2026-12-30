"""Audit 241 with the standard library, including the two archived controls.

The journal stores aggregate counts, scores and charges. Recovering a unique
sequence of thresholds or proving each argmax requires the separate replay.
"""
from itertools import combinations, product
from math import isclose, isfinite, log, log1p, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _sha
from research.confirm143.check_scale import _protocol, _table
from research.cube240 import check as cube
from research.cube240.verify import STAMP as PREVIOUS
from research.joint115.verify import archive, require, student, table
from research.refit238 import check as prev
from research.shift239 import check as block
from research.start230.check import _paired


RECIPES = {"replica": (0, .16, False), "wide": (0, .16, True), "slow": (0, .10, True),
           "free": (1, .10, True), "hinge": (2, .10, True)}
PAIRING = {"axis": ("route", "axis"), "lattice": ("route", "shrink"),
           **{k: (k, "axis") for k in RECIPES}, "duet": ("hinge", "shrink")}
MODES = tuple(PAIRING)
PAIRS = (*(("hinge", m) for m in (*MODES[:6], *LIBS)),
         ("wide", "replica"), ("slow", "wide"), ("free", "slow"), ("duet", "hinge"))
METRICS = ("logloss", "brier", "auc", "fraction90", "top3", "mask_win")
EXTERNAL = ("logloss", "brier", "auc", "fraction90", "half_top3", "mask_win")
EXTRA = ("pairs", "moved", "distance", "surplus", "cost", "roots", "width")
SLOTS = {"route": 1, "lattice": 3}


def _registry():
    cfg = _protocol(241)
    require(_sha(240) == PREVIOUS, "241 changed parent registration")
    files = {"research/hinge241/run.py", "research/hinge241/plan.md",
             "results/240/manifest.json", "results/240/protocol.json", "results/240/runs.jsonl",
             "results/240/tasks.csv", "results/239/tasks.csv", "research/cube240/run.py"}
    files.update("src/boostpaths/hinge_paths/" + k + ".py" for k in ("__init__", "model", "kernel", "pack"))
    panels, seeds, originals = cube._registry()
    order = {k: panels[k] for k in ("develop", "transfer")}
    cohorts = {k: sorted(panels[k]) for k in ("large", "cap", "rest")}
    require(cfg["files"].keys() == files and cfg == dict(
        order=order, shift=list(block.TASKS), cap=768, modes=list(MODES), controls=list(LIBS),
        positions=SLOTS, cohorts=cohorts, pairing={k: list(v) for k, v in PAIRING.items()},
        recipes={k: list(v) for k, v in RECIPES.items()}, pairs=list(map(list, PAIRS)),
        files=cfg["files"]), "241 design, methods or sources")
    rows = archive(240, 233)
    points = cube._points(rows, panels, seeds, originals)
    cube._summaries(points, panels)
    metadata = {(r["task"], r["seed"]): r["meta"] for r in originals[:17]}
    return panels, seeds, rows, metadata


def _charge(b, d):
    return log(4*b)-2*(d-1)*log1p(-1/sqrt(b))


# For a fixed number of cut positions b the fee is affine in displacement.
# Every (average distance, average fee) is therefore in the convex hull of
# these endpoints. Supporting lines bound the total even when b is unknown.
_ENDPOINTS = [(d, _charge(b, d)) for b in range(2, 96) for d in (1, b-1)]


def _limits(sign):
    hull = []
    for d, fee in sorted((d, sign*fee) for d, fee in _ENDPOINTS):
        if hull and hull[-1][0] == d:
            continue
        while len(hull) >= 2:
            (x, a), (y, b) = hull[-2:]
            if (b-a)*(d-y) < (fee-b)*(y-x):
                break
            hull.pop()
        hull.append((d, fee))
    for (x, a), (y, b) in zip(hull, hull[1:]):
        yield sign, x, a, (b-a)/(y-x)


_LIMITS = (*_limits(1), *_limits(-1))


def _diagnostics(key, stage, recipe, r, tally):
    mode, rate, wide = RECIPES[recipe]
    where = (*key, stage)
    n = tally["n"]
    pairs, moved, distance, surplus, cost, roots, width = (tally[k] for k in EXTRA)
    require(all(type(v) is int and v >= 0 for v in (pairs, moved, distance, roots, width)) and
            all(type(v) is float and isfinite(v) and v >= 0 for v in (surplus, cost)),
            (where, "conditional counters"))
    require(width <= min(r["features"], 64 if wide else 24) and moved <= pairs <= 3*n
            and roots <= min(moved, n) and 3*(moved-roots) <= 2*pairs
            and moved <= distance <= 94*moved and (width or not pairs)
            and (not moved or (mode and width >= 2)), (where, "width, pairs, roots or shifts"))
    # Each successful test adds at least one nonempty child. For k complete
    # pairs (0..3), at most 2, 8, 32, 64 addresses can be occupied.
    occupied = tally["occupied"]
    require(n+2*pairs <= occupied and 3*occupied <= 6*n+62*pairs and
            (width >= 2 or occupied <= (1+6*width)*n) and
            (stage != "full" or r["aligned"][1] <= min(pairs, n)),
            (where, "occupied addresses or mapped trees"))
    rows = r["retained"] - (r["n_valid"] if stage == "inner" else 0)
    proposals = min(rows//2, 24576)
    # |g| <= 1 on every proposal. With ridge 3 the sum of child
    # scores cannot exceed proposals^2/3 for any one paired split.
    require(tally["saved"] <= 8*rate*n*rows+1.e-8*n and
            surplus+cost <= moved*(proposals**2/3+1.e-7),
            (where, "conditional gain or logistic descent"))
    if mode != 2 or not moved:
        require(cost == 0., (where, "charged an unpenalized split"))
    else:
        tol = 1.e-7*moved
        require(all(sign*cost+tol >= moved*base+slope*(distance-moved*x)
                    for sign, x, base, slope in _LIMITS), (where, "aggregate displacement cost"))
        if moved == 1:
            require(any(abs(cost-_charge(b, distance)) <= tol for b in range(distance+1, 96)),
                    (where, "single displacement cost"))


def _choice(key, path, recipe, r, stages):
    t, s, m = key
    new = recipe in RECIPES
    # Reuse the lattice bounds from 238. New paths live at position 1,
    # but have 64 leaves and at most 665 nonterminal states, just like
    # position 3. Expose that position only to the 238 verifier.
    if new:
        view = dict(r)
        for k in ("rounds", "evaluated", "aligned", "weights", "gates"):
            view[k] = list(r[k])
            view[k][3] = r[k][1]
    else:
        view = r
    family = "lattice" if new else path
    prev._gate(key, view, SLOTS[family])
    underlying = "shrink" if new or recipe == "shrink" else "axis"
    require(stages.keys() == set(prev.PHASES), (key, path, "trace phases"))
    for stage in prev.PHASES:
        z = stages[stage]
        require(z.keys() == set(cube.BASE + (EXTRA if new else ())), (key, path, stage, "trace fields"))
        result = prev._phase((t, s, underlying), family, stage, view, {k: z[k] for k in cube.BASE})
        if new:
            _diagnostics(key, stage, recipe, r, z)
        yield dict(result, model=m, path=path, **{k: z.get(k, 0) for k in EXTRA})


def _same(key, records, a, b, slots):
    require(all(records[a][k][i] == records[b][k][i] for k in cube.PATH for i in slots),
            (key, a, b, "different shared paths"))


def _coupling(key, records, traces):
    # Compare pre-projection paths, not their final weights. The combined
    # ensemble is reweighted and projected again for each pairing.
    donors = {}
    for m, slots in PAIRING.items():
        _same(key, records, m, "axis", (0, 2, 4, 5))
        for (path, i), name in zip(SLOTS.items(), slots, strict=True):
            owner = donors.setdefault(name, m)
            _same(key, records, m, owner, (i,))
            require(traces[m][path] == traces[owner][path], (key, m, name, "shared trace"))
    for a, b in combinations(MODES, 2):
        _paired((*key, a, b), records[a], records[b])

    def phase(m, stage):
        return traces[m]["route"][stage]

    for stage in prev.PHASES:
        # Even with more than 64 active features the replica cap is 24.
        w = phase("wide", stage)["width"]
        expected = min(24, max(min(w, 6), (17*w+19)//20))
        require(phase("replica", stage)["width"] == expected and
                all(phase(m, stage)["width"] == w for m in ("slow", "free", "hinge")),
                (key, stage, "active feature pool"))
    require(phase("wide", "inner")["width"] <= phase("wide", "full")["width"],
            (key, "fewer active fields on the full sample"))

    # Where the two feature budgets coincide, the seeds, rows, ordering
    # and rate agree. If the two fits also have the same refit horizon,
    # their full traces must match. A width may differ only after refit.
    equal = {}
    for stage in prev.PHASES:
        a, b = phase("replica", stage), phase("wide", stage)
        equal[stage] = a["width"] == b["width"] and (stage == "inner" or a["n"] == b["n"])
        if equal[stage]:
            require(a == b, (key, stage, "different traces despite equal pools"))
            x, y = records["replica"], records["wide"]
            if stage == "inner":
                require(x["curves_hash"] == y["curves_hash"], (key, "different equal-width validation"))
            else:
                require(x["gates"][1] == y["gates"][1] and x["aligned"][1] == y["aligned"][1],
                        (key, "different equal-width refit"))
    if all(equal.values()):
        a, b = records["replica"], records["wide"]
        require(dict(a, model="wide", attribution=dict(a["attribution"], method="wide")) == b,
                (key, "equal-width model outputs"))


def _job(row, src, meta):
    t, s = key = src["task"], src["seed"]
    require(row.keys() == {"task", "seed", "records", "traces", "cpu"} and
            (row["task"], row["seed"]) == key and
            row["records"].keys() == row["traces"].keys() == set(MODES) and
            row["cpu"].keys() == {"route", "axis", "shrink", *RECIPES} and
            all(type(v) is float and 0 <= v < float("inf") for v in row["cpu"].values()),
            (key, "241 job order, modes or component timings"))
    records, traces = row["records"], row["traces"]
    for m in ("axis", "lattice"):
        require(records[m] == src["records"][m] and traces[m] == src["traces"][m],
                (key, m, "240 replica"))
    choices = []
    for m in MODES:
        job = t, s, m
        r, trace = records[m], traces[m]
        if meta is not None:
            seconds = sum(row["cpu"][piece] for piece in PAIRING[m])
            r = cube._external(job, r, trace, meta, seconds, records["axis"])
        else:
            prev._record(job, r, records["axis"])
        require(trace.keys() == SLOTS.keys(), (job, "trace paths"))
        for path, recipe in zip(SLOTS, PAIRING[m], strict=True):
            choices.extend(_choice(job, path, recipe, r, trace[path]))
    _coupling(key, records, traces)
    return choices


def _shift(records):
    # The 17 blocks form three separate sources. Use the same within-fit
    # split-half game as 239 and weight blocks equally within each source.
    points = {}
    for t, m in product(block.TASKS, MODES):
        trial = []
        for i in range(len(block.BLOCKS[t])):
            r = records[t, block.START+i, m]
            e = r["attribution"]
            trial.append(dict(logloss=r["logloss"], brier=r["brier"], auc=r["auc"],
                              fraction90=e["size_sum"]/(32*e["groups"]),
                              half_top3=e["half_hits"]/96, mask_win=e["mask_points"]/4096))
        points[t, m] = dict(task=t, model=m, **{k: mean(v[k] for v in trial) for k in EXTERNAL})
    for row in table(239, "tasks", 30):
        t, m = row["task"], row["model"]
        if row["phase"] == "tuned" and m in LIBS:
            points[t, m] = dict(task=t, model=m, **{k: float(row[k]) for k in EXTERNAL})
    require(points.keys() == set(product(block.TASKS, (*LIBS, *MODES))), "241 external tasks")
    _table(241, "shift", "task model", list(points.values()))


def _points(rows, panels, seeds, sources, metadata):
    records, choices = {}, []
    for i, (row, src) in enumerate(zip(rows, sources, strict=True)):
        t, s = row["task"], row["seed"]
        require((t in block.TASKS) == (i < 17), (t, s, "241 domain order"))
        choices.extend(_job(row, src, metadata[t, s] if i < 17 else None))
        for m in MODES:
            records[t, s, m] = row["records"][m]
    require(len(records) == 1864 and len(choices) == 7456, "241 job or phase count")
    _table(241, "choices", "task seed model path phase", choices)
    _shift(records)
    # Match the precision actually used by the runner after the source
    # CSVs have been checked against their respective journals.
    points = {}
    for row in table(240, "tasks", 864):
        t, m = row["task"], row["model"]
        if m in LIBS:
            points[t, m] = dict(task=t, model=m, panel=row["panel"],
                                **{k: float(row[k]) for k in METRICS})
    for panel in ("develop", "transfer"):
        for t, m in product(panels[panel], MODES):
            points[t, m] = prev.ref._point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 1188 and points.keys() == set(product(seeds, (*LIBS, *MODES))),
            "241 108-task panel")
    _table(241, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in order.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, len(PAIRS))]
        for model in (*LIBS, *MODES):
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
    require(len(means) == 66 and len(effects) == 468, "241 summary grid")
    _table(241, "means", "panel model", means)
    primary = [effects["all", "logloss", model, rival] for model, rival in PAIRS]
    for row in table(241, "effects", len(effects)):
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
    require(not effects, "241 missing contrasts")
    return primary


def check_runs():
    """Verify 233 jobs, including the 17 external blocks, and all five CSVs."""
    panels, seeds, sources, metadata = _registry()
    points = _points(archive(241, 233), panels, seeds, sources, metadata)
    results = _summaries(points, panels)
    print("241 verified 233 jobs, 466 replicas, 7456 phase rows, 1188 task rows, "
          "66 means, 468 contrasts and 33 external source scores.")
    for r in results:
        print(f'{r["model"]} minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
