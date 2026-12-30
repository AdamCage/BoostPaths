"""Audit 238 and its historical controls using only Python's standard library.

The records permit independent checks on the retrospective strata, path
identity, update diagnostics and all summaries. Reconstructing the selected
partitions and the numerical predictions from observations requires replay.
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
from research.context237 import check as prev
from research.context237.verify import STAMP as PREVIOUS
from research.joint115.verify import archive, close, require, student, table
from research.reuse223 import check as ref
from research.start230.check import _paired


MODES = ("axis", "faster", "once", "triple", "shrink")
CONTROLS = ("pure", "catboost", "lightgbm", "xgboost")
PAIRS = (*(("shrink", m) for m in (*MODES[:-1], *CONTROLS)),
         ("triple", "once"), ("triple", "axis"), ("faster", "axis"))
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")
PHASES = ("inner", "full")
SLOTS = {"route": 1, "lattice": 3}
REFINED = MODES[2:]


def _panels(order, originals):
    # Use the outer training size and the *evaluated* lengths from pure
    # in 235. The chosen lengths, current fits and test scores play no role.
    tasks = order["develop"]+order["transfer"]
    totals = {t: [] for t in tasks}
    sizes = {}
    for row in originals:
        t = row["task"]
        r = row["records"]["pure"]
        require(sizes.setdefault(t, r["n_train"]) == r["n_train"], (t, "training size changed"))
        totals[t].append(fsum(w for w, length in zip(r["weights"], r["evaluated"], strict=True)
                              if length == 768))
    require(all(len(values) == 2 for values in totals.values()), "238 historical seed count")
    large = [t for t in tasks if sizes[t] >= 10000]
    cap = [t for t in large if mean(totals[t]) > .5]
    rest = [t for t in large if t not in cap]
    require((len(tasks), len(large), len(cap), len(rest)) == (108, 23, 7, 16), "238 historical strata")
    return dict(**order, all=tasks, large=large, cap=cap, rest=rest)


def _references():
    require(_sha(237) == PREVIOUS, "237 registration changed")
    order, seeds, originals, controls = prev._registry()
    rows = archive(237, 216)
    prior = prev._points(rows, order, seeds, originals, controls)
    prev._summaries(prior, order)
    # The runner reads the controls from the published CSV. Use its
    # precision after checking those values against the source journals.
    points = {}
    for row in table(237, "tasks", 972):
        t, m = key = row["task"], row["model"]
        if m in CONTROLS:
            points[key] = dict(task=t, model=m, panel=row["panel"],
                               **{k: float(row[k]) for k in METRICS})
    require(points.keys() == set(product(seeds, CONTROLS)), "238 control grid")
    return _panels(order, originals), seeds, rows, points


def _record(key, r, base):
    if key[2] == "axis":
        require(r == base, (key, "axis record differs from 237"))
    ref.validate(r, key)
    ref._hashes(r, ref.HASHES, key)
    a, b = r["attribution"], base["attribution"]
    require(r.keys() == base.keys() and a.keys() == b.keys()
            and all(r.get(k) == base.get(k) for k in ref.DESIGN)
            and all(a["oracle"][u]["changed"] == b["oracle"][u]["changed"]
                    for u in ("groups", "columns"))
            and r["geometry"] is None and 0 <= r["shift"] < float("inf")
            and all(0 <= z < float("inf") for z in r["path_losses"]), (key, "schema or inputs"))
    # Blending weights and the subsequent projection can change on all
    # paths. The original pre-projection statistics are locked on four.
    require(all(len(r[k]) == 6 and all(r[k][i] == base[k][i] for i in (0, 2, 4, 5))
                for k in ref.PATH) and all(0 <= w <= 1 for w in r["weights"])
            and all(type(n) is type(end) is type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "other paths, patience or alignment"))
    close(fsum(r["weights"]), 1.)


def _registry():
    cfg = _protocol(238)
    paths = {"research/refit238/run.py", "research/refit238/plan.md",
             "results/237/manifest.json", "results/237/protocol.json", "results/237/tasks.csv",
             "results/237/runs.jsonl", "results/235/runs.jsonl", "research/context237/run.py"}
    paths.update("src/boostpaths/refit_paths/" + f + ".py" for f in ("__init__", "model", "kernel"))
    panels, seeds, originals, controls = _references()
    order = {k: panels[k] for k in ("develop", "transfer")}
    cohorts = {k: sorted(panels[k]) for k in ("large", "cap", "rest")}
    require(cfg["files"].keys() == paths and cfg == dict(
        order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
        positions=SLOTS, ridge=4., cohorts=cohorts, pairs=list(map(list, PAIRS)),
        files=cfg["files"]), "238 design, cohorts or sources")
    return panels, seeds, originals, controls


def _gate(key, r, index):
    n = r["rounds"][index]
    nodes, mass, below, z = r["gates"][index]
    # At most 1+4+16+64 parents in a four-level route table, or
    # 3**6-2**6 subcubes that admit a split in a six-bit lattice.
    parents, prior = (85, .5) if index == 1 else (665, .65)
    tol = 1e-10*n
    require(int(nodes) == nodes <= parents*n and int(below) == below <= nodes
            and .5*(nodes-below)-tol <= mass <= nodes-.5*below+tol
            and z >= n*log1p(-prior)-tol and (nodes or z == 0.)
            and (index != 1 or r["aligned"][index] <= (n+3)//4),
            (key, index, "gate statistics, evidence or alignment"))


def _phase(key, path, stage, r, tally):
    t, s, m = key
    index = SLOTS[path]
    where = (*key, path, stage)
    n = r["evaluated" if stage == "inner" else "rounds"][index]
    rows = r["retained"]-(r["n_valid"] if stage == "inner" else 0)
    counts, totals = ("n", "occupied", "accepted"), ("mass", "gain", "saved", "bound")
    require(tally.keys() == set(counts+totals) and tally["n"] == n
            and all(type(tally[k]) is int and tally[k] >= 0 for k in counts)
            and all(type(tally[k]) is float and isfinite(tally[k]) for k in totals),
            (where, "trace schema or phase length"))
    occupied, accepted = tally["occupied"], tally["accepted"]
    mass, gain, saved, bound = (tally[k] for k in totals)
    if m in ("axis", "faster"):
        require(occupied == accepted == mass == gain == saved == bound == 0,
                (where, "refinement statistics in an unrefined path"))
    else:
        leaves, rate = (256, .24) if index == 1 else (64, .16)
        tol = 1e-8*n
        require(n <= occupied <= min(rows, leaves)*n and accepted <= occupied
                and 0 <= mass <= occupied and (m == "shrink" or mass == occupied)
                and gain >= -tol and bound >= 0
                and (saved > 1e-12*accepted if accepted else saved == 0),
                (where, "address counts, retention or descent"))
        # Logistic loss is 1-Lipschitz. Before scaling, both the anchor
        # and its refinement lie in [-4, 4]. In a cell of size b the
        # regularized derivative has magnitude at most b+4*8.
        require(gain <= 8*n*rows+tol and saved <= 8*rate*n*rows+tol
                and bound <= (n*rows*(rows+64)+1024*occupied)/8+tol,
                (where, "impossible loss improvement or gradient bound"))
        if m == "shrink":
            # A safeguarded step has nonnegative penalized improvement.
            # The curvature in one cell is at most b/4. Jensen gives
            # bounds for the sum of sigmoid(gain-log1p(info/4)/2).
            average = n*rows/occupied
            lower = occupied/(1+sqrt(1+average/16))
            upper = occupied/(1+exp(-max(0., gain)/occupied))
            require(lower-tol <= mass <= upper+tol, (where, "adaptive weight bounds"))
    return dict(task=t, seed=s, model=m, path=path, phase=stage, weight=r["weights"][index], **tally)


def _coupling(key, row):
    records, traces = row["records"], row["traces"]
    for a, b in combinations(MODES, 2):
        left, right = records[a], records[b]
        _paired((*key, a, b), left, right)
        same_inner = same_full = True
        for path, index in SLOTS.items():
            first, second = traces[a][path], traces[b][path]
            l, r = first["full"], second["full"]
            if l["n"] == r["n"] == 1:
                # The first tree is chosen before any update. On this
                # horizon triple and shrink also share every Newton step.
                require(all(left[k][index] == right[k][index] for k in ("gates", "aligned")),
                        (key, a, b, path, "different first structures"))
                if a in REFINED and b in REFINED:
                    require(l["occupied"] == r["occupied"], (key, a, b, path, "first addresses"))
                    if a == "triple" and b == "shrink":
                        require(l["gain"] == r["gain"] and l["bound"] == r["bound"],
                                (key, path, "different pre-shrink statistics"))
                    elif a == "once":
                        require(l["gain"] <= r["gain"]+1e-8, (key, path, "increased objective"))
            if "faster" in (a, b):
                continue
            # A rejected correction leaves the original leaf bits unchanged.
            # Compare at equal horizons only, since the validation path can
            # lead to a different full refit length.
            if (first["inner"]["accepted"] == second["inner"]["accepted"] == 0
                    and first["inner"]["n"] == second["inner"]["n"]):
                require((a == "axis" or first["inner"]["occupied"] == second["inner"]["occupied"])
                        and all(left[k][index] == right[k][index] for k in ("path_losses", "evaluated", "rounds")),
                        (key, a, b, path, "changed validation when no correction survived"))
            else:
                same_inner = False
            if l["accepted"] == r["accepted"] == 0 and l["n"] == r["n"]:
                require((a == "axis" or l["occupied"] == r["occupied"])
                        and all(left[k][index] == right[k][index] for k in ("gates", "aligned")),
                        (key, a, b, path, "different structures without corrections"))
            else:
                same_full = False
        if "faster" not in (a, b) and same_inner:
            require(left["curves_hash"] == right["curves_hash"], (key, a, b, "different curves"))
            if same_full:
                canonical = dict(left, model=b, attribution=dict(left["attribution"], method=b))
                require(canonical == right, (key, a, b, "different outputs without corrections"))


def _points(rows, order, seeds, originals, controls):
    records, choices = {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces", "cpu"} and (row["task"], row["seed"]) == key
                and row["records"].keys() == row["traces"].keys() == row["cpu"].keys() == set(MODES)
                and all(type(v) is float and 0 < v < float("inf") for v in row["cpu"].values()),
                (key, "238 grid or timings"))
        base = src["records"]["axis"]
        for mode in MODES:
            job = t, s, mode
            r, trace = row["records"][mode], row["traces"][mode]
            _record(job, r, base)
            records[job] = r
            require(trace.keys() == SLOTS.keys(), (job, "trace paths"))
            for path, index in SLOTS.items():
                _gate(job, r, index)
                require(trace[path].keys() == set(PHASES), (job, path, "trace phases"))
                for stage in PHASES:
                    choices.append(_phase(job, path, stage, r, trace[path][stage]))
        _coupling(key, row)
    require(len(records) == 1080 and len(choices) == 4320, "238 fit coverage")
    _table(238, "choices", "task seed model path phase", choices)
    points = dict(controls)
    for panel in ("develop", "transfer"):
        for t, m in product(order[panel], MODES):
            points[t, m] = ref._point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 972 and points.keys() == set(product(seeds, (*CONTROLS, *MODES))),
            "238 task grid")
    _table(238, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in order.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 11)]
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
    require(len(means) == 54 and len(effects) == 396, "238 summary grid")
    _table(238, "means", "panel model", means)
    primary = [effects["all", "logloss", model, rival] for model, rival in PAIRS]
    for row in table(238, "effects", len(effects)):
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
    require(not effects, "238 missing contrasts")
    return primary


def check_runs():
    """Verify all 216 paired jobs and all four real-data CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(238, 216), order, seeds, originals, controls)
    results = _summaries(points, order)
    print("238 verified 216 jobs, 216 axis replicas, 4320 phase rows, 972 task rows, "
          "54 means and 396 paired comparisons.")
    for r in results:
        print(f'{r["model"]} minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
