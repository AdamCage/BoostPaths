"""Standard-library audit of 240 and both source journals.

Check the aggregate constraints on the leaf corrections, not individual
leaf values or edges. Reconstructing those from observations requires replay.
"""
from itertools import combinations, product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, require, student, table
from research.refit238 import check as prev
from research.shift239 import check as block
from research.shift239.verify import STAMP as PREVIOUS
from research.start230.check import _paired


MODES = ("axis", "shrink", "lattice", "diagonal", "cube")
PAIRS = (*(("cube", m) for m in (*MODES[:-1], *LIBS)),
         ("lattice", "axis"), ("lattice", "shrink"), ("diagonal", "lattice"))
METRICS = ("logloss", "brier", "auc", "fraction90", "top3", "mask_win")
EXTERNAL = ("logloss", "brier", "auc", "fraction90", "half_top3", "mask_win")
EXTRA = ("energy", "after", "cost", "norm", "kept", "survived")
SLOTS = {"route": 1, "lattice": 3}
PATH = ("rounds", "evaluated", "aligned", "path_losses", "gates")
BASE = ("n", "occupied", "accepted", "mass", "gain", "saved", "bound")


def _energy(key, r, phase, z):
    energy, after, cost, norm, kept, survived = (z[field] for field in EXTRA)
    accepted = z["accepted"]
    rows = r["retained"] - (r["n_valid"] if phase == "inner" else 0)
    require(type(survived) is int and 0 <= survived <= accepted
            and all(type(z[k]) is float and isfinite(z[k]) and z[k] >= 0. for k in EXTRA[:-1]),
            (key, phase, "cube trace types or counts"))
    # E(u) counts each undirected edge once. The largest eigenvalue
    # of each d-cube Laplacian is 2*d <= 12. Both unscaled leaf values
    # lie in [-4,4], and each fourth-path step has rate 0.16.
    tol = 2.e-10*max(1., norm)
    limit = (8*.16)**2
    require(kept <= norm+tol and norm <= limit*accepted+tol and kept <= limit*survived+tol
            and energy <= 12*norm+tol and after <= 12*kept+tol and
            (accepted or norm == energy == 0.) and (survived or kept == after == 0.),
            (key, phase, "projection, correction norms or spectral bound"))
    # For 0 <= v/r <= 1, ||v-r||^2 <= ||r||^2 - ||v||^2.
    # H_j >= 1e-6 on occupied cells and H_j <= rows/4 everywhere.
    require(1.e-6*(sqrt(norm)-sqrt(kept))**2 <= cost+tol and
            cost <= (rows/4)*(norm-kept+tol) and
            (sqrt(energy)-sqrt(after))**2 <= 12*(norm-kept)+16*tol,
            (key, phase, "curvature-weighted displacement"))
    if key[2] == "cube":
        require(after+.5*cost <= energy+tol, (key, phase, "cube energy inequality"))
    else:
        # The diagonal control does not obey the cube energy theorem.
        # Its identity H*(r-v) = 4*d*v gives a separate upper bound.
        require(cost <= 24*(sqrt(norm*kept)-kept)+16*tol, (key, phase, "diagonal energy"))


def _phase(key, path, phase, r, tally):
    t, s, m = key
    cube_stats = path == "lattice" and m in ("diagonal", "cube")
    require(tally.keys() == set(BASE + (EXTRA if cube_stats else ())), (key, path, phase, "tally"))
    # The 238 counters describe accepted proposals before cube smoothing.
    underlying = "shrink" if m == "shrink" or (path == "lattice" and m != "axis") else "axis"
    out = prev._phase((t, s, underlying), path, phase, r, {k: tally[k] for k in BASE})
    if cube_stats:
        _energy(key, r, phase, tally)
    return dict(out, model=m, **{k: tally.get(k, 0) for k in EXTRA})


def _external(key, r, trace, meta, cpu, axis):
    # 239 stores traces inside the model record. Restore that schema
    # and map new names to a candidate label for its validator only.
    t, s, m = key
    require(r["model"] == r["attribution"]["method"] == m and r.keys() == axis.keys(),
            (key, "239 candidate label or fields"))
    name = m if m in block.CANDIDATES else "axis"
    enriched = dict(r, trace=trace, model=name, attribution=dict(r["attribution"], method=name))
    block._record((t, s, name), enriched, dict(cpu=cpu, predict=0., explain={"seconds": 0.}), meta)
    require(r["design_hash"] == axis["design_hash"] and 0 <= r["shift"] < float("inf") and
            r["attribution"]["oracle"]["groups"]["changed"] ==
            axis["attribution"]["oracle"]["groups"]["changed"] and
            all(type(c) is int and 0 <= c <= n and end >= 51
                for c, n, end in zip(r["aligned"], r["rounds"], r["evaluated"], strict=True)),
            (key, "239 inputs, alignment or patience"))
    return dict(r, retained=r["n_train"])


def _paths(key, records, traces):
    # Axis is the donor for four unchanged paths, plus the route in
    # each new ablation. The lattice-only arm copies its fourth path
    # from shrink. Mixture weights and post-projection effects can move.
    for m in MODES[2:]:
        require(traces[m]["route"] == traces["axis"]["route"] and
                all(records[m][k][i] == records["axis"][k][i]
                    for k in PATH for i in (0, 1, 2, 4, 5)), (key, m, "unchanged paths"))
    require(traces["lattice"]["lattice"] == traces["shrink"]["lattice"] and
            all(records["lattice"][k][3] == records["shrink"][k][3] for k in PATH),
            (key, "lattice-only ablation"))
    for a, b in combinations(MODES, 2):
        left, right = records[a], records[b]
        _paired((*key, a, b), left, right)
        equal = dict(inner=True, full=True)
        for path, i in SLOTS.items():
            for stage, fields in (("inner", ("evaluated", "rounds", "path_losses")),
                                  ("full", ("gates", "aligned"))):
                x, y = traces[a][path][stage], traces[b][path][stage]
                same_step = (path == "route" and "shrink" not in (a, b) or
                             path == "lattice" and (a, b) == ("shrink", "lattice"))
                no_updates = all(not v.get("survived", v["accepted"]) for v in (x, y))
                unchanged = same_step or (no_updates and x["n"] == y["n"])
                if unchanged or (stage == "full" and x["n"] == y["n"] == 1):
                    require(all(left[k][i] == right[k][i] for k in fields),
                            (key, a, b, path, stage, "different structures or horizons"))
                equal[stage] &= unchanged
        if equal["inner"]:
            require(left["curves_hash"] == right["curves_hash"], (key, a, b, "identical curves"))
            if equal["full"]:
                require(dict(left, model=b, attribution=dict(left["attribution"], method=b)) == right,
                        (key, a, b, "identical paths, different outputs"))


def _job(row, src, external):
    t, s = key = src["task"], src["seed"]
    require(row.keys() == {"task", "seed", "records", "traces", "cpu"} and
            (row["task"], row["seed"]) == key and
            row["records"].keys() == row["traces"].keys() == row["cpu"].keys() == set(MODES) and
            all(type(v) is float and 0 <= v < float("inf") for v in row["cpu"].values()),
            (key, "240 job order, modes or path timings"))
    records, traces = row["records"], row["traces"]
    for m in MODES[:2]:
        if external:
            same = "trace" not in records[m] and dict(records[m], trace=traces[m]) == src["records"][m]
        else:
            same = records[m] == src["records"][m] and traces[m] == src["traces"][m]
        require(same, (key, m, "239 replica" if external else "238 replica"))
    choices = []
    for m in MODES:
        job = t, s, m
        r, trace = records[m], traces[m]
        if external:
            r = _external(job, r, trace, src["meta"], row["cpu"][m], records["axis"])
        else:
            prev._record(job, r, records["axis"])
        require(trace.keys() == SLOTS.keys(), (job, "trace paths"))
        for path, index in SLOTS.items():
            prev._gate(job, r, index)
            require(trace[path].keys() == set(prev.PHASES), (job, path, "trace phases"))
            for stage in prev.PHASES:
                choices.append(_phase(job, path, stage, r, trace[path][stage]))
    _paths(key, records, traces)
    return choices


def _registry():
    cfg = _protocol(240)
    require(_sha(239) == PREVIOUS, "240 changed parent registration")
    paths = {"research/cube240/run.py", "research/cube240/plan.md",
             "results/239/manifest.json", "results/239/protocol.json", "results/239/tasks.csv",
             "results/239/runs.jsonl", "results/238/runs.jsonl", "results/238/tasks.csv",
             "research/shift239/run.py", "research/refit238/run.py"}
    paths.update("src/boostpaths/cube_paths/" + k + ".py" for k in ("__init__", "model", "kernel"))
    panels, seeds, originals, controls = prev._registry()
    order = {k: panels[k] for k in ("develop", "transfer")}
    cohorts = {k: sorted(panels[k]) for k in ("large", "cap", "rest")}
    require(cfg["files"].keys() == paths and cfg == dict(
        order=order, shift=list(block.TASKS), cap=768, modes=list(MODES), controls=list(LIBS),
        positions=SLOTS, ridge=4., smooth=4., cohorts=cohorts, pairs=list(map(list, PAIRS)),
        files=cfg["files"]), "240 methods, source files or comparisons")
    rows = archive(238, 216)
    prior = prev._points(rows, panels, seeds, originals, controls)
    prev._summaries(prior, panels)
    block.check_runs()
    require(not set(block.TASKS).intersection(seeds), "240 source collision")
    return panels, seeds, archive(239, 17) + rows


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
    require(points.keys() == set(product(block.TASKS, (*LIBS, *MODES))), "240 external tasks")
    _table(240, "shift", "task model", list(points.values()))


def _points(rows, panels, seeds, sources):
    records, choices = {}, []
    for i, (row, src) in enumerate(zip(rows, sources, strict=True)):
        t, s = row["task"], row["seed"]
        require((t in block.TASKS) == (i < 17), (t, s, "240 domain order"))
        choices.extend(_job(row, src, i < 17))
        for m in MODES:
            records[t, s, m] = row["records"][m]
    require(len(records) == 1165 and len(choices) == 4660, "240 job or phase count")
    _table(240, "choices", "task seed model path phase", choices)
    _shift(records)
    # Match the precision actually used by the runner after the source
    # CSVs have been checked against their respective journals.
    points = {}
    for row in table(238, "tasks", 972):
        t, m = row["task"], row["model"]
        if m in LIBS:
            points[t, m] = dict(task=t, model=m, panel=row["panel"],
                                **{k: float(row[k]) for k in METRICS})
    for panel in ("develop", "transfer"):
        for t, m in product(panels[panel], MODES):
            points[t, m] = prev.ref._point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 864 and points.keys() == set(product(seeds, (*LIBS, *MODES))),
            "240 108-task panel")
    _table(240, "tasks", "task model", list(points.values()))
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
    require(len(means) == 48 and len(effects) == 360, "240 summary grid")
    _table(240, "means", "panel model", means)
    primary = [effects["all", "logloss", model, rival] for model, rival in PAIRS]
    for row in table(240, "effects", len(effects)):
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
    require(not effects, "240 missing contrasts")
    return primary


def check_runs():
    """Verify 233 jobs, including the 17 external blocks, and all five CSVs."""
    panels, seeds, sources = _registry()
    points = _points(archive(240, 233), panels, seeds, sources)
    results = _summaries(points, panels)
    print("240 verified 233 jobs, 466 replicas, 4660 phase rows, 864 task rows, "
          "48 means, 360 contrasts and 24 external source scores.")
    for r in results:
        print(f'{r["model"]} minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
