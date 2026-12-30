"""Verify 242 from the journals, using only the Python standard library.

The sorted bags are a lossless compression of the ordered validation grid.
The continuous stack has no such grid. Its gradient certificate and the
supporting-hyperplane bounds below do not replace a replay on validation rows.
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from math import exp, fsum, isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _json, _sha
from research.confirm143.check_scale import _protocol, _table
from research.cube240.check import _external
from research.hinge241.verify import STAMP as PREVIOUS
from research.joint115.verify import archive, require, student, table
from research.refit238.check import _record as _validate
from research.reuse223.check import _point
from research.shift239 import check as block


BASES = ("axis", "hinge")
METHODS = ("pair", "four", "tight", "matched", "stack", "uniform")
MODES = ("axis", *METHODS, "hinge", *("hinge_"+m for m in METHODS))
RULES = dict(zip(MODES, product(BASES, ("single", *METHODS)), strict=True))
PAIRS = (*(("four", m) for m in ("axis", "pair", "tight", "matched", "stack", "uniform", *LIBS)),
         *(("hinge_four", m) for m in ("hinge", "hinge_matched", "hinge_stack", "four")),
         ("pair", "axis"), ("tight", "axis"))
METRICS = ("logloss", "brier", "auc", "fraction90", "top3", "mask_win")
EXTERNAL = ("logloss", "brier", "auc", "fraction90", "half_top3", "mask_win")
FIELDS = range(6)
UNIFORM = (1./6,)*6
# Obtain multiplicities by counting ordered strings, independently of any
# multinomial coefficients, logarithms or tuple order in the fitting code.
MULT = {k: Counter(tuple(sorted(b)) for b in product(FIELDS, repeat=k)) for k in (1, 2, 4)}
BAGS = {k: tuple(sorted(counts)) for k, counts in MULT.items()}


def _registry():
    require(_sha(241) == PREVIOUS, "241 registration changed")
    old, cfg = _protocol(241), _protocol(242)
    paths = {"research/paired242/run.py", "research/paired242/plan.md",
             "results/241/manifest.json", "results/241/protocol.json", "results/241/runs.jsonl",
             "results/241/tasks.csv", "results/239/tasks.csv", "research/hinge241/run.py",
             "src/boostpaths/scale_paths/weights.py", "src/boostpaths/stable_duo.py"}
    paths.update("src/boostpaths/paired_paths/"+k+".py" for k in ("__init__", "model", "weights", "margins"))
    require(cfg["files"].keys() == paths and cfg == dict(
        order=old["order"], shift=list(block.TASKS), cap=768, modes=list(MODES),
        controls=list(LIBS), cohorts=old["cohorts"], strength=4.,
        rules={k: list(v) for k, v in RULES.items()},
        pairs=list(map(list, PAIRS)), files=cfg["files"]), "242 design, methods or sources")
    sealed = _json(241, "manifest.json")
    require(all(sealed[p] == cfg["files"][p] for p in paths
                if p.startswith("results/241/") and not p.endswith("manifest.json")),
            "242 parent journal or task table differs from the 241 release")
    return _sources(old)


def _sources(old):
    rows = archive(241, 233)
    panels = dict(old["order"], **old["cohorts"])
    panels["all"] = panels["develop"]+panels["transfer"]
    seeds, meta = {}, {}
    shift = [(t, block.START+i) for t in block.TASKS for i in range(len(block.BLOCKS[t]))]
    for (t, s), r in zip(shift, archive(239, 17), strict=True):
        require((r["task"], r["seed"]) == (t, s), "239 block order")
        block._metadata(t, s-block.START, r["meta"])
        meta[t, s] = r["meta"]
    require([(r["task"], r["seed"]) for r in rows[:17]] == shift, "241 block order")
    for t, a, b in zip(panels["all"], rows[17::2], rows[18::2], strict=True):
        require(a["task"] == b["task"] == t and t not in seeds and t not in block.TASKS
                and a["seed"]+3 == b["seed"], (t, "241 tasks or seeds"))
        seeds[t] = a["seed"], b["seed"]
    require(Counter(v[0] for v in seeds.values()) == {143011: 34, 182011: 25, 194011: 24, 203011: 25},
            "241 seed coverage")
    return rows, panels, seeds, meta


def _dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def _entropy(p):
    return -fsum(v*log(v) for v in p if v)


def _grid(key, base, losses, shared):
    """Check all dyadic restrictions and every midpoint in the next grid."""
    require(losses.keys() == {"2", "4", "gradient"}, (key, "bag sizes"))
    grids = {1: base["path_losses"], 2: losses["2"], 4: losses["4"]}
    for k in (1, 2, 4):
        y = grids[k]
        require(type(y) is list and len(y) == len(BAGS[k]) and
                all(type(v) is float and isfinite(v) and v >= 0. for v in y),
                (key, k, "tuple losses"))
        for bag, v in zip(BAGS[k], y, strict=True):
            if 1 not in bag:
                # The two banks differ in just the second trajectory.
                require(shared.setdefault(bag, v) == v, (key, bag, "shared validation logits"))
        if k == 1:
            continue
        values = dict(zip(BAGS[k], y, strict=True))
        prev_grid = dict(zip(BAGS[k//2], grids[k//2], strict=True))
        for a, b in combinations_with_replacement(prev_grid, 2):
            v = values[tuple(sorted(a+b))]
            midpoint = .5*(prev_grid[a]+prev_grid[b])
            require(v <= midpoint+2.e-12 and (a != b or abs(v-midpoint) <= 2.e-12),
                    (key, a, b, "midpoint convexity or replication"))
    return grids


def _tilt(losses, k, *, bound=None, entropy=None):
    """Invert the mean loss constraint, or match entropy for singletons."""
    start = min(losses)
    delta = [v-start for v in losses]
    bags = BAGS[k]
    counts = [MULT[k][b] for b in bags]

    def evaluate(beta):
        mass = [n*exp(-beta*d) for n, d in zip(counts, delta)]
        z = fsum(mass)
        if entropy is None:
            # Compare unnormalised signed excess, including multiplicity.
            excess = fsum(m*(d-(bound-start)) for m, d in zip(mass, delta))
        else:
            excess = _entropy([m/z for m in mass])-entropy
        return excess, mass, z

    low, high = 0., 0.
    if evaluate(0.)[0] > 0.:
        high = 1.
        while evaluate(high)[0] > 0.:
            high *= 2.
            require(isfinite(high), "infeasible entropy constraint")
        for _ in range(60):
            mid = (low+high)*.5
            if evaluate(mid)[0] > 0.:
                low = mid
            else:
                high = mid
    _, mass, z = evaluate(high)
    p = [m/z for m in mass]
    w = [fsum(pi*b.count(i) for pi, b in zip(p, bags))/k for i in FIELDS]
    h = _entropy(p)+fsum(pi*log(n) for pi, n in zip(p, counts))
    return w, high, _dot(p, losses), h


def _matched(single, target):
    best = min(single)
    tied = single.count(best)
    if target <= log(tied)+1.e-14:
        return [float(v == best)/tied for v in single]
    if target >= log(6.)-1.e-14:
        return UNIFORM
    return _tilt(single, 1, entropy=target)[0]


def _interpolate(w, corners):
    """Another upper bound on the loss at w, using at most six 4-tuples.

    Place the six weights end to end on [0,4], scaled by four. A uniform
    offset in [0,1] and its next three integer translates give a random bag
    with expected frequencies w. Integrate exactly between the breakpoints.
    """
    ends = [4*fsum(w[:i]) for i in range(1, 6)]
    breaks = sorted([0., 1., *(x % 1 for x in ends)])
    result = 0.
    for a, b in zip(breaks, breaks[1:]):
        if a < b:
            bag = tuple(sum(x <= j+(a+b)*.5 for x in ends) for j in range(4))
            result += (b-a)*corners[bag]
    return result


def _weights(key, rule, grid, slack, w, stats, four):
    """Reconstruct the maximum-entropy law and its six marginal frequencies."""
    single = grid[1]
    k = {"pair": 2, "four": 4, "tight": 4}.get(rule, 1)
    values = grid[k]
    if rule in ("single", "pair", "four", "tight"):
        bound = min(values if rule == "tight" else single)+slack
        expected, tilt, loss, h = _tilt(values, k, bound=bound)
        require(loss <= bound+2.e-12 and (not tilt or abs(loss-bound) <= 2.e-12),
                (key, "inactive or exceeded validation budget"))
    else:
        expected = (_matched(single, _entropy(four)) if rule == "matched" else
                    UNIFORM if rule == "uniform" else w)
        loss, h = _dot(single, w), _entropy(w)
    # Inverting entropy near its maximum is poorly conditioned. Test the
    # entropy as well as the Gibbs weights of the matched control.
    if rule == "matched":
        target = max(log(single.count(min(single))), _entropy(four))
        require(abs(_entropy(w)-target) <= 1.e-11, (key, "entropy match"))
    tol = 2.e-9 if rule == "matched" else 2.e-11
    require(all(abs(a-b) <= tol for a, b in zip(w, expected, strict=True)),
            (key, "incorrect path mixture"))
    check = dict(k=k, best=min(values), expected=loss, linear=_dot(w, single), top=max(w),
                 effective=1./_dot(w, w), entropy=_entropy(w), rate=h/k)
    require(stats.keys() == check.keys() | {"loss"} and type(stats["k"]) is int and
            all(type(v) is float and isfinite(v) and v >= 0. for f, v in stats.items() if f != "k"),
            (key, "validation diagnostics"))
    for f, v in check.items():
        require(isclose(stats[f], v, rel_tol=2.e-11, abs_tol=2.e-12), (key, f, stats[f], v))
    require(stats["loss"] <= loss+2.e-12 and loss <= check["linear"]+2.e-12
            and check["rate"] <= check["entropy"]+2.e-12, (key, "convexity or entropy bound"))


def _stack(key, n, prior, grad, grid, trials):
    """KKT from the summed logistic gradient, including tiny or zero weights."""
    require(type(grad) is list and len(grad) == 6 and
            all(type(v) is float and isfinite(v) for v in grad), (key, "stack gradient"))
    w, loss = trials["stack"]
    base = [.95*p/fsum(prior)+.05/6 for p in prior]
    score = [log(b)-g/4 for b, g in zip(base, grad)]
    top = max(score)
    z = log(fsum(exp(v-top) for v in score))
    for i, (a, v) in enumerate(zip(w, score)):
        logw = (v-top)-z
        # A rounded subnormal can have large relative error. Compare the
        # primal values there and log weights everywhere else.
        ok = (abs(log(a)-logw) <= 1.e-7 if a >= 1.e-295 else
              isclose(a, exp(logw), rel_tol=1.e-7, abs_tol=1.e-323))
        require(ok, (key, i, "stack stationarity"))
    slope = [v/n for v in grad]
    intercept = loss-_dot(w, slope)
    # The tangent intercept is the mean binary entropy of the validation
    # probabilities. Its affine extension minorizes every known grid value.
    require(-1.e-10 <= intercept <= log(2.)+1.e-10, (key, "stack tangent intercept"))
    for k in grid:
        for bag, v in zip(BAGS[k], grid[k], strict=True):
            require(intercept+fsum(slope[i] for i in bag)/k <= v+1.e-10,
                    (key, bag, "stack gradient versus tuple loss"))

    def objective(weights, value):
        kl = fsum(a*log(a/b) for a, b in zip(weights, base) if a)
        return value+4.*kl/n

    best = objective(w, loss)
    for rule, (weights, v) in trials.items():
        require(intercept+_dot(weights, slope) <= v+1.e-10 and best <= objective(weights, v)+1.e-10,
                (key, rule, "stack gradient or regularized objective"))


def _record(key, r, donor, meta):
    """Unchanged selections and paths. Only post-mixture outputs may move."""
    mutable = {"model", "weights", "auc", "logloss", "brier", "pred_hash",
               "attribution", "drift", "shift"}
    require(r.keys() == donor.keys() and all(r[k] == donor[k] for k in r.keys()-mutable)
            and r["model"] == r["attribution"]["method"] == key[2],
            (key, "path identity, split or schema"))
    w = r["weights"]
    require(type(w) is list and len(w) == 6 and
            all(type(v) is float and 0 <= v <= 1 for v in w) and abs(fsum(w)-1.) <= 1.e-12,
            (key, "path simplex"))
    # The historical checkers hard-code the singleton rule. Give those
    # routines only their original weights. Test the real vector separately.
    view = dict(r, weights=donor["weights"])
    if meta is not None:
        _external(key, view, {}, meta, 0., donor)
    else:
        _validate(key, view, donor)
    if w == donor["weights"]:
        require(dict(r, model=donor["model"],
                     attribution=dict(r["attribution"], method=donor["model"])) == donor,
                (key, "different output at identical weights"))


def _job(row, src, meta):
    t, s = key = src["task"], src["seed"]
    require(row.keys() == {"task", "seed", "records", "stats", "losses", "cpu"} and
            (row["task"], row["seed"]) == key and row["losses"].keys() == set(BASES) and
            row["records"].keys() == row["stats"].keys() == row["cpu"].keys() == set(MODES),
            (key, "journal schema, modes or job order"))
    rec = row["records"]
    result, shared = [], {}
    for base in BASES:
        donor = src["records"][base]
        require(rec[base] == donor, (key, base, "different 241 control"))
        raw = row["losses"][base]
        grid = _grid((*key, base), donor, raw, shared)
        corners = dict(zip(BAGS[4], grid[4], strict=True))
        trials = {}
        for m, (bank, rule) in RULES.items():
            if bank != base:
                continue
            job = t, s, m
            r, stats, cpu = rec[m], row["stats"][m], row["cpu"][m]
            require(cpu.keys() == {"assembly", "weight_wall"} and
                    all(type(v) is float and isfinite(v) and v >= 0. for v in cpu.values()),
                    (job, "assembly CPU or wall time"))
            _record(job, r, donor, meta)
            w = r["weights"]
            four = trials["four"][0] if rule == "matched" else None
            _weights(job, rule, grid, r["slack"], w, stats, four)
            require(stats["loss"] <= _interpolate(w, corners)+2.e-12,
                    (job, "validation loss exceeds the four-tuple interpolation"))
            trials[rule] = w, stats["loss"]
            result.append(dict(task=t, seed=s, model=m, second=w[1], **stats, **cpu))
        _stack((*key, base), donor["n_valid"], donor["weights"], raw["gradient"], grid, trials)
    for a, b in combinations(MODES, 2):
        x, y = rec[a], rec[b]
        if x["pred_hash"] == y["pred_hash"]:
            require(all(x[k] == y[k] for k in ("brier", "auc", "logloss")),
                    (key, a, b, "identical predictions, different scores"))
        if RULES[a][0] == RULES[b][0] and x["weights"] == y["weights"]:
            require(dict(x, model=b, attribution=dict(x["attribution"], method=b)) == y and
                    row["stats"][a]["loss"] == row["stats"][b]["loss"],
                    (key, a, b, "same paths and weights, different scores"))
    return result


def _shift(records):
    points = {}
    for t, m in product(block.TASKS, MODES):
        rows = []
        for i in range(len(block.BLOCKS[t])):
            r = records[t, block.START+i, m]
            e = r["attribution"]
            rows.append(dict(logloss=r["logloss"], brier=r["brier"], auc=r["auc"],
                             fraction90=e["size_sum"]/(32*e["groups"]),
                             half_top3=e["half_hits"]/96, mask_win=e["mask_points"]/4096))
        points[t, m] = dict(task=t, model=m, **{k: mean(v[k] for v in rows) for k in EXTERNAL})
    for row in table(239, "tasks", 30):
        t, m = row["task"], row["model"]
        if row["phase"] == "tuned" and m in LIBS:
            points[t, m] = dict(task=t, model=m, **{k: float(row[k]) for k in EXTERNAL})
    require(points.keys() == set(product(block.TASKS, (*LIBS, *MODES))), "242 external tasks")
    _table(242, "shift", "task model", list(points.values()))


def _points(rows, sources, panels, seeds, meta):
    records, weights = {}, []
    for row, src in zip(rows, sources, strict=True):
        t, s = src["task"], src["seed"]
        weights.extend(_job(row, src, meta.get((t, s))))
        for m in MODES:
            records[t, s, m] = row["records"][m]
    require(len(records) == len(weights) == 3262, "242 fit count")
    _table(242, "weights", "task seed model", weights)
    _shift(records)
    points = {}
    for row in table(241, "tasks", 1188):
        t, m = row["task"], row["model"]
        if m in LIBS:
            points[t, m] = dict(task=t, model=m, panel=row["panel"],
                                **{k: float(row[k]) for k in METRICS})
    for panel in ("develop", "transfer"):
        for t, m in product(panels[panel], MODES):
            points[t, m] = _point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 1836 and points.keys() == set(product(seeds, (*LIBS, *MODES))),
            "242 108-task panel")
    _table(242, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, panels):
    means, effects = [], {}
    for panel, tasks in panels.items():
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
    require(len(means) == 102 and len(effects) == 36*len(PAIRS), "242 summary grid")
    _table(242, "means", "panel model", means)
    primary = [effects["all", "logloss", model, rival] for model, rival in PAIRS]
    for row in table(242, "effects", len(effects)):
        key = row["panel"], row["metric"], row["model"], row["rival"]
        require(key in effects, (key, "duplicate or unexpected comparison"))
        expected = effects.pop(key)
        require(row.keys() == expected.keys(), (key, "contrast columns"))
        for k, v in expected.items():
            if type(v) is float:
                prefix = "adj" if k.startswith("adj") else ""
                width = expected[prefix+"high"]-expected[prefix+"low"] if k != "delta" else 0.
                ok = isclose(float(row[k]), v, abs_tol=1e-10*width+2e-15, rel_tol=8e-12)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "242 missing contrasts")
    return primary


def check_runs():
    """Audit the launch, 233 jobs, 466 exact controls and all five CSVs."""
    sources, panels, seeds, meta = _registry()
    points = _points(archive(242, 233), sources, panels, seeds, meta)
    results = _summaries(points, panels)
    print("242 verified 233 jobs, 466 replicas, 3262 weight records, 1836 task scores, "
          "102 means, 540 contrasts and 51 external source scores.")
    for r in results:
        print(f'{r["model"]} minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
