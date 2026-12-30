"""Audit 235 under Python -BS, without loading samples or fitting models.

Rebuild both directional tails from the confirmation counts. Recomputing
the proposed sign, the observed counts from rows, or the fits themselves
requires replay. Synthetic checks concern decisions, not new predictions.
"""
from itertools import combinations, product
import json
from math import comb, isclose, prod, sqrt, ulp
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.collision234 import check as collision
from research.confirm143.check_scale import _protocol, _table
from research.contrast232 import check as prev
from research.joint115.verify import RESULTS, archive, require, student, table
from research.lattice231.check import _choice, _record
from research.reuse223.check import _point
from research.start230.check import _paired


MODES = ("pure", "raw", "fold", "conditional")
CONTROLS = ("catboost", "lightgbm", "xgboost")
RIVALS = (*MODES[:-1], *CONTROLS)
PHASES = ("inner", "full")
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")


def _registry():
    cfg = _protocol(235)
    paths = {"research/conditional235/" + f for f in ("run.py", "screens.py", "plan.md")}
    paths.update({"results/234/manifest.json", "results/234/protocol.json", "results/234/runs.jsonl",
                  "results/232/runs.jsonl", "results/232/tasks.csv", "research/contrast232/run.py"})
    paths.update("src/boostpaths/conditional_paths/" + f + ".py" for f in ("__init__", "model", "exact"))
    collision._registry()
    order, seeds, originals, controls = prev._registry()
    require(cfg["files"].keys() == paths and cfg == dict(
        order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
        position=3, alpha=.005, comparisons=6, files=cfg["files"]), "235 design or sources")
    records = archive(232, 216)
    prior = prev._points(records, order, seeds, originals, controls)
    prev._summaries(prior, order)
    # The runner reads the three library controls at published CSV precision.
    points = {}
    for row in table(232, "tasks", 1404):
        t, m = key = row["task"], row["model"]
        if m in CONTROLS:
            points[key] = dict(task=t, model=m, panel=row["panel"],
                               **{k: float(row[k]) for k in METRICS})
    require(points.keys() == set(product(seeds, CONTROLS)), "235 control grid")
    return order, seeds, records, points


def _column(n, start, length):
    """C(n,start), ..., C(n,start+length-1) as integers."""
    value = comb(n, start)
    out = [value]
    for i in range(start, start+length-1):
        value = value*(n-i)//(i+1)
        out.append(value)
    return out


def _conditional(key, screen, test):
    require(test.keys() == {"counts", "successes", "size", "tail", "passed"}
            and type(test["size"]) is int and type(test["passed"]) is bool,
            (key, "conditional schema"))
    if not screen["fields"]:
        require(test == dict(counts=[], successes=[], size=0, tail=1., passed=False),
                (key, "test without a candidate"))
        return
    n, y = test["counts"], test["successes"]
    require(len(n) == len(y) == 1 << len(screen["fields"])
            and all(type(b) is type(a) is int and 0 <= a <= b for a, b in zip(y, n)),
            (key, "invalid cell margins"))
    odd = [i.bit_count() & 1 for i in range(len(n))]
    collapsed = [sum(v for v, bit in zip(column, odd) if bit == group)
                 for group in (1, 0) for column in (y, [b-a for b, a in zip(n, y)])]
    require(collapsed == screen["table"], (key, "different confirmation margins"))
    # Independently tabulate the binomial coefficients of each cell.
    # Increasing the odd-cell successes requires reducing every even-cell
    # success count by the same amount to preserve lower-order margins.
    left = min(a if bit else b-a for a, b, bit in zip(y, n, odd))
    right = min(b-a if bit else a for a, b, bit in zip(y, n, odd))
    length = left+right+1
    columns = [_column(b, a-left, length) if bit else _column(b, a-right, length)[::-1]
               for a, b, bit in zip(y, n, odd)]
    law = list(map(prod, zip(*columns)))
    mass = sum(law[left:] if screen["direction"] > 0 else law[:left+1])
    total = sum(law)
    tail = max(ulp(0.), mass/total)
    passed = screen["passed"] and 200*mass <= total
    require(test["size"] == length and test["tail"] == tail and test["passed"] == passed,
            (key, "conditional distribution or decision", length, tail, passed))


def _synthetic():
    lines = (RESULTS/"235/screens.jsonl").read_bytes().splitlines()
    require(len(lines) == 160, "235 synthetic phase count")
    entries = iter(map(json.loads, lines))
    count = passed = 0
    grid = product(collision.SEEDS, collision.CASES, collision.MODELS)
    for (s, t, mode), r in zip(grid, archive(234, 640), strict=True):
        require((r["case"], r["seed"], r["model"]) == (t, s, mode), "234 grid")
        if mode != "fold":
            continue
        collision._record((t, s, mode), r)
        for phase in PHASES:
            test = next(entries)
            key = t, s, phase
            require((test.pop("case"), test.pop("seed"), test.pop("phase")) == key,
                    (key, "synthetic phase order"))
            _conditional(key, r["trace"][phase]["screen"], test)
            count += 1
            passed += test["passed"]
    require(count == 160, "235 missing synthetic decisions")
    return passed


def _fisher(a, b, c, d, direction):
    """Sum the inclusive tail for the observed odd-cell success count."""
    n, m, right = a+b+c+d, a+c, a+b
    if min(m, n-m, right, n-right) == 0:
        return 1.
    low, high = max(0, right-(n-m)), min(right, m)
    if direction > 0:
        low = a
    else:
        high = a
    length = high-low+1
    positives = _column(m, low, length)
    negatives = _column(n-m, right-high, length)
    return sum(x*y for x, y in zip(positives, reversed(negatives))) / comb(n, right)


def _screen(key, u, n, p):
    width = u["width"]
    require(u.keys() == set("width scores truncated fields cuts gain direction table tail passed".split())
            and type(width) is int and 0 <= width <= min(192, p) and len(u["scores"]) == 3
            and len(u["truncated"]) == 2 and len(u["table"]) == 4 and type(u["passed"]) is bool
            and all(type(v) is int and v >= 0 for v in u["scores"]+u["truncated"]+u["table"]),
            (key, "screen schema or counts"))
    # Discovery can return early on a single-class proposal sample.
    if not u["scores"][0]:
        require(not any(u["scores"]+u["truncated"]) and not u["fields"],
                (key, "missing pair scan"))
    else:
        require(n >= 256 and u["scores"][0] == comb(width, 2), (key, "pair scan"))
    for k in (3, 4):
        count, capped = u["scores"][k-2], u["truncated"][k-3]
        limits = [(j, comb(width-j-1, k-2)) for j in range(1, width-1)]
        require(32*capped <= count <= 160*sum(j*min(32, cap) for j, cap in limits)
                and capped <= 160*sum(j for j, cap in limits if cap > 32)
                and count+capped <= 160*comb(width, k), (key, k, "collision counts"))
    fields, cuts, sign, cells = u["fields"], u["cuts"], u["direction"], u["table"]
    k = len(fields)
    if not k:
        require(not cuts and not any(cells) and sign == u["gain"] == 0 and
                u["tail"] == 1 and not u["passed"], (key, "empty proposal"))
        return
    sample = min(n, 24576)
    search = 2*sample//3
    require(2 <= k <= min(width, 4) and len(cuts) == len(set(fields)) == k and u["scores"][k-2] > 0
            and all(type(v) is int and 0 <= v < p for v in fields)
            and all(type(v) is int and 0 <= v < 95 for v in cuts)
            and type(sign) is int and sign in (-1, 1) and 1e-10 < u["gain"] <= search
            and sum(cells) == sample-search, (key, "candidate or confirmation size"))
    expected = _fisher(*cells, sign)
    require(0 <= u["tail"] <= 1 and isclose(u["tail"], expected, rel_tol=5e-11, abs_tol=ulp(0.))
            and u["passed"] == (u["tail"] <= .005) == (expected <= .005),
            (key, "directional Fisher test", sign, u["tail"], expected))


def _phase(key, phase, r, tally, proposal):
    t, s, m = key
    where = (*key, phase)
    fields = set(collision.SUMMARY) | {"wins", "covered", "selected", "after", "screen"}
    require(tally.keys() == (fields | {"conditional"} if m == "conditional" else fields)
            and tally["screen"] == (None if m == "pure" else proposal), (where, "phase or proposal"))
    screen = tally["screen"]
    if m == "fold":
        rows = r["retained"]-(r["n_valid"] if phase == "inner" else 0)
        _screen(where, screen, rows, r["features"])
    if m == "conditional":
        _conditional(where, screen, tally["conditional"])
    test = tally.get("conditional", screen)
    passed = bool(test and test["passed"])
    k = len(screen["fields"]) if screen else 0
    wins = tally["wins"]
    selected, covered, after, n, bits = (tally[f] for f in ("selected", "covered", "after", "n", "bits"))
    require(len(wins) == 5 and all(type(v) is int and v >= 0 for v in (*wins, selected, covered, after))
            and sum(wins) == selected <= covered <= n and after <= selected
            and (passed or not covered), (where, "candidate usage"))
    if passed:
        required = k*covered + sum(i*w for i, w in enumerate(wins)) + after
        require(not any(wins[7-k:]) and after <= selected-wins[6-k]
                and required <= bits <= 6*n-(selected-wins[6-k]-after),
                (where, "depth or continuation"))
    if m in ("fold", "conditional") and selected:
        # A winning k-way block preserves one effective bit in this tree.
        upper = min(63*(n-selected) + (2**(7-k)-1)*selected,
                    63*(bits-(k-1)*selected)/6)
        require(tally["splits"]+2*tally["pairs"] <= upper+1e-8, (where, "folded leaf bound"))
    return dict(task=t, seed=s, model=m, phase=phase, rounds=n, weight=r["weights"][3],
                width=screen["width"] if screen else 0, k=k, accepted=int(passed),
                size=test.get("size", 0) if test else 0, selected=selected, root=wins[0], after=after)


def _summary(tally):
    return {f: tally[f] for f in collision.SUMMARY}


def _coupling(key, row):
    records, traces = row["records"], row["traces"]
    for a, b in combinations(MODES, 2):
        _paired((*key, a, b), records[a], records[b])
    # Full phases may have different horizons if inner decisions differed.
    # Require identical traces on the same horizons. If both phases agree
    # compare the whole record, including the attribution and mask hashes.
    links = [(m, "pure") for m in MODES[1:]] + [("conditional", "fold")]
    for model, ref in links:
        a, b = records[model], records[ref]
        identical = True
        for phase in PHASES:
            u, v = traces[model][phase], traces[ref][phase]
            same = (not u["selected"] if ref == "pure" else
                    u["conditional"]["passed"] == v["screen"]["passed"])
            identical &= same
            if not same:
                continue
            where = (*key, model, ref, phase)
            if phase == "inner":
                require(a["curves_hash"] == b["curves_hash"], (where, "changed validation path"))
            elif u["n"] != v["n"]:
                continue
            else:
                require(a["gates"] == b["gates"] and a["aligned"] == b["aligned"],
                        (where, "changed refit"))
            require(_summary(u) == _summary(v), (where, "different growth"))
            if ref == "fold":
                require(all(u[k] == v[k] for k in v), (where, "different fold trace"))
        if identical:
            canonical = dict(a, model=ref, attribution=dict(a["attribution"], method=ref))
            require(canonical == b, (key, model, ref, "different outputs for identical paths"))
    # Before the first winning block the two growth algorithms are identical.
    for phase in PHASES:
        raw, fold = (traces[m][phase] for m in ("raw", "fold"))
        if phase == "inner" or raw["n"] == fold["n"]:
            require(bool(raw["selected"]) == bool(fold["selected"]), (key, phase, "first win"))
            if not raw["selected"]:
                require(raw == fold, (key, phase, "unchanged raw and fold traces"))


def _points(rows, order, seeds, originals, controls):
    records, choices = {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and row["records"].keys() == row["traces"].keys() == set(MODES), (key, "235 grid"))
        base = src["records"]["pure"]
        require(row["records"]["pure"] == base, (key, "pure differs from 232"))
        for mode in MODES:
            job = t, s, mode
            r, trace = row["records"][mode], row["traces"][mode]
            _record(job, r, base)
            records[job] = r
            require(trace.keys() == set(PHASES), (job, "trace phases"))
            # Reuse the four-child checks for depth, split counts, gates,
            # evidence and maps. No paired lattice proposal of 231 is used.
            history = {p: dict(_summary(trace[p]), proposals=0) for p in PHASES}
            _choice((t, s, "pure"), r, history)
            if mode == "pure":
                require(history == src["traces"][mode], (job, "232 growth mismatch"))
            for phase in PHASES:
                proposal = row["traces"]["fold"][phase]["screen"]
                choices.append(_phase(job, phase, r, trace[phase], proposal))
        _coupling(key, row)
    require(len(records) == 864 and len(choices) == 1728, "235 fit coverage")
    _table(235, "choices", "task seed model phase", choices)
    points = dict(controls)
    for panel, tasks in order.items():
        for t, m in product(tasks, MODES):
            points[t, m] = _point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 756 and points.keys() == set(product(seeds, (*CONTROLS, *MODES))),
            "235 task grid")
    _table(235, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 6)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, rival in product(METRICS, RIVALS):
            d = [points[t, "conditional"][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 21 and len(effects) == 108, "235 summary grid")
    _table(235, "means", "panel model", means)
    primary = [effects["all", "logloss", m] for m in RIVALS]
    for row in table(235, "effects", len(effects)):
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
    require(not effects, "235 missing contrasts")
    return primary


def check_runs():
    """Verify synthetic tests, 216 paired jobs and all four real-data CSVs."""
    order, seeds, originals, controls = _registry()
    passed = _synthetic()
    points = _points(archive(235, 216), order, seeds, originals, controls)
    results = _summaries(points, order)
    print(f"235 verified 160 synthetic phases ({passed} passed), 216 pure replicas, "
          "1728 real phases, 756 task rows, 21 means and 108 paired comparisons.")
    for r in results:
        print(f'Conditional minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')
    better = {r["rival"]: r["adjhigh"] < 0 for r in results}
    print(f'Adjusted upper bounds below zero against fold {better["fold"]}, '
          f'pure {better["pure"]}, all three libraries {all(better[m] for m in CONTROLS)}.')


if __name__ == "__main__":
    check_runs()
