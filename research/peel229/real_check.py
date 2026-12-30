"""Audit the real arm of 229 against 227 using the Python standard library.

The records constrain the sign scores, conditional means, decisions, action
sequences and outputs. The original arrays, active column-to-group mapping
and threshold coordinates are not in the journal. Recovering the actual
maximizers or the residualized search from raw examples needs full replay.
"""
from itertools import product
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.compete227 import check as prev
from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, close, require, student, table
from research.reuse223 import check as ref


NEW = ("residual", "exclude")
MODELS = (*NEW, "original", *prev.CONTROLS)
METRICS = prev.METRICS


def _registry():
    require(_sha(229) == "ea1310703f2417f30741ea03a6c8fd75ae0b35f096ba03c030d7ad77b53f48e1",
            "229 frozen protocol")
    cfg = _protocol(229)
    order, seeds, base, steps = prev._settings()
    require(cfg["real"] == order and cfg["step"] == 10 and tuple(cfg["models"]) == MODELS,
            "229 panels, control frequency or profiles")
    # Verify the original four fitted arms and the published control cells.
    originals = archive(227, 216)
    prev._points(order, seeds, base, steps, originals)
    return order, seeds, originals


def _sign(key, sign, width):
    require(set(sign) == {"column", "cut", "direction"}
            and all(type(v) is int for v in sign.values())
            and 0 <= sign["column"] < width and 1 <= sign["cut"] < 96
            and abs(sign["direction"]) == 1, (key, "229 marginal sign"))


def _means_possible(n, ga, gb, means):
    """Check that the reported scores can arise from binary-label counts.

    For k positive signs and q=k(n-k)/n, the first numerator before
    squaring is q times the difference of the two means of R=2y-1.
    Solve for q, then k up to sign exchange. Also check the second score
    against a feasible binary contingency table with the same label total.
    """
    if not (isinstance(means, list) and len(means) == 2 and -1 <= means[0] < means[1] <= 1):
        return False
    diff = means[1]-means[0]
    q = 2*(ga+sqrt(ga*ga+ga*diff**2))/diff**2
    k = round((n-sqrt(max(0., n*n-4*n*q)))/2)
    minimum = max(2, n//16)
    for count in (k, n-k):
        if not minimum <= count <= n-minimum:
            continue
        low = (1+means[0])*(n-count)/2
        high = (1+means[1])*count/2
        if max(abs(low-round(low)), abs(high-round(high))) > 1e-8:
            continue
        mass = count*(n-count)/n
        if not isclose((mass*diff)**2/(4*(mass+1)), ga, rel_tol=1e-9, abs_tol=1e-10):
            continue
        total = round(low) + round(high)
        for j in range(minimum, n-minimum+1):
            # For a sign oriented to make the covariance positive,
            # gain = (ones_on_high - j*total/n)^2 / (1+j*(n-j)/n).
            x = j*total/n + sqrt(gb*(1+j*(n-j)/n))
            if abs(x-round(x)) <= 1e-7 and max(0, total+j-n) <= round(x) <= min(total, j):
                return True
    return False


def _screen(key, row, original):
    base = original["records"]["all"]
    old_rule = original["traces"]["all"]["rule"]
    width = base["features"]
    n = min(24576, base["retained"]-base["n_valid"])
    a, b = (row["screens"][m] for m in NEW)
    require(a.keys() == b.keys() == {"top", "runner", "first", "second", "removed", "means"}
            and all(a[k] == b[k] for k in a.keys()-{"means"}) and b["means"] is None,
            (key, "229 two matching marginal screens"))
    top, runner = a["top"], a["runner"]
    first, second = a["first"], a["second"]
    if top is None:
        require(runner is old_rule is None and first == second == 0., (key, "229 no expert pair"))
    else:
        for sign in (top, runner):
            _sign(key, sign, width)
        require(n >= 128 and top["column"] != runner["column"]
                and 0 < second <= first <= n*n/(4*n+16)+1e-8, (key, "229 ordered sign gains"))
        if old_rule is not None:
            require(top == old_rule["left"] and runner == old_rule["right"],
                    (key, "229 changed original experts"))

    # For this panel the registry has at least four groups per task. Check
    # directly that every above-threshold case actually had a removal.
    changed = first > 4*second
    if changed:
        require(type(a["removed"]) is int and a["removed"] == top["column"]
                and base["groups"] >= 4 and _means_possible(n, first, second, a["means"]),
                (key, "229 threshold, dominant column or binary stratum means"))
    else:
        require(a["removed"] is a["means"] is None, (key, "229 unexpected removal"))
    for m in NEW:
        rule = row["proposals"][m]
        if not changed:
            require(rule == old_rule, (key, m, "229 fallback proposal"))
        if rule is not None:
            support, _ = ref._rule(rule, width, (*key, m))
            require(a["removed"] not in support, (key, m, "dominant column in auxiliary rule"))
    return changed


def _fit(key, r, trace, proposal, original):
    base = original["records"]["all"]
    ref.validate(r, key)
    ref._hashes(r, ref.HASHES, key)
    require(r.keys() == base.keys() and all(r.get(k) == base.get(k) for k in ref.DESIGN)
            and all(r["attribution"]["oracle"][unit]["changed"] ==
                    base["attribution"]["oracle"][unit]["changed"] for unit in ("groups", "columns"))
            and r["geometry"] is None and 0 <= r["shift"] < float("inf")
            and all(0 <= v < float("inf") for v in r["path_losses"]), (key, "229 fit pairing"))
    require(all(len(r[k]) == 6 and all(r[k][i] == base[k][i] for i in (0, 2, 3, 4, 5))
                for k in ref.PATH) and all(0 <= v <= 1 for v in r["weights"])
            and all(type(n) is type(end) is type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "229 five fixed paths or horizons"))
    close(fsum(r["weights"]), 1.)
    require(set(trace) == {"rule", "refit", "inner", "sequence"} and trace["rule"] == proposal,
            (key, "229 proposal mismatch"))
    if proposal is not None:
        require(ref._rule(trace["refit"], r["features"], key) ==
                ref._rule(proposal, r["features"], key), (key, "229 refit support or sign"))
    else:
        require(trace == original["traces"]["plain"] and
                prev._normalized(r) == prev._normalized(original["records"]["plain"]),
                (key, "229 no-rule fallback"))
    inner, seq = trace["inner"], trace["sequence"]
    require(type(inner) is type(seq) is list and len(inner) == r["evaluated"][1]
            and len(seq) == r["rounds"][1] and set(inner+seq) <= set(prev.ACTIONS["all"]),
            (key, "229 action names and counts"))
    custom = seq.count("switch") + seq.count("contrast")
    active, mass, below, z = r["gates"][1]
    require(custom <= r["aligned"][1] <= custom+seq[::4].count("next")
            and int(active) == active <= 85*seq.count("next") and int(below) == below
            and .5*(active-below)-1e-8 <= mass <= active-.5*below+1e-8
            and (seq.count("next") or (active, z) == (0, 0)), (key, "229 alignment or pruning"))
    plain = original["records"]["plain"]
    if set(inner) == {"next"}:
        require(r["curves_hash"] == plain["curves_hash"], (key, "229 plain validation curve"))
        if set(seq) == {"next"}:
            require(prev._normalized(r) == prev._normalized(plain), (key, "229 all next"))


def _points(rows, order, seeds, originals):
    panels = {t: (name, i) for name, members in order.items() for i, t in enumerate(members)}
    records, checks = {}, []
    for row, original in zip(rows, originals, strict=True):
        t, s = key = original["task"], original["seed"]
        panel, index = panels[t]
        base = original["records"]["all"]
        require(set(row) == {"task", "seed", "panel", "training_hash", "screens", "proposals",
                             "records", "traces"} and (row["task"], row["seed"], row["panel"]) == (t, s, panel)
                and row["training_hash"] == base["training_hash"]
                and set(row["screens"]) == set(row["proposals"]) == set(NEW), (key, "229 job grid"))
        changed = _screen(key, row, original)
        full = set(NEW) if changed else ({"residual"} if index % 10 == 0 else set())
        require(set(row["records"]) == set(row["traces"]) == full, (key, "229 full refit schedule"))
        for m in NEW:
            r = row["records"].get(m, base)
            if m in full:
                trace = row["traces"][m]
                _fit((*key, m), r, trace, row["proposals"][m], original)
                if not changed:
                    require(trace == original["traces"]["all"] and prev._normalized(r) == prev._normalized(base),
                            (key, m, "229 changed fallback"))
            records[t, s, m] = r
            checks.append(dict(task=t, seed=s, model=m, removed=row["screens"][m]["removed"],
                               full=int(m in full), delta=r["logloss"]-base["logloss"]))
        if changed and row["proposals"]["residual"] == row["proposals"]["exclude"]:
            require(row["traces"]["residual"] == row["traces"]["exclude"] and
                    prev._normalized(records[t, s, "residual"]) == prev._normalized(records[t, s, "exclude"]),
                    (key, "identical proposals must give identical competition"))
    require(len(records) == len(checks) == 432, "229 real coverage")
    _table(229, "screen", "task seed model", checks)

    # Controls, including original, enter the contrasts at 227 CSV precision.
    points = {}
    for previous in table(227, "tasks", 864):
        t, m = previous["task"], previous["model"]
        if m not in ("all", *prev.CONTROLS):
            continue
        if m == "all":
            m = "original"
        require(previous["panel"] == panels[t][0] and (t, m) not in points, (t, m, "227 control"))
        points[t, m] = dict(task=t, model=m, panel=previous["panel"],
                            **{k: float(previous[k]) for k in METRICS})
    for t, m in product(panels, NEW):
        points[t, m] = ref._point([records[t, s, m] for s in seeds[t]], m, panels[t][0])
    require(set(points) == set(product(panels, MODELS)) and len(points) == 756, "229 task coverage")
    _table(229, "tasks", "task model", list(points.values()))
    return points, checks


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factor = student(n-1, .975)/sqrt(n)
        for m in MODELS:
            avg = {k: mean(points[t, m][k] for t in tasks) for k in METRICS}
            means.append(dict(panel=panel, model=m, **avg))
        for metric, rival in product(METRICS, MODELS[1:]):
            diffs = [points[t, "residual"][metric]-points[t, rival][metric] for t in tasks]
            delta, width = mean(diffs), factor*stdev(diffs)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=delta,
                low=delta-width, high=delta+width,
                less=sum(v < -1e-12 for v in diffs), more=sum(v > 1e-12 for v in diffs))
    require(len(means) == 21 and len(effects) == 108, "229 summary grid")
    _table(229, "real_means", "panel model", means)
    primary = effects["all", "logloss", "original"]
    for row in table(229, "real_effects", 108):
        key = row["panel"], row["metric"], row["rival"]
        require(key in effects, (key, "229 duplicate or unexpected comparison"))
        expected = effects.pop(key)
        require(row.keys() == expected.keys(), (key, "229 comparison columns"))
        for k, v in expected.items():
            if type(v) is float:
                tol = 1e-10*(expected["high"]-expected["low"]) if k in ("low", "high") else 0.
                ok = isclose(float(row[k]), v, rel_tol=8e-12, abs_tol=tol+2e-15)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "229 incomplete real comparisons")
    return primary


def check_real(rows):
    """Check all 216 real paired jobs and all four real-data CSVs."""
    order, seeds, originals = _registry()
    points, checks = _points(rows, order, seeds, originals)
    primary = _summaries(points, order)
    changed = [r for r in checks if r["model"] == "residual" and r["removed"] is not None]
    controls = sum(r["full"] for r in checks if r["removed"] is None)
    affected = len({r["task"] for r in changed})
    print(f"229 real verified 216 jobs, {len(changed)} removals per mode on {affected} tasks, "
          f"{controls} fully refitted fallbacks, 432 screens, 756 task rows, 21 means and 108 contrasts.")
    print(f'Residual minus original log loss {primary["delta"]:+.9g} '
          f'[{primary["low"]:+.9g}, {primary["high"]:+.9g}]. '
          f'Lower on {primary["less"]}, higher on {primary["more"]}.')


if __name__ == "__main__":
    check_real(archive(229, 720)[:216])
