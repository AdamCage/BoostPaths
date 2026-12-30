"""Audit 230 using only the archived journals and Python's standard library.

The plain fit must be identical to 227. For a changed fifth path the
records support checks on counts, objective descent, unchanged paths and
the assembled outputs. Reconstructing the coefficients, full validation
curves or the exact predictions from observations requires the replay.
"""
from itertools import combinations, product
from math import exp, fsum, isclose, isfinite, log, log1p, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.compete227 import check as prev
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, close, require, student, table
from research.reuse223 import check as ref


MODES = ("plain", "ridge", "smooth")
CONTROLS = ("scaled", *ref.LIBS)
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")
POSITION = 4
PASSES = 6


def _registry():
    cfg = _protocol(230)
    order, seeds, base, steps = prev._settings()
    require(cfg["order"] == order and cfg["cap"] == 768 and cfg["position"] == POSITION
            and cfg["passes"] == PASSES and tuple(cfg["modes"]) == MODES
            and tuple(cfg["controls"]) == CONTROLS, "230 panels, profiles or budget")
    original = archive(227, 216)
    # Verify both the 227 fits and their source tables before using controls.
    old, _ = prev._points(order, seeds, base, steps, original)
    controls = {key: v for key, v in old.items() if key[1] in CONTROLS}
    require(len(controls) == 432, "230 control grid")
    return order, seeds, original, controls


def _record(key, r, plain):
    if key[2] == "plain":
        require(r == plain, (key, "plain differs from 227"))
    ref.validate(r, key)
    ref._hashes(r, ref.HASHES, key)
    a, b = r["attribution"], plain["attribution"]
    require(r.keys() == plain.keys() and a.keys() == b.keys()
            and all(r.get(k) == plain.get(k) for k in ref.DESIGN)
            and all(a["oracle"][u]["changed"] == b["oracle"][u]["changed"]
                    for u in ("groups", "columns"))
            and r["geometry"] is None and 0 <= r["shift"] < float("inf")
            and all(0 <= z < float("inf") for z in r["path_losses"]), (key, "schema or inputs"))
    require(all(len(r[k]) == 6 and all(r[k][i] == plain[k][i] for i in (0, 1, 2, 3, 5))
                for k in ref.PATH) and all(0 <= w <= 1 for w in r["weights"])
            and all(type(n) is type(end) is type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "other paths, patience or alignment"))
    close(fsum(r["weights"]), 1.)
    # Slot 4 has only axis cuts. Its fanouts 4,4,2 imply at most 21 active
    # parents per tree. A probability below .5 contributes less than .5.
    count, mass, below, _ = r["gates"][POSITION]
    require(r["aligned"][POSITION] == 0 and int(count) == count <= 21*r["rounds"][POSITION]
            and int(below) == below and .5*(count-below)-1e-8 <= mass <= count-.5*below+1e-8,
            (key, "fifth path gate counts or mass"))


def _paired(key, a, b):
    if a["curves_hash"] == b["curves_hash"]:
        require(all(a[k] == b[k] for k in ("path_losses", "rounds", "evaluated", "weights")),
                (key, "identical curves, different selection"))
    if a["pred_hash"] == b["pred_hash"]:
        require(all(a[k] == b[k] for k in ("logloss", "auc", "brier")),
                (key, "identical predictions, different scores"))


def _softplus(b):
    return max(0., b) + log1p(exp(-abs(b)))


def _counts(key, plain, r):
    # The intercept uses a half-observation per class. Infer both integer
    # margins and evaluate the initial validation loss from their difference.
    total, valid = r["retained"], r["n_valid"]
    positives = []
    for part, n in (("inner", total-valid), ("full", total)):
        b = plain[part]["bias"]
        require(isfinite(b) and abs(b) <= log(2*n+1)+1e-12, (key, part, "plain intercept"))
        count = round((n+1)/(1+exp(-b))-.5)
        require(0 < count < n, (key, part, "class count"))
        close(b, log((count+.5)/(n-count+.5)))
        close(plain[part]["loss"][0], n*_softplus(b)-count*b)
        positives.append(count)
    inner, full = positives
    held = full-inner
    require(0 < held < valid and ("positives" not in r or
            full <= r["positives"] <= full+r["n_train"]-total), (key, "class counts after split"))
    b = plain["inner"]["bias"]
    close(plain["start_loss"], _softplus(b)-b*held/valid)
    return dict(inner=inner, full=full, valid=held)


def _phase(key, stage, info, base, n, positives, tables, width):
    plain = key[2] == "plain"
    require(set(info) == {"loss", "drift", "roughness", "rms", "active", "bias"}
            and type(tables) is type(info["active"]) is int and 0 <= tables == info["active"] <= width,
            (key, stage, "prefix schema or table count"))
    curve = info["loss"]
    require(type(curve) is list and len(curve) == (1 if plain else PASSES+1)
            and all(type(v) in (float, int) and 0 <= v < float("inf") for v in curve)
            and curve[0] == base["loss"][0], (key, stage, "objective values"))
    tol = 1e-10*(1.+curve[0])
    require(all(b <= a+tol for a, b in zip(curve, curve[1:])), (key, stage, "objective increased"))
    drift, rough, rms, bias = (info[k] for k in ("drift", "roughness", "rms", "bias"))
    require(all(type(v) in (float, int) and isfinite(v) for v in (drift, rough, rms, bias))
            and 0 <= drift <= 1e-10 and min(rough, rms) >= 0., (key, stage, "centering or norm"))
    if plain:
        require(tables == drift == rough == rms == 0., (key, stage, "plain prefix"))
        return
    if not tables:
        require(drift == rough == 0. and rms <= 1e-10, (key, stage, "empty prefix"))

    # Each intercept step is bounded by 4 and decreases the majorizer by
    # n*step^2/8. Cauchy yields the bound in terms of just the final bias.
    displacement = bias-base["bias"]
    require(abs(displacement) <= 4*PASSES+1e-10
            and curve[-1]+n*displacement**2/(8*PASSES) <= curve[0]+PASSES*tol,
            (key, stage, "intercept descent"))
    # For prefix effects g, E[g] is bounded by tables*drift. Jensen for
    # softplus and Cauchy on centered labels bound the empirical loss.
    p = positives/n
    data_loss = n*(_softplus(bias)-p*bias-sqrt(p*(1-p))*rms-tables*drift)
    # 4*||beta||^2 >= roughness, and E[g^2] <= tables*||beta||^2.
    # The ridge coefficient in the objective is 2. The smooth penalty
    # contributes at least another 4 per squared difference for K >= 3.
    penalty = 2*max(rough/4, rms**2/max(1, tables))
    if key[2] == "smooth":
        penalty += 4*rough
    require(curve[-1]+tol >= max(0., data_loss)+penalty, (key, stage, "loss or roughness bound"))


def _trace(key, r, trace, plain, counts):
    require(set(trace) == {"inner", "full", "tables", "inner_tables", "start_loss"},
            (key, "trace schema"))
    for phase, n, field in (("inner", r["retained"]-r["n_valid"], "inner_tables"),
                            ("full", r["retained"], "tables")):
        _phase(key, phase, trace[phase], plain[phase], n, counts[phase], trace[field], r["features"])
    start = trace["start_loss"]
    loss, length = r["path_losses"][POSITION], r["rounds"][POSITION]
    # At most 4 * .07 shift per boosting update, with 1-Lipschitz log loss.
    require(type(start) in (int, float) and 0 <= start < float("inf")
            and abs(loss-start) <= .28*length+1e-10, (key, "validation loss or step bound"))
    if trace["inner_tables"] == 0:
        b = trace["inner"]["bias"]
        close(start, _softplus(b)-counts["valid"]*b/r["n_valid"])
    return dict(task=key[0], seed=key[1], model=key[2], rounds=length, weight=r["weights"][POSITION],
                tables=trace["tables"], start_loss=start, path_loss=loss, rms=trace["full"]["rms"],
                roughness=trace["full"]["roughness"])


def _points(rows, order, seeds, originals, controls):
    points, records, choices = dict(controls), {}, []
    counts, full = {}, {}
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and set(row["records"]) == set(row["traces"]) == set(MODES), (key, "230 job order"))
        plain, traces = src["records"]["plain"], row["traces"]
        counts[key] = _counts(key, traces["plain"], plain)
        full[key] = [traces[m]["full"] for m in MODES]
        for mode in MODES:
            job = t, s, mode
            r = row["records"][mode]
            _record(job, r, plain)
            records[job] = r
            choices.append(_trace(job, r, traces[mode], traces["plain"], counts[key]))
        for a, b in combinations(MODES, 2):
            _paired((*key, a, b), records[t, s, a], records[t, s, b])
    require(len(records) == len(choices) == 648, "230 fit coverage")
    _table(230, "choices", "task seed model", choices)
    for panel, tasks in order.items():
        for t in tasks:
            a, b = seeds[t]
            left, right = records[t, a, "plain"], records[t, b, "plain"]
            if left["split_hash"] == right["split_hash"]:
                # These tasks remove training profiles only.
                require(counts[t, a]["valid"] == counts[t, b]["valid"], (t, "validation labels"))
            else:
                # The small sources vary the inner split but use an identical
                # full sample. Prefix estimation has no seed of its own.
                require(full[t, a] == full[t, b], (t, "prefix changed on identical full data"))
            for mode in MODES:
                points[t, mode] = ref._point([records[t, a, mode], records[t, b, mode]], mode, panel)
            for k in METRICS:
                close(points[t, "plain"][k], points[t, "scaled"][k])
    require(len(points) == 756, "230 task grid")
    _table(230, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 5)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, rival in product(METRICS, (*CONTROLS, "ridge")):
            d = [points[t, "smooth"][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 21 and len(effects) == 90, "230 summary grid")
    _table(230, "means", "panel model", means)
    primary = effects["all", "logloss", "scaled"]
    for row in table(230, "effects", len(effects)):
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
    require(not effects, "230 missing contrasts")
    return primary


def check_runs():
    """Verify every job against the 227 journal and recompute all four CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(230, 216), order, seeds, originals, controls)
    result = _summaries(points, order)
    print("230 verified 216 plain replicas, 648 choices, 756 task rows, "
          "21 means and 90 paired comparisons with both intervals.")
    print(f'Smooth minus scaled across {result["n"]} tasks, log loss {result["delta"]:+.9g} '
          f'[{result["low"]:+.9g}, {result["high"]:+.9g}], '
          f'adjusted [{result["adjlow"]:+.9g}, {result["adjhigh"]:+.9g}]. '
          f'Lower on {result["less"]}, higher on {result["more"]}.')


if __name__ == "__main__":
    check_runs()
