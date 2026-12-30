"""Independent standard-library audit of 227, run with Python -BS.

The archived action sequences constrain the choices of nested competitions.
The validation curves and forecasts are stored as joint digests. Equality
can be checked directly, but regenerating a changed curve and checking every
training objective require the separate full replay.
"""
from hashlib import sha256
from itertools import combinations, product
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _json, _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import RESULTS, archive, close, require, student, table
from research.reuse223 import check as prev


PLAN = "b604b79f4ffb088895a9d2f4547e859b3bd9b88edfbbbee26b22ae881aae25ee"
ACTIONS = {"plain": ("next",), "pair": ("next", "pair"), "switch": ("next", "switch"),
           "all": ("next", "pair", "switch", "contrast")}
CONTROLS = ("scaled", *prev.LIBS)
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")


def _settings():
    require(_sha(227) == PLAN, "227 protocol changed")
    cfg = _protocol(227)
    _protocol(226)
    blob = (RESULTS/"226/runs.jsonl").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(blob).hexdigest() == _json(226, "manifest.json")["results/226/runs.jsonl"],
            "226 prefix journal")
    order, seeds, base = prev._inputs()
    require(cfg["order"] == order and cfg["cap"] == 768 and tuple(cfg["modes"]) == tuple(ACTIONS)
            and tuple(cfg["controls"]) == CONTROLS, "227 panels, recipes or budget")
    gates = archive(223, 216)
    steps = archive(226, 312)[:216]
    for key, g, v in zip(base, gates, steps, strict=True):
        info = g["info"]
        prev._decision(info, base[key], key)
        require(key == (g["task"], g["seed"]) == (v["task"], v["seed"]) and not v["synth"]
                and g["training_hash"] == v["training_hash"] == base[key]["training_hash"]
                and info["proposal"] == v["proposal"] and info["passed"] == v["passed"]
                and ("refit" not in info or info["refit"] == v["refit"])
                and v["n"] == base[key]["rounds"][1] and v["chosen_loss"] == base[key]["path_losses"][1],
                (key, "223 and 226 linkage"))
    require(sum(v["proposal"] is not None for v in steps) == 202, "227 proposal coverage")
    return order, seeds, base, steps


def _normalized(r):
    """Remove only labels and fields outside the scope of the common record."""
    core = {k: v for k, v in r.items() if k not in prev.EXTRAS}
    core.update(model="scaled", attribution=dict(r["attribution"], method="scaled"))
    return core


def _record(key, r, trace, base, step):
    mode = key[-1]
    prev.validate(r, key)
    prev._hashes(r, prev.HASHES, key)
    require(r.keys() == base.keys()-prev.EXTRAS and all(r.get(k) == base.get(k) for k in prev.DESIGN)
            and all(r["attribution"]["oracle"][u]["changed"] == base["attribution"]["oracle"][u]["changed"]
                    for u in ("groups", "columns")) and r["geometry"] is None
            and 0 <= r["shift"] < float("inf") and all(0 <= z < float("inf") for z in r["path_losses"]),
            (key, "schema, pairing or score"))
    require(all(len(r[k]) == 6 and all(r[k][i] == base[k][i] for i in (0, 2, 3, 4, 5))
                for k in prev.PATH) and all(0 <= w <= 1 for w in r["weights"])
            and all(type(n) is type(e) is type(c) is int and e >= 51 and 0 <= c <= n
                    for n, e, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)),
            (key, "unchanged five paths, patience or alignment"))
    close(fsum(r["weights"]), 1.)

    proposal = None if mode == "plain" else step["proposal"]
    final = None if mode == "plain" else step.get("refit")
    require(set(trace) == {"rule", "refit", "inner", "sequence"} and
            trace["rule"] == proposal and trace["refit"] == final, (key, "rule or nearest-grid transfer"))
    if proposal is not None:
        require(prev._rule(proposal, r["features"], key) == prev._rule(final, r["features"], key),
                (key, "refit support or orientation"))
    else:
        require(_normalized(r) == _normalized(base), (key, "plain or no-rule prediction changed"))
    allowed = ACTIONS["plain"] if proposal is None else ACTIONS[mode]
    inner, seq = trace["inner"], trace["sequence"]
    require(type(inner) is type(seq) is list and len(inner) == r["evaluated"][1]
            and len(seq) == r["rounds"][1] and all(x in allowed for x in inner+seq),
            (key, "action alphabet or clock"))
    # Switch and contrast allocate a fresh coordinate map. Pair reuses the
    # standard one. Ordinary second-path updates may align every fourth row
    # of the action trace starting at index zero.
    custom = seq.count("switch")+seq.count("contrast")
    require(custom <= r["aligned"][1] <= custom+seq[::4].count("next"), (key, "coordinate changes"))
    # Only ordinary depth-four steps have pruning statistics. Each has at
    # most 1+4+16+64 active parents. The count below .5 bounds total mass.
    active, mass, below, z = r["gates"][1]
    require(int(active) == active <= 85*seq.count("next") and int(below) == below
            and .5*(active-below)-1e-8 <= mass <= active-.5*below+1e-8
            and (seq.count("next") or (active, z) == (0, 0)), (key, "pruning mass or parent count"))
    matched = set()
    for stage, i in (("quarter", step["n"]//4), ("last", step["n"]-1)):
        point = step["points"][stage]
        if i < len(seq) and seq[:i].count("next") == i:
            # The refit prefix still equals the ordinary full-data path.
            require(point["iteration"] == i and seq[i] == min(allowed, key=point["train"].get),
                    (key, stage, "action differs from the matched prefix of 226"))
            if proposal is not None:
                matched.add(i)
    return len(matched)


def _coupling(key, a, b, records, histories):
    left, right = records[a], records[b]
    x, y = histories[a], histories[b]
    shared = set(ACTIONS[a]).intersection(ACTIONS[b])
    for phase in ("inner", "sequence"):
        # At a common state both modes evaluate shared actions identically
        # and break ties in the same order. Their first difference must
        # involve at least one action unavailable to the other.
        for i, (l, r) in enumerate(zip(x[phase], y[phase])):
            if l != r:
                require(l not in shared or r not in shared, (key, a, b, phase, i, "shared action priority"))
                break
        else:
            if phase == "inner":
                require(len(x[phase]) == len(y[phase]), (key, a, b, "different stopping times"))
    equal_curves = left["curves_hash"] == right["curves_hash"]
    if x["inner"] == y["inner"]:
        require(equal_curves, (key, a, b, "same inner steps changed validation curve"))
    if equal_curves:
        require(all(left[k] == right[k] for k in ("rounds", "evaluated", "path_losses", "weights")),
                (key, a, b, "inconsistent lengths or weights for identical curves"))
    if left["pred_hash"] == right["pred_hash"]:
        require(all(left[k] == right[k] for k in ("logloss", "auc", "brier")),
                (key, a, b, "same predictions gave different scores"))
    if x["sequence"] == y["sequence"]:
        require(all(left[k] == right[k] for k in ("gates", "aligned", "rounds")),
                (key, a, b, "changed refit diagnostics"))
        if equal_curves:
            require(_normalized(left) == _normalized(right), (key, a, b, "same fits gave different outputs"))


def _points(order, seeds, base, steps, rows):
    competing, stats, matched = {}, [], 0
    for key, step, row in zip(base, steps, rows, strict=True):
        t, s = key
        require(set(row) == {"task", "seed", "records", "traces"} and
                (row["task"], row["seed"]) == key and
                set(row["records"]) == set(row["traces"]) == set(ACTIONS), (key, "227 grid"))
        for mode in ACTIONS:
            record, trace = row["records"][mode], row["traces"][mode]
            matched += _record((t, s, mode), record, trace, base[key], step)
            competing[t, s, mode] = record
            stats.append(dict(task=t, seed=s, model=mode, rounds=record["rounds"][1],
                              weight=record["weights"][1],
                              **{k:trace["sequence"].count(k) for k in ACTIONS["all"]}))
        for a, b in combinations(ACTIONS, 2):
            _coupling(key, a, b, row["records"], row["traces"])
    require(len(competing) == len(stats) == 864, "227 fit coverage")
    _table(227, "choices", "task seed model", stats)

    # The 223 switch model is distinct from the 227 switch ablation.
    # Only the three fixed libraries and original scaled enter as controls.
    points = prev._controls(order)
    _table(223, "tasks", "task model", [*points.values(),
           *(dict(r, model="switch") for (t, m), r in points.items() if m == "scaled")])
    for panel, tasks in order.items():
        for t in tasks:
            for mode in ACTIONS:
                records = [competing[t, s, mode] for s in seeds[t]]
                points[t, mode] = prev._point(records, mode, panel)
            for k in METRICS:
                close(points[t, "plain"][k], points[t, "scaled"][k])
    require(len(points) == 864, "227 task grid")
    _table(227, "tasks", "task model", list(points.values()))
    return points, matched


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all":order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        scale = student(n-1, .975)/sqrt(n)
        for mode in (*CONTROLS, *ACTIONS):
            means.append(dict(panel=panel, model=mode, **{
                k:mean(points[t, mode][k] for t in tasks) for k in METRICS}))
        for k, rival in product(METRICS, (*CONTROLS, "pair", "switch")):
            d = [points[t, "all"][k]-points[t, rival][k] for t in tasks]
            center, radius = mean(d), scale*stdev(d)
            effects[panel, k, rival] = dict(panel=panel, metric=k, rival=rival, n=n, delta=center,
                                             low=center-radius, high=center+radius,
                                             less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    _table(227, "means", "panel model", means)
    require(len(effects) == 108 and len(means) == 24, "227 summary grid")
    primary = effects["all", "logloss", "scaled"]
    for row in table(227, "effects", len(effects)):
        key = row["panel"], row["metric"], row["rival"]
        require(key in effects, (key, "unexpected or repeated contrast"))
        ref = effects.pop(key)
        require(row.keys() == ref.keys(), (key, "contrast columns"))
        for k, v in ref.items():
            if type(v) is float:
                # The tables store 12 significant digits. Allow for distinct
                # implementations of the t quantile and cancellation near zero.
                tol = 1e-10*(ref["high"]-ref["low"]) if k != "delta" else 0.
                ok = isclose(float(row[k]), v, abs_tol=tol+2e-15, rel_tol=8e-12)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "227 incomplete contrast grid")
    return primary


def check227():
    order, seeds, base, steps = _settings()
    points, matched = _points(order, seeds, base, steps, archive(227, 216))
    result = _summaries(points, order)
    print("227 verified 216 plain replicas, 864 action traces, 864 task rows, "
          "24 means and 108 paired contrasts.")
    print(f"Checked {matched} decisions against matching ordinary prefixes from 226.")
    print(f'All minus scaled across {result["n"]} tasks, log loss {result["delta"]:+.9g} '
          f'[{result["low"]:+.9g}, {result["high"]:+.9g}]. '
          f'Lower on {result["less"]}, higher on {result["more"]}.')


if __name__ == "__main__":
    check227()
