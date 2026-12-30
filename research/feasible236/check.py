"""Audit 236 without training models or importing numerical libraries.

Validate the recorded confirmation designs and both exact tests. The
archives cannot identify the original search rows or refit the thresholds.
Checking the generation of candidates from observations requires replay.
"""
from itertools import combinations, product
from math import comb, fsum, isclose, log, prod, sqrt, ulp
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.conditional235 import check as prev
from research.conditional235.verify import STAMP as PREVIOUS
from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, require, student, table
from research.lattice231.check import _choice, _record
from research.reuse223.check import _point
from research.start230.check import _paired


MODES = ("conditional", "repair", "contrast", "multi")
CONTROLS = ("pure", "catboost", "lightgbm", "xgboost")
RIVALS = (*MODES[:-1], *CONTROLS)
PHASES = ("inner", "full")
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")


def _references():
    require(_sha(235) == PREVIOUS, "235 protocol changed")
    order, seeds, originals, controls = prev._registry()
    records = archive(235, 216)
    prior = prev._points(records, order, seeds, originals, controls)
    prev._summaries(prior, order)
    # The runner reads the controls from the CSV with twelve significant digits.
    points = {}
    for row in table(235, "tasks", 756):
        t, m = key = row["task"], row["model"]
        if m in CONTROLS:
            points[key] = dict(task=t, model=m, panel=row["panel"],
                               **{k: float(row[k]) for k in METRICS})
    require(points.keys() == set(product(seeds, CONTROLS)), "236 control grid")
    return order, seeds, records, points


def _feasible(counts):
    """Direct sum of products, stopping as soon as the bound is met."""
    total = 0
    for j in range(min(counts)+1):
        total += prod(comb(n, j) for n in counts)
        if total >= 200:
            return True
    return False


def _registry():
    cfg = _protocol(236)
    paths = {"research/feasible236/" + f for f in ("run.py", "truth.py", "plan.md")}
    paths.update({"results/235/manifest.json", "results/235/protocol.json", "results/235/runs.jsonl",
                  "results/235/tasks.csv", "research/conditional235/run.py",
                  "research/collision234/game.py", "research/collision234/run.py"})
    paths.update("src/boostpaths/feasible_paths/" + f + ".py" for f in
                 ("__init__", "model", "search", "score"))
    order, seeds, records, points = _references()
    require(cfg["files"].keys() == paths and cfg == dict(
        order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
        position=3, alpha=.005, comparisons=7, files=cfg["files"]), "236 design or sources")
    return order, seeds, records, points


def _evidence(n, z):
    """Fit the highest-order null by solving its zero log-odds contrast."""
    indices = range(len(n))
    odds = [i for i in indices if i.bit_count() & 1]
    total, events = sum(n), sum(z)
    rows, yes = sum(n[i] for i in odds), sum(z[i] for i in odds)
    delta = yes*total-rows*events
    if not delta:
        return 0., 0., 0
    direction = 1 if delta > 0 else -1
    marginal = 2*fsum(v*log((v*total)/(row*col))
                      for row, y in ((rows, yes), (total-rows, events-yes))
                      for v, col in ((y, events), (row-y, total-events)) if v)
    # Orient all the cells so that the tested contrast is a sum of logits.
    a = [z[i] if (i in odds) == (direction == 1) else n[i]-z[i] for i in indices]
    b = [n[i]-a[i] for i in indices]
    if prod(a) <= prod(b):
        return marginal, 0., direction
    low, high = 0., float(min(a))
    for _ in range(64):
        t = (low+high)*.5
        if t == low or t == high:
            break
        if fsum(log((u-t)/(v+t)) for u, v in zip(a, b)) > 0:
            low = t
        else:
            high = t
    # Compute deviance directly from observed and constrained fitted cells.
    t = low
    joint = 2*fsum(obs*log(obs/fit) for u, v in zip(a, b)
                   for obs, fit in ((u, u-t), (v, v+t)) if obs)
    return marginal, joint, direction


def _newton(n, z):
    total, events = sum(n), sum(z)
    odd = [i for i in range(len(n)) if i.bit_count() & 1]
    rows = sum(n[i] for i in odd)
    delta = total*sum(z[i] for i in odd)-rows*events
    return 4*delta**2*total/(4*events*(total-events)*rows*(total-rows)+3*total**3)


def _probes(key, u, original):
    mode = key[2]
    width, scores, refined = u["width"], u["scores"], u["refined"]
    visits, ok = u["probes"], u["feasible"]
    require(type(width) is int and width == original["width"] and len(scores) == len(refined) == 3
            and len(u["truncated"]) == 2 and type(u["anchor"]) is int
            and all(type(v) is int and v >= 0 for v in
                    (*scores, *refined, *u["truncated"], visits, ok)), (key, "proposal counts"))
    slots = (4, 2, 2) if mode == "multi" else (8,)
    pairs = original["scores"][0]
    require(scores[0] == pairs*len(slots) and refined[0] == sum(min(pairs, v) for v in slots),
            (key, "pair scans or refinement slots"))
    if mode != "multi":
        require(scores == original["scores"] and u["truncated"] == original["truncated"],
                (key, "different median-grid shortlist counts"))
    for k in (3, 4):
        count, capped = scores[k-2], u["truncated"][k-3]
        limits = [(j, comb(width-j-1, k-2)) for j in range(1, width-1)]
        require(32*capped <= count <= 160*sum(j*min(32, cap) for j, cap in limits)
                and capped <= 160*sum(j for j, cap in limits if cap > 32)
                and count+capped <= 160*comb(width, k)
                and int(count > 0) <= refined[k-2] <= count
                and refined[k-2] <= sum(min(slot, comb(width, k)) for slot in slots),
                (key, k, "collision counts or slots"))
    # A probe visits the anchor, then at most two sweeps. For K <= 96
    # bins there are at most 73 alternate cuts satisfying the margin.
    upper = sum(v*(1+2*73*k) for k, v in enumerate(refined, 2))
    require(sum(refined) <= visits <= upper and ok <= visits, (key, "probe budget"))


def _proposal(key, u, test, original, rows, features):
    mode = key[2]
    extra = set("refined probes feasible anchor fit_counts fit_successes marginal interaction objective".split())
    require(u.keys() == original.keys() | extra and len(u["table"]) == 4
            and all(type(v) is int and v >= 0 for v in u["table"])
            and type(u["passed"]) is bool and type(u["direction"]) is int, (key, "screen schema"))
    _probes(key, u, original)
    k = len(u["fields"])
    n, z = u["fit_counts"], u["fit_successes"]
    if not k:
        require(not n and not z and not u["cuts"] and not any(u["table"])
                and u["direction"] == u["anchor"] == u["marginal"] == u["interaction"] ==
                u["gain"] == u["objective"] == 0 and u["tail"] == 1. and not u["passed"],
                (key, "no candidate"))
        return
    sample = min(rows, 24576)
    train = 2*sample//3
    require(2 <= k <= min(4, u["width"]) and len(u["cuts"]) == len(set(u["fields"])) == k
            and u["refined"][k-2] > 0 and u["feasible"] > 0 and sample >= 256
            and u["anchor"] in ((3, 5, 7) if mode == "multi" else (5,))
            and all(type(v) is int and 0 <= v < features for v in u["fields"])
            and all(type(v) is int and 0 <= v <= 83 for v in u["cuts"])
            and len(n) == len(z) == 1 << k and sum(n) == train
            and all(type(b) is type(a) is int and 0 <= a <= b for a, b in zip(z, n))
            and sum(u["table"]) == sample-train and _feasible(test["counts"]),
            (key, "design, cut or feasibility"))
    marginal, interaction, sign = _evidence(n, z)
    gain = _newton(n, z)
    objective = gain if mode == "repair" else min(marginal, interaction)
    require(sign != 0 and sign == u["direction"] and u["objective"] > 1e-10
            and u["objective"] == (u["gain"] if mode == "repair" else min(u["marginal"], u["interaction"])),
            (key, "direction or objective"))
    for f, expected in (("gain", gain), ("marginal", marginal), ("interaction", interaction),
                        ("objective", objective)):
        require(0 <= u[f] and isclose(u[f], expected, rel_tol=2e-10, abs_tol=5e-10),
                (key, f, u[f], expected))
    fisher = prev._fisher(*u["table"], sign)
    require(0 <= u["tail"] <= 1 and isclose(u["tail"], fisher, rel_tol=5e-11, abs_tol=ulp(0.))
            and u["passed"] == (u["tail"] <= .005) == (fisher <= .005),
            (key, "directional Fisher tail", u["tail"], fisher))


def _projection(tally, common, search):
    """Rows and successes by the shared tests in a fixed order."""
    screen = tally["screen"]
    if search:
        counts, successes = screen["fit_counts"], screen["fit_successes"]
    else:
        counts, successes = tally["conditional"]["counts"], tally["conditional"]["successes"]
    cuts = list(zip(screen["fields"], screen["cuts"]))
    masks = [1 << (len(cuts)-1-cuts.index(cut)) for cut in common]
    totals = [[0, 0] for _ in range(1 << len(masks))]
    for i, (n, z) in enumerate(zip(counts, successes, strict=True)):
        j = sum(1 << bit for bit, mask in enumerate(masks) if i & mask)
        totals[j][0] += n
        totals[j][1] += z
    return totals


def _margins(key, traces):
    for phase in PHASES:
        tables = [traces[m][phase] for m in MODES]
        require(tables[1]["screen"]["refined"] == tables[2]["screen"]["refined"],
                (key, phase, "different median-grid refinements"))
        # All searches use the same permutation of A and B. Shared cuts
        # imply identical margins even if the remaining fields differ.
        for left, right in combinations(tables, 2):
            a, b = left["screen"], right["screen"]
            if not (a["fields"] and b["fields"]):
                continue
            common = sorted(set(zip(a["fields"], a["cuts"])) & set(zip(b["fields"], b["cuts"])))
            require(_projection(left, common, False) == _projection(right, common, False),
                    (key, phase, "B margins", common))
            if (a["fields"], a["cuts"]) == (b["fields"], b["cuts"]):
                require(left["conditional"] == right["conditional"] and a["table"] == b["table"]
                        and a["direction"] == b["direction"], (key, phase, "B table or direction"))
            if "fit_counts" in a and "fit_counts" in b:
                require(_projection(left, common, True) == _projection(right, common, True),
                        (key, phase, "A margins", common))


def _phase(key, phase, r, tally, traces):
    t, s, m = key
    u, test = tally["screen"], tally["conditional"]
    if m != "conditional":
        rows = r["retained"]-(r["n_valid"] if phase == "inner" else 0)
        counts = test["counts"]
        require(sum(counts) <= 8192 and all(type(v) is int and v >= 0 for v in counts)
                and len(counts) == (1 << len(u["fields"]) if u["fields"] else 0),
                (key, phase, "confirmation design"))
        original = traces["conditional"][phase]["screen"]
        _proposal((*key, phase), u, test, original, rows, r["features"])
    # All four models apply exactly the 235 conditional test, then pool
    # the parity bit if the block wins. The helper also checks this usage.
    choice = prev._phase((t, s, "conditional"), phase, r, tally, u)
    return dict(choice, model=m, first=int(u["passed"]), anchor=u.get("anchor", 0),
                probes=u.get("probes", 0), feasible=u.get("feasible", 0))


def _coupling(key, row, src):
    # The 235 controls make it possible to detect changes even when both
    # new and archived conditional paths happen to reject a proposal.
    records = {**row["records"], "pure": src["records"]["pure"], "fold": src["records"]["fold"]}
    traces = {**row["traces"], "pure": src["traces"]["pure"], "fold": src["traces"]["fold"]}
    for m, ref in combinations(records, 2):
        a, b = records[m], records[ref]
        _paired((*key, m, ref), a, b)
        identical = True
        for phase in PHASES:
            u, v = traces[m][phase], traces[ref][phase]
            same_rule = _rule(u) == _rule(v)
            if not same_rule and (u["selected"] or v["selected"]):
                identical = False
                continue
            where = (*key, m, ref, phase)
            if phase == "inner":
                require(a["curves_hash"] == b["curves_hash"], (where, "changed validation path"))
            elif u["n"] != v["n"]:
                continue
            else:
                require(a["gates"] == b["gates"] and a["aligned"] == b["aligned"],
                        (where, "changed refit"))
            require(prev._summary(u) == prev._summary(v), (where, "different growth"))
            if same_rule:
                require(all(u[k] == v[k] for k in ("wins", "covered", "selected", "after")),
                        (where, "different branch counts"))
        if identical:
            canonical = dict(a, model=ref, attribution=dict(a["attribution"], method=ref))
            require(canonical == b, (key, m, ref, "different outputs for identical paths"))


def _rule(tally):
    screen = tally["screen"]
    decision = tally.get("conditional", screen)
    if decision and decision["passed"]:
        return screen["fields"], screen["cuts"]
    return None


def _points(rows, order, seeds, originals, controls):
    records, choices = {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and row["records"].keys() == row["traces"].keys() == set(MODES), (key, "236 grid"))
        require(all(row[k]["conditional"] == src[k]["conditional"] for k in ("records", "traces")),
                (key, "conditional differs from 235"))
        for mode in MODES:
            job = t, s, mode
            r, trace = row["records"][mode], row["traces"][mode]
            _record(job, r, src["records"]["pure"])
            records[job] = r
            require(trace.keys() == set(PHASES), (job, "trace phases"))
            history = {p: dict(prev._summary(trace[p]), proposals=0) for p in PHASES}
            _choice((t, s, "pure"), r, history)
            for phase in PHASES:
                choices.append(_phase(job, phase, r, trace[phase], row["traces"]))
        _margins(key, row["traces"])
        _coupling(key, row, src)
    require(len(records) == 864 and len(choices) == 1728, "236 fit coverage")
    _table(236, "choices", "task seed model phase", choices)
    points = dict(controls)
    for panel, tasks in order.items():
        for t, m in product(tasks, MODES):
            points[t, m] = _point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 864 and points.keys() == set(product(seeds, (*CONTROLS, *MODES))),
            "236 task grid")
    _table(236, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 7)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, rival in product(METRICS, RIVALS):
            d = [points[t, "multi"][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 24 and len(effects) == 126, "236 summary grid")
    _table(236, "means", "panel model", means)
    primary = [effects["all", "logloss", m] for m in RIVALS]
    for row in table(236, "effects", len(effects)):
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
    require(not effects, "236 missing contrasts")
    return primary


def check_runs():
    """Verify all 216 paired real-data jobs and all four real-data CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(236, 216), order, seeds, originals, controls)
    results = _summaries(points, order)
    print("236 verified 216 conditional replicas, 1728 real phases, "
          "864 task rows, 24 means and 126 paired comparisons.")
    for r in results:
        print(f'Multi minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')
    better = {r["rival"]: r["adjhigh"] < 0 for r in results}
    print(f'Adjusted upper bounds below zero against conditional {better["conditional"]}, '
          f'pure {better["pure"]}, all three libraries {all(better[m] for m in CONTROLS[1:])}.')


if __name__ == "__main__":
    check_runs()
