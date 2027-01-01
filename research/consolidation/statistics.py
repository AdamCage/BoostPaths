"""Frozen family-level analysis. Consumes fold scores only, never labels or predictions.

Input is one row per (mode, task, fold, method). A terminal failure must
carry its real fallback loss. Within each mode all methods must cover the
same tasks and folds. The upstream lock supplies the expected job roster.
"""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "decision_rule.yaml").read_bytes())
CUTS = json.loads((HERE / "panels.json").read_bytes())["slices"]
TIE = RULES["tie"]
METRICS = ("loss", "auc", "ap", "brier", "ece", "tail", "cpu", "wall", "p95", "rss")
FLAGS = ("temporal", "grouped", "categorical")


def _number(value):
    return float(value) if value is not None and value != "" else math.nan


def _flag(value):
    if value in (True, "True", "true", 1, "1"):
        return True
    if value in (False, "False", "false", 0, "0"):
        return False
    raise ValueError(f"Unknown boolean {value!r}")


def _mean(values):
    seq = [v for v in values if math.isfinite(v)]
    return math.fsum(seq) / len(seq) if seq else math.nan


def _aggregate(records, keys=METRICS):
    return {k: _mean(r[k] for r in records) for k in keys}


def _groups(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    return dict(sorted(groups.items()))


def _validate(rows, panel=None, expected=None):
    if not rows:
        raise ValueError("Empty score ledger")
    cells, geometry = {}, {}
    for raw in rows:
        r = dict(raw)
        if panel is not None and r.get("panel", panel) != panel:
            raise ValueError("Mixed panel")
        if not all(isinstance(r.get(k), str) and r[k].strip()
                   for k in ("mode", "method", "task", "family", "status")):
            raise ValueError("Missing task, family, mode, method or terminal status")
        for k in ("p", "fold"):
            x = _number(r.get(k))
            if not x.is_integer() or x < (1 if k == "p" else 0):
                raise ValueError(f"Invalid {k}")
            r[k] = int(x)
        for k in FLAGS:
            r[k] = _flag(r[k])
        key = (r["mode"], r["task"], r["fold"], r["method"])
        if key in cells:
            raise ValueError(f"Duplicate fold {key}")
        spec = tuple(r[k] for k in ("family", "p", *FLAGS))
        if geometry.setdefault(r["task"], spec) != spec:
            raise ValueError(f"Inconsistent source metadata {key}")
        for k in METRICS:
            x = _number(r.get(k))
            if math.isinf(x) or (k in ("loss", "cpu", "wall") and not math.isfinite(x)):
                raise ValueError(f"Invalid {k} for {key}, include the fallback result")
            if x < 0 or (k in ("auc", "ap", "brier", "ece") and x > 1):
                raise ValueError(f"Invalid {k} for {key}")
            r[k] = x
        cells[key] = r
    if expected is not None:
        jobs = list(expected)
        roster = set(jobs)
        if len(jobs) != len(roster) or roster != cells.keys():
            raise ValueError(f"Score ledger differs from lock: {len(roster - cells.keys())} missing, "
                             f"{len(cells.keys() - roster)} extra, {len(jobs) - len(roster)} duplicates")
    rows = [cells[k] for k in sorted(cells)]
    for mode, subset in _groups(rows, "mode").items():
        methods = _groups(subset, "method")
        jobs = {(r["task"], r["fold"]) for r in subset}
        for method, observed in methods.items():
            missing = jobs - {(r["task"], r["fold"]) for r in observed}
            if missing:
                raise ValueError(f"Missing folds in {mode}/{method}: {sorted(missing)}")
    return rows


def _task_rows(rows):
    tasks = []
    for method, records in _groups(rows, "method").items():
        for task, group in _groups(records, "task").items():
            meta = {k: group[0][k] for k in ("mode", "family", "p", *FLAGS)}
            tasks.append(dict(**meta, method=method, task=task, folds=len(group),
                              failures=sum(r["status"] != "ok" for r in group),
                              **_aggregate(group)))
    return tasks


def _family_rows(tasks):
    result = []
    by_family = _groups(tasks, "family")
    for family, members in by_family.items():
        row = []
        for method, group in _groups(members, "method").items():
            row.append(dict(mode=group[0]["mode"], family=family, method=method,
                            tasks=len(group), folds=sum(t["folds"] for t in group),
                            failures=sum(t["failures"] for t in group), **_aggregate(group)))
        # Average rank for ties within the registered numerical tolerance.
        for r in row:
            diff = [q["loss"] - r["loss"] for q in row]
            r["rank"] = 1 + sum(d < -TIE for d in diff) + (sum(abs(d) <= TIE for d in diff)-1)/2
        result.extend(row)
    return result


def _ranking(rows, families):
    by_method = _groups(families, "method")
    table = []
    for method, group in _groups(rows, "method").items():
        values = by_method[method]
        valid = [r for r in group if r["status"] == "ok"]
        counts = [_number(r.get("models")) for r in valid]
        table.append(dict(
            mode=group[0]["mode"], method=method, families=len(values),
            tasks=sum(r["tasks"] for r in values), folds=len(group),
            failures=len(group)-len(valid), failure_rate=1-len(valid)/len(group),
            **_aggregate(values, (*METRICS, "rank")),
            total_cpu=math.fsum(r["cpu"] for r in group),
            total_wall=math.fsum(r["wall"] for r in group),
            peak_rss=max((r["rss"] for r in valid if math.isfinite(r["rss"])), default=math.nan),
            models=_mean(counts),
            n_auc=sum(math.isfinite(r["auc"]) for r in group),
            n_ap=sum(math.isfinite(r["ap"]) for r in group),
            n_latency=sum(r["p95"] > 0 for r in valid),
            n_rss=sum(r["rss"] > 0 for r in valid),
        ))
    def comparable(row, cost):
        return (not row["failures"] and math.isfinite(row[cost])
                and (cost != "p95" or row["n_latency"] == row["folds"]))
    for a in table:
        for cost in ("cpu", "p95"):
            a["pareto_"+cost] = (comparable(a, cost) and not any(
                comparable(b, cost) and b[cost] <= a[cost] and b["loss"] <= a["loss"]
                and (b[cost] < a[cost] or b["loss"] < a["loss"]) for b in table))
    return sorted(table, key=lambda a: (a["loss"], a["method"]))


def _frequency_matrix(n):
    # The same draws for every pair. A block always contains all tasks of one family.
    rng = np.random.default_rng(RULES["seed"])
    counts = rng.multinomial(n, np.full(n, 1/n), size=RULES["resamples"])
    return counts.astype(float) / n


def _pvalue(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def _sensitivity(d, names):
    order = np.argsort(d, kind="stable")
    result = {"best_family": names[order[0]], "best": d[order[0]],
              "worst_family": names[order[-1]], "worst": d[order[-1]]}
    for k in (1, 2):
        for bound, removed in (("low", order[-k:]), ("high", order[:k])):
            key = f"without{k}_{bound}"
            if len(d) > k:
                # The two smallest/largest values attain the exact extrema over all deletions.
                result[key] = (math.fsum(d) - math.fsum(d[removed])) / (len(d)-k)
                result[key+"_omit"] = "|".join(names[i] for i in removed)
            else:
                result[key] = math.nan
                result[key+"_omit"] = ""
    return result


def _signs(d):
    w, l = int((d < -TIE).sum()), int((d > TIE).sum())
    return dict(wins=w, ties=len(d)-w-l, losses=l, sign_p=_pvalue(w, l))


def _pairs(families, tasks, ranking, panel, frequencies):
    config = RULES.get(panel, {})
    tail = config.get("alpha", .05) / config.get("bonferroni", 1)
    groups = _groups(families, "method")
    methods = list(groups)
    names = [r["family"] for r in groups[methods[0]]]
    n = len(names)
    quality = np.array([[r["loss"] for r in rr] for rr in groups.values()])
    latency = np.array([[r["p95"] for r in rr] for rr in groups.values()])
    task_groups = _groups(tasks, "method")
    task_names = [r["task"] for r in task_groups[methods[0]]]
    task_loss = np.array([[r["loss"] for r in rr] for rr in task_groups.values()])
    info = {r["method"]: r for r in ranking}
    # Avoid a (samples × methods × methods) cube. One block per reference.
    ok = np.array([info[m]["n_latency"] == info[m]["folds"] for m in methods])
    for j, ref in enumerate(methods):
        ratio = np.full_like(latency, np.nan)
        if ok[j]:
            ratio[ok] = latency[ok] / latency[j]
        d = quality - quality[j]
        td = task_loss - task_loss[j]
        if n >= 2:
            bootstrap = d @ frequencies.T
            lo, hi, upper = np.quantile(bootstrap, [.025, .975, 1-tail], axis=1, overwrite_input=True)
            ratio_upper = np.quantile(ratio @ frequencies.T, 1-tail, axis=1, overwrite_input=True)
        for i, method in enumerate(methods):
            if i == j:
                continue
            a, b = info[method], info[ref]
            yield dict(mode=a["mode"], candidate=method, reference=ref, families=n,
                       tasks=len(task_names), mean=float(d[i].mean()), median=float(np.median(d[i])),
                       sd=float(d[i].std(ddof=1)) if n >= 2 else math.nan,
                       low=lo[i] if n >= 2 else math.nan, high=hi[i] if n >= 2 else math.nan,
                       upper=upper[i] if n >= 2 else math.nan, upper_level=1-tail,
                       **_signs(d[i]), **_sensitivity(d[i], names),
                       mean_task=float(td[i].mean()), worst_task=task_names[int(td[i].argmax())],
                       worst_task_delta=float(td[i].max()), failures=a["failures"],
                       reference_failures=b["failures"], cpu_delta=a["cpu"]-b["cpu"],
                       cpu_ratio=a["cpu"]/b["cpu"] if b["cpu"] else math.nan,
                       p95_ratio=float(ratio[i].mean()),
                       p95_upper=ratio_upper[i] if n >= 2 else math.nan)


def _slices(tasks):
    groups = defaultdict(list)
    for t in tasks:
        lower = 1
        for cutoff in CUTS:
            if t["p"] <= cutoff:
                groups[f"p={lower}-{cutoff}"].append(t)
                break
            lower = cutoff+1
        else:
            groups[f"p>{CUTS[-1]}"].append(t)
        for k in FLAGS:
            groups[f"{k}={int(t[k])}"].append(t)
    for name, members in sorted(groups.items()):
        for method, group in _groups(_family_rows(members), "method").items():
            yield dict(mode=group[0]["mode"], slice=name, method=method,
                       families=len(group), tasks=sum(r["tasks"] for r in group),
                       failures=sum(r["failures"] for r in group),
                       **_aggregate(group, (*METRICS, "rank")))


def _frontier(rows, ranking):
    """Descriptive D only. Cheapest observed feasible CPU at the reference budget loss."""
    jobs = {mode: {(r["task"], r["fold"]) for r in subset}
            for mode, subset in _groups(rows, "mode").items()}
    if "budget" not in jobs:
        return
    measured = [r for r in ranking if r["mode"] in ("short", "budget", "long")
                and jobs[r["mode"]] == jobs["budget"]]
    for ref in measured:
        if ref["mode"] != "budget" or ref["failures"]:
            continue
        for candidate, points in _groups(measured, "method").items():
            feasible = [p for p in points if not p["failures"] and p["loss"] <= ref["loss"]+TIE]
            best = min(feasible, key=lambda p: (p["cpu"], p["loss"], p["mode"]), default=None)
            yield dict(candidate=candidate, reference=ref["method"], target=ref["loss"],
                       reference_cpu=ref["cpu"], feasible=len(feasible),
                       mode=best["mode"] if best else "", loss=best["loss"] if best else "",
                       cpu=best["cpu"] if best else "",
                       cpu_ratio=best["cpu"]/ref["cpu"] if best and ref["cpu"] else "")


def _write(out, name, rows, panel):
    if not rows:
        if name != "pairs.csv":
            raise ValueError("Missing summary " + name)
    with tempfile.NamedTemporaryFile(mode="w", dir=out, encoding="utf-8", newline="",
                                     delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=["panel", *(rows[0] if rows else ("mode","candidate","reference"))], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            values = {k: ("" if not math.isfinite(v) else format(v, ".15g"))
                      if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
            writer.writerow(dict(panel=panel, **values))
    os.replace(handle.name, out / name)


def summarize(rows, panel, out, *, expected=None):
    """Report each mode independently, optionally checking locked (mode, task, fold, method) keys."""
    rows = _validate(list(rows), panel, expected)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    matrices = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for mode, subset in _groups(rows, "mode").items():
            tasks = _task_rows(subset)
            families = _family_rows(tasks)
            ranking = _ranking(subset, families)
            n = ranking[0]["families"]
            if n not in matrices:
                matrices[n] = _frequency_matrix(n)
            tables["tasks"].extend(tasks)
            tables["families"].extend(families)
            tables["ranking"].extend(ranking)
            tables["pairs"].extend(_pairs(families, tasks, ranking, panel, matrices[n]))
            tables["slices"].extend(_slices(tasks))
            # The common-success panel is secondary. Its denominator is explicit even if empty.
            failed = {(r["task"], r["fold"]) for r in subset if r["status"] != "ok"}
            common = [r for r in subset if (r["task"], r["fold"]) not in failed]
            good = _groups(_family_rows(_task_rows(common)), "method")
            for r in ranking:
                shared = good.get(r["method"], [])
                tables["coverage"].append(dict(
                    mode=mode, method=r["method"], folds=r["folds"], failures=r["failures"],
                    common_folds=sum(g["folds"] for g in shared),
                    common_tasks=sum(g["tasks"] for g in shared), common_families=len(shared),
                    common_loss=_mean(g["loss"] for g in shared)))
    if panel == "D":
        frontier = list(_frontier(rows, tables["ranking"]))
        if frontier:
            tables["frontier"] = frontier
    for name, records in tables.items():
        _write(out, name+".csv", records, panel)
    return tables["pairs"]


def select_c(rows, eligible=None, mode="budget"):
    """Return one eligible internal method. A failure is ineligible even with a good fallback."""
    subset = [r for r in _validate(list(rows), "D") if r["mode"] == mode]
    if not subset:
        raise ValueError(f"No {mode} results")
    if eligible is None:
        candidates = json.loads((HERE / "candidates.json").read_bytes())["candidates"]
        eligible = {r["id"]: r["models"] for r in candidates if r["eligible"]}
    if not isinstance(eligible, dict):
        eligible = dict.fromkeys(eligible, math.inf)
    ranking = _ranking(subset, _family_rows(_task_rows(subset)))
    missing = set(eligible) - {r["method"] for r in ranking}
    if missing:
        raise ValueError(f"Missing candidates {sorted(missing)}")
    choices = [r for r in ranking if r["method"] in eligible and r["failures"] == 0]
    if not choices:
        raise ValueError("No eligible method completed every fold")
    within = choices[0]["loss"] + RULES["D"]["within"]
    contenders = [r for r in choices if r["loss"] <= within]
    if any(r["n_latency"] != r["folds"] or r["n_rss"] != r["folds"] for r in contenders):
        raise ValueError("Incomplete tie-break measurements")
    def key(r):
        models = r["models"] if math.isfinite(r["models"]) else eligible[r["method"]]
        return r["p95"], r["peak_rss"], models, r["method"]
    return min(contenders, key=key)["method"]


def _lookup(pairs, candidate, reference, mode):
    selected = [r for r in pairs if r["mode"] == mode and r["candidate"] == candidate
                and r["reference"] == reference]
    if len(selected) != 1:
        raise ValueError(f"Expected one comparison for {candidate}, {reference}, {mode}")
    return selected[0]


def decide_s(pairs, c, u, mode="budget"):
    """A single, simultaneous, one-sided decision. Identity needs no fabricated contrast."""
    if c == u:
        return c
    s = RULES["S"]
    r = _lookup(pairs, u, c, mode)
    valid = (int(r["families"]) >= 2 and int(r["failures"]) <= s["max_failures"]
             and int(r["reference_failures"]) <= s["max_failures"]
             and _number(r["worst"]) <= s["max_family_regression"]
             and _number(r["upper_level"]) >= 1-s["alpha"]/s["bonferroni"]-1e-14)
    quality = (_number(r["mean"]) <= s["loss_max"]
               and _number(r["upper"]) < s["upper_max_exclusive"])
    efficiency = (_number(r["upper"]) < s["efficiency_loss_upper_exclusive"]
                  and _number(r["p95_upper"]) <= s["p95_ratio_upper"])
    return u if valid and (quality or efficiency) else c


def power_plan(pairs, winner, mode="budget"):
    """Normal-approximation planning only. Use D dispersion before opening H."""
    h = RULES["H"]
    z = NormalDist().inv_cdf(1-h["alpha"]/h["bonferroni"]) + NormalDist().inv_cdf(h["power"])
    studies = {}
    for method in h["primary"]:
        r = _lookup(pairs, winner, method, mode)
        sd = _number(r["sd"])
        if not math.isfinite(sd) or sd <= 0:
            raise ValueError(f"Unusable D dispersion for {method}")
        studies[method] = dict(sd=sd, required=max(2, math.ceil((sd*z/h["effect"])**2)))
    return dict(required=max(t["required"] for t in studies.values()), z=z, comparisons=studies)


def decide_h(pairs, winner, mode="budget", required=None):
    """Report quality only. Absence of a prospective size plan cannot authorize a claim."""
    h = RULES["H"]
    results = {}
    for method in h["primary"]:
        r = _lookup(pairs, winner, method, mode)
        results[method] = (
            int(r["families"]) >= 2 and int(r["failures"]) <= h["max_failures"]
            and int(r["reference_failures"]) <= h["max_failures"]
            and _number(r["upper_level"]) >= 1-h["alpha"]/h["bonferroni"]-1e-14
            and _number(r["mean"]) <= h["practical"]
            and _number(r["upper"]) < h["upper_max_exclusive"])
    sizes = {int(_lookup(pairs, winner, method, mode)["families"]) for method in results}
    if len(sizes) != 1:
        raise ValueError("Different confirmation denominators")
    descriptive = required is None or required < 2 or sizes.pop() < required
    passed = all(results.values())
    return dict(passed=passed, descriptive_only=descriptive,
                superiority=passed and not descriptive, comparisons=results)
