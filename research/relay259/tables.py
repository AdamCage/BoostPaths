"""One vote per task. Rebuild all model, selection and attribution summaries offline."""
from math import isfinite
from statistics import mean

from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.relay259 import common as c
from research.relay259.common import require

METHODS = (*c.CORE, *c.LIBS)
RULES = ("mean", "first", "best")
QUALITY = ("loss", "auc", "brier", "trees", "cpu")
DISPLAY = ("mass90", "fixed10", "free10", "relative", "residual", "active")
MEASURES = (*QUALITY, *DISPLAY)


def display(game, p):
    require(len(game["design"]) == len(game["digest"]) == len(game["hybrid"]) == 64
            and 0 <= game["error"] < 1.e-8 and game["k"] == min(3, p-1)
            and 0 <= game["free10"] <= game["fixed10"] <= 32 and 0 <= game["active"] <= 32
            and 32 <= game["size"] <= 32*p and min(game["gap"], game["residual"]) >= 0
            and game["relative"] == (game["residual"]/game["gap"] if game["gap"] > 1.e-10 else 1.),
            "Attribution summary")
    return dict(mass90=game["size"]/(32*p), fixed10=game["fixed10"]/32, free10=game["free10"]/32,
                relative=game["relative"], residual=game["residual"], active=game["active"]/32)


def check_gates(key, row, info):
    t, j, m = key
    expected = 0 if m in c.LIBS else 6
    require(len(row["structure"]) == expected, "Tree coverage")
    for slot, path in enumerate(row["structure"]):
        pairs = path["pairs"]
        require(0 <= path["levels"] <= path["nodes"] and len(path["digest"]) == 64
                and len(pairs) <= 18 and all(i < k and i in info["cats"] and k in info["cats"]
                                              for i, k in pairs), "Invalid model structure")
        if m not in ("sieve", "loose", "main"):
            require(not path["gates"], "Unexpected gate")
            continue
        count = 6 if max(info["levels"], default=0) >= 3 else 0
        require(len(path["gates"]) == count, "Calibration coverage")
        for split, gate in enumerate(path["gates"]):
            gain, gap, trace = gate["gain"], gate["gap"], gate["trace"]
            require(len(trace) == 2*len(pairs) and 0 <= gain and 0 <= gap
                    and isfinite(gap+gain) and gate["active"] == sum(v[4] > 0. for v in trace),
                    "Gate certificate")
            for idx, (score, price, h, bet, beta, margin) in enumerate(trace):
                require(0 <= price <= min(h, bet)+1.e-8 and 0 <= beta <= 1
                        and margin >= -gap-1.e-7 and (beta or margin == 0.), "Coordinate bounds")
            if m == "sieve" and not any(v[0] > v[1] for v in trace):
                require(gate["active"] == gain == 0, "Incorrect zero decision")
            yield dict(task=t, fold=j, method=m, slot=slot, split=split, deployed=int(split == 5),
                       pairs=len(pairs), active=gate["active"], gain=gain, gap=gap,
                       direct=sum(v[4] > 0 for v in trace[::2]), support=sum(v[4] > 0 for v in trace[1::2]),
                       less_than_range=sum(v[1] < v[2]-1.e-10 for v in trace),
                       min_removal=min((v[5] for v in trace if v[4] > 0), default=0.))


def summarize():
    tasks, records, scores_by_fold, display_rows, gates, samples = {}, {}, [], [], [], {}
    for arm in ("sieve", "libraries"):
        doc, trials, lock = c.locked(arm)
        fits = c.read(c.location(arm, "evaluations.jsonl"))
        require(list(fits) == c.keys(doc), "Incomplete evaluation")
        for key, row in fits.items():
            task, j, m = key
            info = doc["meta"][task][j]
            tasks[task] = info["panel"]
            p = info["width"]
            records[key] = row
            paths = trials[key]["paths"]
            require(set(row["results"]) == set(RULES) and len(row["scores"]) == 6
                    and len(row["raw"]) == 64, "Rule coverage")
            gates.extend(check_gates(key, row, info))
            for v in row["scores"]:
                scores(v)
            for rule in RULES:
                ids = lock["choices"][task][j][m][rule]
                value = row["results"][rule]
                require(value["loss"] <= mean(row["scores"][i]["loss"] for i in ids)+1.e-10
                        and (len(ids) > 1 or value == row["scores"][ids[0]]), "Mixture consistency")
                clock = trials[key]["clocks"][0]
                scores_by_fold.append(dict(task=task, fold=j, method=m, rule=rule, **scores(value),
                                           trees=sum(paths[i]["kept"] for i in ids),
                                           cpu=sum(clock[:1] if rule == "first" else clock)*1.e-9))
            game = row["display"]
            require(game["design"] == samples.setdefault((task, j), game["design"]) and
                    game["kind"] == ("exact" if p <= 10 else "sample"), "Game mismatch")
            measured = display(game, p)
            oracle = dict.fromkeys(DISPLAY, "")
            if m in c.LIBS:
                require(game["mae"] is game["cross"] is game["exact_display"] is None, "Oracle")
            elif p <= 10:
                require(0 <= game["mae"] <= game["cross"] < 1.e-8, "Enumeration check")
                oracle = measured
            else:
                require(0 <= game["mae"] <= game["cross"] and
                        game["exact_display"]["design"] == game["design"], "Paired oracle")
                oracle = display(game["exact_display"], p)
            display_rows.append(dict(task=task, fold=j, method=m, fields=p, kind=game["kind"],
                                     error=game["error"], **measured, mae=game["mae"], cross=game["cross"],
                                     **{"oracle_"+k: v for k, v in oracle.items()}))
    require(len(records) == 552 and len(tasks) == 23, "Coverage")
    for (t, j, m), row in records.items():
        if m != "sieve":
            continue
        matched = records[t, j, "main"]
        other = records[t, j, "loose"]
        for i, spec in enumerate(row["structure"]):
            require(spec["pairs"] == other["structure"][i]["pairs"], "Pair screen")
            for strict, loose in zip(spec["gates"], other["structure"][i]["gates"], strict=True):
                require([v[:4] for v in strict["trace"]] == [v[:4] for v in loose["trace"]],
                        "Proposal drift")
            if not any(g["active"] for g in spec["gates"]):
                require(row["scores"][i] == matched["scores"][i] and
                        spec["digest"] == matched["structure"][i]["digest"], "Zero-gate control")
    return tasks, scores_by_fold, display_rows, gates


def build():
    tasks, folds, games, gates = summarize()
    by_task = aggregate(folds, ("task", "method", "rule"), QUALITY)
    attr = aggregate(games, ("task", "method"), DISPLAY)
    d = {(r["task"], r["method"]): r for r in attr}
    for r in by_task:
        if r["rule"] == "mean":
            r.update({k: d[r["task"], r["method"]][k] for k in DISPLAY})
        else:
            r.update(dict.fromkeys(DISPLAY, ""))
    lookup = {(r["task"], r["method"], r["rule"]): r for r in by_task}
    panels = dict(all=list(tasks), arena=[t for t in tasks if tasks[t] == "arena"],
                  carte=[t for t in tasks if tasks[t] == "carte"],
                  exact=sorted({r["task"] for r in games if r["kind"] == "exact"}),
                  reduced=[t for t in tasks if t not in ("amazon", "whisky")])
    summary, contrasts = [], []
    for panel, source in panels.items():
        for rule in RULES:
            for m in METHODS:
                group = [lookup[t, m, rule] for t in source]
                summary.append(dict(panel=panel, tasks=len(group), method=m, rule=rule,
                                    **{k: mean(r[k] for r in group) if group[0][k] != "" else ""
                                       for k in MEASURES}))
            stats = {m: compare([lookup[t, "sieve", rule]["loss"]-lookup[t, m, rule]["loss"]
                                 for t in source]) for m in METHODS[1:]}
            adjusted = (holm({m: stats[m]["p"] for m in c.LIBS})
                        if panel == "all" and rule == "mean" else {})
            for m, result in stats.items():
                contrasts.append(dict(panel=panel, rule=rule, rival=m, **result,
                                      holm3=adjusted.get(m, "")))
    mechanisms = []
    for t in tasks:
        current = [r for r in gates if r["task"] == t and r["method"] == "sieve"]
        other = [r for r in gates if r["task"] == t and r["method"] == "loose"]
        final = [r for r in current if r["deployed"]]
        mechanisms.append(dict(task=t, pairs=sum(r["pairs"] for r in final),
                               calibrated=sum(r["active"] > 0 for r in current),
                               deployed=sum(r["active"] > 0 for r in final),
                               direct=sum(r["direct"] for r in final), support=sum(r["support"] for r in final),
                               loose=sum(r["active"] > 0 for r in other if r["deployed"]),
                               **{m: lookup[t, "sieve", "mean"]["loss"]-lookup[t, m, "mean"]["loss"]
                                  for m in METHODS[1:]}))
    return {f"{name}.csv": to_csv(rows) for name, rows in dict(
        folds=folds, by_task=by_task, games=games, gates=gates, mechanism=mechanisms,
        summary=summary, paired=contrasts).items()}


if __name__ == "__main__":
    for name, blob in build().items():
        c.save(c.OUT/name, blob)
        print(name, c.hash_file(c.OUT/name))
