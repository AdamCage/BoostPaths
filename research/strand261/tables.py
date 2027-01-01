"""Rebuild all real-panel estimates from locked records using only the standard library."""
from statistics import mean

from research.crest260 import tables as old
from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.strand261 import ledger as l, checks
from research.strand261.ledger import require

METHODS = (*l.METHODS, *l.PREVIOUS)
EXACT, MEASURES = old.EXACT, old.MEASURES
BLOCKS = ("main", "joint", "frequency")


def diagnostics(rows):
    details, calibration, resources = [], [], []
    for (t, j), row in rows.items():
        fit = row["fit"]
        bank = fit["dictionary"]
        for k, s in bank["fits"].items():
            active = [key for key, z in zip(bank["columns"], s["theta"], strict=True) if z > 0]
            m, f = s["components"], s["logistic"]
            info = dict(task=t, fold=j, method=k, groups=bank["groups"], prior=bank["prior"],
                        dictionary=len(bank["columns"]), eligible=m["eligible"], active=len(active),
                        cells=f["cells"], charge=m["charge"], component_gap=m["gap"],
                        logistic_gap=f["gap"], steps=f["steps"], objective=f["value"])
            info.update({name: sum(block == i for fields, block, size in active)
                         for i, name in enumerate(BLOCKS)})
            info.update({f"order_{i}": sum(len(a[0]) == i for a in active) for i in (1, 2, 3)})
            details.append(info)
        total = 0
        for side, h in enumerate(fit["halves"]):
            total += sum(v["kept"] for v in h["paths"])
            for k, s in h["fits"].items():
                calibration.append(dict(task=t, fold=j, half=side, method=k, n=h["calibrate"],
                        groups=h["groups"], effective=s["effective"], full=s["weights"][-1],
                        restricted=sum(s["weights"][:-1]), **dict(zip(BLOCKS, s["blocks"], strict=True)),
                        b=s["b"], start=s["start"], value=s["value"], gap=s["gap"],
                        compile_error=s["compile_error"], merge_error=fit["outputs"][k]["merge"]))
        resources.append(dict(task=t, fold=j, method="strand", cpu=row["cpu"]*1.e-9,
                              retained_both=total, deployed=fit["deployed"]))
    return details, calibration, resources


def panel(doc):
    tasks = doc["meta"]
    focus = ["amazon", "churn", "naticus", "us_accidents_severity"]
    large = [t for t, d in tasks.items() if all(max(v["levels"]+[0]) > 64 for v in d)]
    return dict(all=list(tasks), arena=[t for t, d in tasks.items() if d[0]["panel"] == "arena"],
                carte=[t for t, d in tasks.items() if d[0]["panel"] == "carte"],
                small=[t for t, d in tasks.items() if d[0]["width"] <= 10],
                wide=[t for t, d in tasks.items() if d[0]["width"] > 10],
                high=large, other=[t for t in tasks if t not in large],
                focus=focus, remaining=[t for t in tasks if t not in focus],
                reduced=[t for t in tasks if t not in ("amazon", "whisky")])


def build():
    doc, prior, fits = checks.fits()
    folds, games, cost = old.fold_rows(doc, prior)
    folds = [r for r in folds if r["method"] in l.PREVIOUS]
    games = [r for r in games if r["method"] in l.PREVIOUS]
    previous = l.read(l.OLD/"crest_evaluations.jsonl")
    full = l.read(l.EVAL)
    require(list(full) == l.keys(doc["meta"]), "New score coverage")
    for (t, j), row in full.items():
        p = doc["meta"][t][j]["width"]
        require(set(row["results"]) == set(l.METHODS), "Missing control")
        for k in l.METHODS:
            item = row["results"][k]
            g = item["game"]
            require(g["design"] == previous[t, j, "crest"]["results"]["crest"]["game"]["design"],
                    "Changed game rows or orders")
            display = old.compare_games(g, p, True)
            folds.append(dict(task=t, fold=j, method=k, **scores(item["score"]), **display))
            games.append(dict(task=t, fold=j, method=k, kind=g["kind"], fields=p,
                              error=g["error"], mae=g["mae"], cross=g["cross"], **display))
    by_task = aggregate(folds, ("task", "method"), MEASURES)
    exact = aggregate([r for r in folds if r["exact_mass90"] != ""], ("task", "method"), EXACT)
    lookup = {(r["task"], r["method"]): r for r in by_task}
    for r in exact:
        lookup[r["task"], r["method"]].update({k: r[k] for k in EXACT})
    for r in by_task:
        for k in EXACT:
            r.setdefault(k, "")
    details, calibration, resources = diagnostics(fits)
    stats, contrasts, mechanism = [], [], []
    for section, source in panel(doc).items():
        for m in METHODS:
            group = [lookup[t, m] for t in source]
            stats.append(dict(panel=section, tasks=len(group), method=m,
                              **{k: mean(r[k] for r in group) if all(r[k] != "" for r in group) else ""
                                 for k in (*MEASURES, *EXACT)}))
        paired = {m: compare([lookup[t, "strand"]["loss"]-lookup[t, m]["loss"] for t in source])
                  for m in METHODS[1:]}
        adjusted = holm({m: paired[m]["p"] for m in l.LIBS}) if section == "all" else {}
        for m, r in paired.items():
            contrasts.append(dict(panel=section, rival=m, **r, holm3=adjusted.get(m, "")))
    for t, d in doc["meta"].items():
        def delta(m, key="loss"):
            return lookup[t, "strand"][key]-lookup[t, m][key]
        sol = [v for v in details if v["task"] == t and v["method"] == "strand"]
        slopes = [v for v in calibration if v["task"] == t and v["method"] == "strand"]
        mechanism.append(dict(task=t, panel=d[0]["panel"], strand=lookup[t, "strand"]["loss"],
                         **{"vs_"+m: delta(m) for m in METHODS[1:]},
                         tree_vs_loss=lookup[t, "tree"]["loss"]-lookup[t, "loss"]["loss"],
                         **{k+"_vs_"+m: delta(m, "exact_"+k) for m in ("tree", "diagonal", "single")
                            for k in ("mass90", "fixed10", "free10", "relative")},
                         **{k: mean(v[k] for v in sol) for k in ("active", "cells", "order_2", "order_3")},
                         **{k: mean(v[k] for v in slopes) for k in ("full", "restricted", *BLOCKS)}))
    return {f"{name}.csv": to_csv(items) for name, items in dict(
        folds=folds, by_task=by_task, games=games, calibration=calibration, resources=resources+cost,
        mechanism=mechanism, components=details, summary=stats, paired=contrasts).items()}


if __name__ == "__main__":
    for name, payload in build().items():
        l.save(l.OUT/name, payload)
        print(name, l.hash_file(l.OUT/name))
