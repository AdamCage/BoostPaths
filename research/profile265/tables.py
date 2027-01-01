"""Reconstruct predictions, comparisons and interpretation summaries for study 265."""
import csv
from io import StringIO
from statistics import mean

from research.strand261 import tables as strand
from research.crest260 import tables as old
from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.weave262 import tables as earlier
from research.profile265 import ledger as l, checks
from research.profile265.ledger import require

METHODS = (*l.METHODS, *l.PREVIOUS)
EXACT, MEASURES = old.EXACT, old.MEASURES
BLOCKS = ("main", "joint", "frequency")
FIELDS = ("trees", "nodes", "selected", "multiple", "resumed", "slope", "variation",
          "coupling", "maximum", "gain", "extra", "cut_after", "cut_residual",
          "field_after", "field_residual")


def diagnostics(rows):
    details, calibration, resources = [], [], []
    for (t, j, arm), row in rows.items():
        fit = row["fit"]
        for i, d in enumerate(fit["structure"]):
            details.append(dict(task=t, fold=j, method=arm, setting=i, **{k: d[k] for k in FIELDS}))
        total = 0
        for side, h in enumerate(fit["halves"]):
            total += sum(v["kept"] for v in h["paths"])
            for k, s in h["fits"].items():
                name = {"bundle": arm, "late": "late", "tree": "bare"}[k]
                calibration.append(dict(task=t, fold=j, half=side, method=name, n=h["calibrate"],
                    groups=h["groups"], effective=s["effective"], full=s["weights"][-1],
                    restricted=sum(s["weights"][:-1]), beta=h["beta"], rms=fit["crossfit"]["rms"],
                    **dict(zip(BLOCKS, s["blocks"], strict=True)),
                    **{"corr_"+b: x for b, x in zip(BLOCKS, s["correction"], strict=True)},
                    b=s["b"], start=s["start"], value=s["value"], gap=s["gap"],
                    compile_error=s["compile_error"], merge_error=fit["outputs"][k]["merge"]))
        resources.append(dict(task=t, fold=j, method=arm, cpu=row["cpu"]*1.e-9,
                              retained_both=total, deployed=fit["deployed"]))
    return details, calibration, resources


def previous():
    generated = earlier.build()

    def subset(name):
        blob = (l.PARENT/name).read_bytes()
        require(blob == generated[name], "Reconstruction of "+name)
        return [r for r in csv.DictReader(StringIO(blob.decode())) if r["method"] in l.PREVIOUS]

    folds, games, cost = subset("folds.csv"), subset("games.csv"), subset("resources.csv")
    for row in folds:
        for name in (*MEASURES, *EXACT):
            if row[name] != "":
                row[name] = float(row[name])
    require(len(folds) == len(games) == len(cost) == len(l.PREVIOUS)*69, "Previous comparisons")
    return folds, games, cost


def build():
    doc, fits = checks.fits()
    folds, games, cost = previous()
    reference = l.read(l.PARENT/"evaluations.jsonl")
    full = l.read(l.EVAL)
    require(list(full) == l.keys(doc["meta"]), "New score coverage")
    for (t, j, arm), row in full.items():
        p = doc["meta"][t][j]["width"]
        expected = {arm, "late", "bare"} if arm == "profile" else {arm}
        require(set(row["results"]) == expected, "Missing policy")
        for k, item in row["results"].items():
            g = item["game"]
            require(g["design"] == reference[t, j]["results"]["weave"]["game"]["design"],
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
    for section, source in strand.panel(doc).items():
        for m in METHODS:
            group = [lookup[t, m] for t in source]
            stats.append(dict(panel=section, tasks=len(group), method=m,
                              **{k: mean(r[k] for r in group) if all(r[k] != "" for r in group) else ""
                                 for k in (*MEASURES, *EXACT)}))
        paired = {m: compare([lookup[t, "profile"]["loss"]-lookup[t, m]["loss"] for t in source])
                  for m in METHODS[1:]}
        adjusted = holm({m: paired[m]["p"] for m in l.LIBS}) if section == "all" else {}
        for m, r in paired.items():
            contrasts.append(dict(panel=section, rival=m, **r, holm3=adjusted.get(m, "")))
    for t, d in doc["meta"].items():
        def delta(m, key="loss"):
            return lookup[t, "profile"][key]-lookup[t, m][key]
        sol = [v for v in details if v["task"] == t and v["method"] == "profile"]
        slopes = [v for v in calibration if v["task"] == t and v["method"] == "profile"]

        def ratio(a, b):
            return sum(r[a] for r in sol)/max(1.e-20, sum(r[b] for r in sol))

        mechanism.append(dict(task=t, panel=d[0]["panel"], profile=lookup[t,"profile"]["loss"],
                         **{"vs_"+m: delta(m) for m in METHODS[1:]},
                         residual_vs_after=delta("after")-delta("residual"),
                         late_vs_bare=delta("bare")-delta("late"),
                         after_vs_defer=delta("defer")-delta("after"),
                         extra_fraction=ratio("extra", "gain"),
                         **{k: ratio(k, "selected") for k in ("coupling", "cut_after", "cut_residual",
                            "field_after", "field_residual")},
                         **{k+"_vs_"+m: delta(m, "exact_"+k) for m in ("residual", "after", "late", "bare")
                            for k in ("mass90", "fixed10", "free10", "relative")},
                         **{k: mean(v[k] for v in slopes) for k in ("full", "restricted", "beta", "rms", *BLOCKS)}))
    return {f"{name}.csv": to_csv(items) for name, items in dict(
        folds=folds, by_task=by_task, games=games, calibration=calibration, resources=resources+cost,
        mechanism=mechanism, growth=details, summary=stats, paired=contrasts).items()}


if __name__ == "__main__":
    for name, payload in build().items():
        l.save(l.OUT/name, payload)
        print(name, l.hash_file(l.OUT/name))
