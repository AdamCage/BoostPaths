"""Aggregate independent sources equally, preserving trace and explanation checks."""
from statistics import mean

from research.carte258 import ledger as l
from research.carte258.ledger import require
from research.energy255.tables import aggregate, compare, holm, scores, to_csv

RULES = ("mean", "first", "best")
METRICS = ("loss", "auc", "brier", "mass90", "fixed10", "free10", "relative", "gap", "residual",
           "trees", "cpu")
RESTAURANTS = ("michelin", "zomato")


def fold_rows(doc, trials, lock, fits):
    require(list(fits) == l.keys(), "External coverage")
    common = {}
    for key, row in fits.items():
        task, j, m = key
        p = doc["meta"][task][j]["width"]
        rules = lock["choices"][task][j][m]
        paths = trials[key]["paths"]
        library = m.removeprefix("rank_") in l.LIBS
        require(set(row["results"]) == set(rules) and len(row["scores"]) == 6
                and len(row["structure"]) == (0 if library else 6), "Record dimensions")
        require(0 <= row["cross"] < 1.e-8 if m == "loom" else row["cross"] is None,
                "Exhaustive agreement")
        for value in row["scores"]:
            scores(value)
        for info in row["structure"]:
            require(0 <= info["fields"] <= p and 0 <= info["uses"] <= info["evidence"]
                    <= info["levels"] <= info["nodes"] and len(info["digest"]) == 64,
                    "Level counts")
            copies = info["copies"]
            require(abs(2*info["tau"]*info["norm"]-info["paid"]) < 1.e-8
                    and .9903472644261834*copies["upper"]-1.e-7 <= info["score"]
                    <= copies["upper"]-copies["distance"]+1.e-7, "Field history")
        for rule, ids in sorted(rules.items()):
            result = row["results"][rule]
            value, game = result["score"], result["display"]
            require(value["loss"] <= mean(row["scores"][i]["loss"] for i in ids)+1.e-10
                    and (len(ids) > 1 or value == row["scores"][ids[0]]), "Mixture consistency")
            ratio = game["residual"]/game["gap"] if game["gap"] > 1.e-10 else 1.
            require(game["design"] == common.setdefault((task, j), game["design"])
                    and all(len(game[k]) == 64 for k in ("design", "digest", "hybrid"))
                    and 0 <= game["error"] < 1.e-8 and 32 <= game["size"] <= 32*p
                    and 0 <= game["active"] <= 32 and 0 <= game["free10"] <= game["fixed10"] <= 32
                    and game["k"] == min(3, p-1) and min(game["gap"], game["residual"]) >= 0
                    and game["relative"] == ratio, "Explanation checks")
            count = 1 if rule == "first" else 6
            cpu = sum(trials[key]["clocks"][0][:count])*1.e-9
            yield dict(task=task, fold=j, method=m, rule=rule, **scores(value),
                       mass90=game["size"]/(32*p), fixed10=game["fixed10"]/32, free10=game["free10"]/32,
                       relative=ratio, gap=game["gap"], residual=game["residual"], fields=p,
                       k=game["k"], trees=sum(paths[i]["kept"] for i in ids), cpu=cpu,
                       error=game["error"], cross=row["cross"])


def contrasts(lookup):
    out = []
    for rule in RULES:
        group = {}
        for m in l.MODES[1:]:
            delta = {t: lookup[t, "loom", rule]["loss"]-lookup[t, m, rule]["loss"] for t in l.TASKS}
            rest = [v for k, v in delta.items() if k not in RESTAURANTS]
            joined = rest+[mean(delta[t] for t in RESTAURANTS)]
            group[m] = dict(**compare(delta.values()), joined=mean(joined), removed=mean(rest))
        adjusted = holm({m: group[m]["p"] for m in l.LIBS}) if rule == "mean" else {}
        for m, result in group.items():
            out.append(dict(rule=rule, rival=m, **result, holm3=adjusted.get(m, "")))
    return out


def mechanisms(lookup, fits):
    out = []
    for t in l.TASKS:
        traces = [r for j in range(3) for r in fits[t, j, "loom"]["structure"]]
        for j in range(3):
            main = fits[t, j, "loom"]
            for other in ("solo", "detached", "targets"):
                control = fits[t, j, other]
                for a, b in zip(main["structure"], control["structure"], strict=True):
                    require(b["pairs"] == ([] if other == "solo" else a["pairs"]), "Pair definition")
                if not main["structure"][0]["pairs"]:
                    require(main["results"] == control["results"] and main["scores"] == control["scores"]
                            and main["structure"] == control["structure"], "Negative control")
        out.append(dict(task=t, pairs=mean(len(a["pairs"]) for a in traces),
                        levels=sum(a["levels"] for a in traces), uses=sum(a["uses"] for a in traces),
                        models=sum(a["uses"] > 0 for a in traces),
                        **{m: lookup[t, "loom", "mean"]["loss"]-lookup[t, m, "mean"]["loss"]
                           for m in l.MODES[1:]}))
    return out


def build():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    lock = l.decisions(doc, trials)
    require(l.encode(lock) == l.LOCK.read_bytes(), "Selection lock")
    fits = l.read(l.FITS)
    folds = list(fold_rows(doc, trials, lock, fits))
    tasks = aggregate(folds, ("task", "method", "rule"), METRICS)
    summary = aggregate(tasks, ("method", "rule"), METRICS)
    lookup = {(r["task"], r["method"], r["rule"]): r for r in tasks}
    return {f"{name}.csv": to_csv(rows) for name, rows in dict(
        folds=folds, by_task=tasks, summary=summary, paired=contrasts(lookup),
        mechanism=mechanisms(lookup, fits)).items()}


if __name__ == "__main__":
    for name, data in build().items():
        l.save(l.OUT/name, data)
        print(name, l.hash_file(l.OUT/name))
