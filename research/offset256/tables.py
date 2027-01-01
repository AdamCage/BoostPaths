"""One vote per task, component controls and matched categorical contrasts."""
import json
from statistics import mean

from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.offset256 import ledger as l
from research.offset256.ledger import require

RULES = ("mean", "first", "best")
RIVALS = (*l.LIBS, "native")
N = 32


def fold_rows(doc, trials, lock, fits):
    require(list(fits) == l.keys(doc), "Evaluation keys")
    backgrounds = {}
    for key, row in fits.items():
        t, j, m = key
        fields = len(set(doc["meta"][t][j]["groups_x"]))
        rules = lock["choices"][t][j]["modes"][m]
        paths = trials[key]["paths"]
        require(row["key"] == list(key) and set(row["results"]) == set(rules)
                and len(row["scores"]) == len(paths), "Rule coverage")
        for value in row["scores"]:
            scores(value)
        require(len(row["structure"]) == (0 if m in l.LIBS else len(paths)), "Traces")
        for info in row["structure"]:
            require(0 <= info["fields"] <= fields and info["fields"] <= info["levels"] <= info["nodes"]
                    and info["raw"]+1.e-6 >= info["score"] >= 0, "Level counts or gain")
            require(0 <= info["evidence"] <= info["levels"] and len(info["digest"]) == 64,
                    "Evidence use")
            require(set(info["eligible"]) <= set(doc["meta"][t][j]["cats"]), "Invalid fields")
            if m in ("offset", "smooth"):
                require(info["score"]+1.e-6 >= 2*info["raw"]/3 and
                        info["minimum"] >= 2/3-1.e-12, "Invalid smooth score")
            if m not in l.LIBS:
                require(abs(2*info["tau"]*info["norm"]-info["paid"]) < 1.e-8, "Norm penalty")
        for r, ids in sorted(rules.items()):
            record = row["results"][r]
            value, game = record["score"], record["display"]
            require(value["loss"] <= mean(row["scores"][i]["loss"] for i in ids)+1.e-10,
                    "Convexity of log loss")
            if len(ids) == 1:
                require(value == row["scores"][ids[0]], "Single-model score")
            require(game["design"] == backgrounds.setdefault((t, j), game["design"])
                    and 0 <= game["error"] < (5.e-4 if m == "xgboost" else 1.e-8)
                    and N <= game["size"] <= N*fields and 0 <= game["active"] <= N
                    and 0 <= game["free10"] <= game["fixed10"] <= N
                    and game["fixed10"] <= game["fixed05"] <= N
                    and game["free10"] <= game["free05"] <= N, "Explanation checks")
            count = 1 if r == "first" else len(paths)
            cpu = sum(trials[key]["clocks"][0][:count])*1.e-9
            yield dict(task=t, fold=j, method=m, rule=r, **scores(value),
                       mass90=game["size"]/(N*fields), fixed10=game["fixed10"]/N,
                       free10=game["free10"]/N, fields=fields,
                       trees=sum(paths[i]["kept"] for i in ids), cpu=cpu,
                       attempts=count, error=game["error"])


def contrasts(tasks, primary, native):
    lookup = {(r["task"], r["method"], r["rule"]): r for r in primary + native}
    out = []
    for rule in RULES:
        group = {}
        for m in (*l.MODES[1:], "native"):
            group[m] = compare([lookup[t, "offset", rule]["loss"]-lookup[t, m, rule]["loss"]
                                for t in tasks])
        correction = holm({m: group[m]["p"] for m in RIVALS})
        for m, result in group.items():
            out.append(dict(rule=rule, rival=m, **result, holm4=correction.get(m, "")))
    return out


def mechanisms(tasks, primary, fits, trials):
    rows = []
    data = {(r["task"], r["method"]): r for r in primary if r["rule"] == "mean"}
    for t in tasks:
        fields = set()
        levels = evidence = 0
        for j in range(3):
            cuts = fits[t, j, "offset"]["structure"]
            eligible = cuts[0]["eligible"]
            fields.update(eligible)
            levels += sum(v["levels"] for v in cuts)
            evidence += sum(v["evidence"] for v in cuts)
            for m in ("offset", "encoded", "cold", "hard", "smooth", "bare"):
                expected = eligible if m in ("offset", "encoded", "cold") else []
                require(all(s["eligible"] == expected and (expected or not s["evidence"])
                            for s in fits[t, j, m]["structure"]), "Field set mismatch")
            if not eligible:
                for a, b in (("offset", "smooth"), ("encoded", "bare")):
                    left, right = fits[t, j, a], fits[t, j, b]
                    require(dict(left, key=right["key"]) == right, "Unexpected evidence effect")
                    for x, y in zip(trials[t, j, a]["paths"], trials[t, j, b]["paths"], strict=True):
                        require(dict(x, params=y["params"]) == y, "Unexpected validation effect")
        row = dict(task=t, eligible=len(fields), levels=levels, evidence=evidence)
        for key in ("loss", "mass90", "fixed10"):
            for a, b in (("offset", "smooth"), ("encoded", "bare"), ("offset", "cold"),
                         ("offset", "encoded"), ("smooth", "bare"), ("smooth", "hard")):
                row[f"{key}_{a}_{b}"] = data[t, a][key] - data[t, b][key]
        rows.append(row)
    return rows


def sensitivity(rows):
    eligible = [r for r in rows if r["eligible"]]
    require(len(eligible) == 7, "Unexpected field coverage")
    for group, cohort in [("all", rows), ("eligible", eligible),
                          ("eligible_ex_amazon", [r for r in eligible if r["task"] != "amazon"])]:
        for k in rows[0]:
            if k.startswith(("loss_", "mass90_", "fixed10_")):
                yield dict(cohort=group, n=len(cohort), contrast=k, **compare([r[k] for r in cohort]))


def build():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    lock = l.decisions(doc, trials)
    require(l.encode(lock) == l.LOCK.read_bytes(), "Selection lock")
    fits = l.read(l.FITS)
    folds = list(fold_rows(doc, trials, lock, fits))
    values = ("loss", "auc", "brier", "mass90", "fixed10", "free10", "fields", "trees", "cpu")
    primary = aggregate(folds, ("task", "method", "rule"), values)
    summary = aggregate(primary, ("method", "rule"), values)
    second = l.read(l.OUT/"native_evaluations.jsonl")
    supplement = json.loads((l.OUT/"native_protocol.json").read_bytes())
    require(supplement["meta"] == doc["meta"] and
            list(second) == [k for k in fits if k[2] == "catboost"], "Native comparison roles")
    rows = []
    for (t, j, m), v in second.items():
        for r, a in v["results"].items():
            b = fits[t, j, m]["results"][r]["score"]
            if not supplement["cats"][t]:
                require(abs(a["loss"]-b["loss"]) < 1.e-12, "Numeric CatBoost disagreement")
            rows.append(dict(task=t, method="native", rule=r, **scores(a), cat_numeric=b["loss"]))
    native = aggregate(rows, ("task", "method", "rule"), ("loss", "auc", "brier", "cat_numeric"))
    pairs = contrasts(sorted(doc["meta"]), primary, native)
    for v in aggregate(native, ("method", "rule"), ("loss", "auc", "brier")):
        summary.append({k: v.get(k, "") for k in summary[0]})
    effects = mechanisms(sorted(doc["meta"]), primary, fits, trials)
    return {name+".csv": to_csv(items) for name, items in
            [("folds", folds), ("by_task", primary), ("summary", summary),
             ("native", native), ("paired", pairs),
             ("mechanism", effects), ("sensitivity", list(sensitivity(effects)))]}


if __name__ == "__main__":
    for name, content in build().items():
        l.save(l.OUT/name, content)
        print(name, len(content.splitlines())-1)
