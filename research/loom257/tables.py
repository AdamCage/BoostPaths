"""One vote per task, component controls and matched categorical contrasts."""
import json
from statistics import mean

from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.loom257 import ledger as l
from research.loom257.ledger import require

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
            require(0 <= info["fields"] <= fields and info["fields"] <= 2*info["levels"]
                    and info["levels"] <= info["nodes"]
                    and info["raw"]+1.e-6 >= info["score"] >= 0, "Level counts or gain")
            require(0 <= info["evidence"] <= info["levels"] and len(info["digest"]) == 64,
                    "Evidence use")
            require(set(info["eligible"]) <= set(doc["meta"][t][j]["cats"]), "Invalid fields")
            if m != "flat":
                require(info["score"]+1.e-6 >= 2*info["raw"]/3 and
                        info["minimum"] >= 2/3-1.e-12, "Invalid smooth score")
            require(abs(2*info["tau"]*info["norm"]-info["paid"]) < 1.e-8, "Norm penalty")
            copies = info["copies"]
            if m not in ("offset", "flat"):
                require(copies["excess"] >= 0 and copies["distance"] >= 0 and
                        .9903472644261834*copies["upper"]-1.e-7 <= info["score"]
                        <= copies["upper"]-copies["distance"]+1.e-7, "Copy certificate")
            else:
                require(not copies, "Unexpected copy certificate")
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
            group[m] = compare([lookup[t, "loom", rule]["loss"]-lookup[t, m, rule]["loss"]
                                for t in tasks])
        correction = holm({m: group[m]["p"] for m in RIVALS})
        for m, result in group.items():
            out.append(dict(rule=rule, rival=m, **result, holm4=correction.get(m, "")))
    return out


def equivalent(fits, trials, t, j, other):
    left, right = fits[t, j, "loom"], fits[t, j, other]
    require(left["scores"] == right["scores"], "Unexpected effect on predictions")
    if other == "offset":
        for r in RULES:
            require(left["results"][r]["score"] == right["results"][r]["score"],
                    "Changed no-category mixture")
            a, b = [v["results"][r]["display"] for v in (left, right)]
            require(all(a[k] == b[k] for k in ("size", "top", "fixed10", "free10", "design")),
                    "Changed no-category explanation")
    else:
        require(dict(left, key=right["key"]) == right, "Unexpected pair effect")
    for x, y in zip(trials[t, j, "loom"]["paths"], trials[t, j, other]["paths"], strict=True):
        require(dict(x, params=y["params"]) == y, "Unexpected validation effect")


def mechanisms(tasks, primary, fits, trials):
    data = {(r["task"], r["method"]): r for r in primary if r["rule"] == "mean"}
    rows = []
    for t in tasks:
        fields = set()
        counts = []
        levels = uses = 0
        for j in range(3):
            cuts = fits[t, j, "loom"]["structure"]
            eligible, pairs = cuts[0]["eligible"], cuts[0]["pairs"]
            fields.update(eligible)
            counts.append(len(pairs))
            levels += sum(v["levels"] for v in cuts)
            uses += sum(v["uses"] for v in cuts)
            require(len(pairs) <= 18 and all(a < b and (a in eligible or b in eligible)
                                           for a, b in pairs), "Pair screen")
            for m in ("loom", "solo", "targets", "flat", "detached", "offset"):
                expected = [] if m in ("solo", "offset") else pairs
                for s in fits[t, j, m]["structure"]:
                    require(s["eligible"] == eligible and s["pairs"] == expected
                            and (expected or not s["uses"]) and 0 <= s["uses"] <= s["evidence"],
                            "Field set mismatch")
            if not pairs:
                for m in ("solo", "detached", "targets"):
                    equivalent(fits, trials, t, j, m)
            if not eligible:
                equivalent(fits, trials, t, j, "offset")
        row = dict(task=t, eligible=len(fields), pairs_min=min(counts), pairs_max=max(counts),
                   levels=levels, uses=uses)
        for key in ("loss", "mass90", "fixed10"):
            for m in ("solo", "detached", "targets", "offset", "flat"):
                row[f"{key}_loom_{m}"] = data[t, "loom"][key] - data[t, m][key]
        rows.append(row)
    return rows


def sensitivity(rows):
    eligible = [r for r in rows if r["eligible"]]
    pairs = [r for r in rows if r["pairs_max"]]
    require(len(eligible) == 7 and len(pairs) >= 4, "Unexpected field coverage")
    for group, cohort in [("all", rows), ("eligible", eligible), ("pairs", pairs),
                          ("eligible_ex_amazon", [r for r in eligible if r["task"] != "amazon"]),
                          ("pairs_ex_amazon", [r for r in pairs if r["task"] != "amazon"])]:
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
