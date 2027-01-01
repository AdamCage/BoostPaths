"""Reconstruct task-level estimates and exact paired inference from public logs."""
import csv
import io
import json
import math
from statistics import mean, median

from research.energy255 import ledger as l
from research.energy255.ledger import require

RULES = ("mean", "first", "best", "cpu", "cpu_best")
N = 32


def sign_p(wins, losses):
    n = wins + losses
    return min(1., sum(math.comb(n, k) for k in range(min(wins, losses)+1))*2/2**n)


def holm(ps):
    order = sorted(ps, key=ps.get)
    result, last = {}, 0.
    for i, k in enumerate(order):
        last = min(1., max(last, (len(order)-i)*ps[k]))
        result[k] = last
    return result


def compare(deltas):
    d = sorted(deltas)
    wins = sum(v < -1.e-12 for v in d)
    losses = sum(v > 1.e-12 for v in d)
    return dict(delta=mean(d), median=median(d), wins=wins, ties=len(d)-wins-losses,
                losses=losses, p=sign_p(wins, losses), low1=mean(d[:-1]), high1=mean(d[1:]),
                low2=mean(d[:-2]), high2=mean(d[2:]))


def scores(value):
    require(len(value["digest"]) == 64 and 0 <= value["loss"] < math.inf
            and 0 <= value["auc"] <= 1 and 0 <= value["brier"] <= 1, "Invalid score")
    return {k: value[k] for k in ("loss", "auc", "brier")}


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
            if m in ("energy", "dense"):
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
            budget = lock["choices"][t][j]["cap"]
            cost = l.costs(trials[key])
            count = (sum(x <= budget for x in cost) if r.startswith("cpu") else
                     1 if r == "first" else len(paths))
            yield dict(task=t, fold=j, method=m, rule=r, **scores(value),
                       mass90=game["size"]/(N*fields), fixed10=game["fixed10"]/N,
                       free10=game["free10"]/N, fields=fields,
                       trees=sum(paths[i]["kept"] for i in ids), cpu=cost[count-1]*1.e-9,
                       attempts=count, error=game["error"])


def aggregate(rows, keys, values):
    buckets = {}
    for r in rows:
        buckets.setdefault(tuple(r[k] for k in keys), []).append(r)
    return [dict(**dict(zip(keys, key)), **{v: mean(r[v] for r in bucket) for v in values})
            for key, bucket in buckets.items()]


def to_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def contrasts(tasks, primary, native):
    lookup = {(r["task"], r["method"], r["rule"]): r for r in primary + native}
    out = []
    for rule in RULES:
        group = {}
        for m in (*l.MODES[1:], "native"):
            if (tasks[0], m, rule) not in lookup:
                continue
            pairs = [(lookup[t, "energy", rule], lookup[t, m, rule]) for t in tasks]
            group[m] = compare([a["loss"]-b["loss"] for a, b in pairs])
        library = holm({m: group[m]["p"] for m in l.LIBS})
        four = holm({m: group[m]["p"] for m in (*l.LIBS, "subspace")}) if rule == "mean" else {}
        for m, result in group.items():
            out.append(dict(rule=rule, rival=m, **result,
                            holm3=library.get(m, ""), holm4=four.get(m, "")))
    return out


def mechanisms(tasks, primary, fits):
    """Descriptive checks added after seeing the primary comparison."""
    data = {(r["task"], r["method"]): r for r in primary if r["rule"] == "mean"}
    rows = []
    for t in tasks:
        row = dict(task=t, fields=data[t, "energy"]["fields"])
        for m in ("energy", "subspace"):
            traces = [v for j in range(3) for v in fits[t, j, m]["structure"]]
            row[m+"_used"] = mean(v["fields"] for v in traces)
            row[m+"_levels"] = mean(v["levels"] for v in traces)
        for k in ("loss", "mass90", "fixed10"):
            row[k+"_delta"] = data[t, "energy"][k]-data[t, "subspace"][k]
        rows.append(row)
    return rows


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
    return {name+".csv": to_csv(items) for name, items in
            [("folds", folds), ("by_task", primary), ("summary", summary),
             ("native", native), ("paired", pairs),
             ("mechanism", mechanisms(sorted(doc["meta"]), primary, fits))]}


if __name__ == "__main__":
    for name, content in build().items():
        l.save(l.OUT/name, content)
        print(name, len(content.splitlines())-1)
