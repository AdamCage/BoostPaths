"""Rebuild 143/146/153/154 tables from archived summaries without numerical packages."""
from hashlib import sha256
import json
from math import comb, isfinite, isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.joint115.verify import RESULTS, archive, close, require, student, table


OWN, NATIVE = "concentrated", "catboost_native"
LIBS = ("catboost", "lightgbm", "xgboost")
MODELS = (OWN, *LIBS)
OUTERS = (143011, 143012, 143013)
SIGNS = {"fraction90": 1, "top3": -1, "mask_win": -1}
TIMES = ("cpu", "predict_cpu", "explain_cpu", "permutation_cpu", "exact_cpu")
PRED = ("logloss", "brier", "auc")


def _json(tag, name="protocol.json"):
    return json.loads((RESULTS/str(tag)/name).read_bytes())


def _sha(tag, name="protocol.json"):
    return sha256((RESULTS/str(tag)/name).read_bytes()).hexdigest()


def _checksum(value):
    return sha256((json.dumps(value, sort_keys=True, allow_nan=False)+"\n").encode()).hexdigest()


def _csv(tag, name, keys, expected):
    """Compare every field, including undefined cells. Reject duplicate or missing keys."""
    def index(rows):
        return {tuple(str(r[k]) for k in keys.split()): r for r in rows}

    left = index(table(tag, name, len(expected)))
    right = index(expected)
    require(len(left) == len(right) == len(expected) and left.keys() == right.keys(), (tag, name, keys))
    for key, row in left.items():
        target = right[key]
        require(target.keys() <= row.keys(), (tag, name, key, "missing fields"))
        for field, cell in row.items():
            val = target.get(field)
            if type(val) in (float, int):
                require(cell and isfinite(val) and isclose(float(cell), val, rel_tol=1e-10,
                        abs_tol=1e-16 if field.endswith("error") else 1e-10),
                        (tag, name, key, field, cell, val))
            else:
                require(cell == ("" if val is None else str(val)), (tag, name, key, field, cell, val))


def _records(tag):
    p, stamp = _json(tag), _sha(tag)
    folder = RESULTS/str(tag)
    require((folder/"runs.jsonl.gz").is_file() and not (folder/"runs.jsonl").exists(), (tag, "archive"))
    if tag != 154:
        sums = _json(tag, "checksums.json")
        require({"protocol.json", "runs.jsonl.gz"} <= sums.keys() and
                all(_sha(tag, k) == v for k, v in sums.items()), (tag, "checksums"))
    base = _json(143)
    tasks = p["tasks"]
    require(len(set(tasks)) == len(tasks) == {143: 34, 146: 23, 153: 1, 154: 26}[tag], (tag, "tasks"))
    if tag == 143:
        require(tuple(p["methods"]) == MODELS and tuple(p["seeds"]) == OUTERS and
                sum(p["rows"][t] for t in tasks) == 126889 and
                sum(p["parts"][t] == "a" for t in tasks) == 17, "143 panel")
    if tag == 146:
        require(set(tasks) == set(base["categorical_tasks"]) and p["prior"] == _sha(143), "146 scope")
        keys = [(t, OUTERS[0], OUTERS[0], NATIVE) for t in tasks]
    else:
        keys = [(t, o, s, m) for t in tasks for o in OUTERS for s in (o, o+3) for m in MODELS]
    by = {}
    for key, r in zip(keys, archive(tag, len(keys)), strict=True):
        t, o, s, m = key
        meta = p["designs"][t] if tag == 146 else p["splits"][t][str(o)]
        old = base["splits"][t][str(o)]
        dynamic = {154: {"splits", "counts"}, 153: {"splits", "counts", "design_hash",
                                                       "native_hash", "data_hash"}}.get(tag, set())
        require(all(meta[k] == old[k] for k in old.keys()-dynamic) and
                all(r[k] == meta[k] for k in old.keys()-{"splits", "counts"}) and
                key == (r["task"], r["outer"], r["seed"], r["model"]) and r["protocol"] == stamp and
                r["n_train"]+r["n_test"] == base["rows"][t] and r["part"] == base["parts"][t] and
                r["eligible"] and 32 == r["n"] <= r["n_test"] and 4 <= r["groups"] <= r["features"] and
                (r["categorical"] > 0) == (t in base["categorical_tasks"]), (tag, key, "design"))
        parts = r["components"]
        require(r["split_hash"] == meta["splits"][str(s)] and len(parts) == 3, (tag, key, "repeats"))
        for j, a in zip((s, s+1000, s+2000), parts, strict=True):
            require(a["seed"] == j and [a["n_inner"], a["n_valid"]] == meta["counts"][str(j)] and
                    a["n_inner"]+a["n_valid"] == r["n_train"] and a["split_hash"] == meta["splits"][str(j)]
                    and len(a["rounds"]) == len(a["weights"]) == len(a["evaluated"]) == 6 and
                    all(1 <= lo <= hi <= 768 for lo, hi in zip(a["rounds"], a["evaluated"])) and
                    min(a["weights"]) >= 0, (tag, key, j))
            close(sum(a["weights"]), 1)
        for a in [r, *parts]:
            require(0 <= a["logloss"] < float("inf") and 0 <= a["brier"] <= 1 and 0 <= a["auc"] <= 1 and
                    all(len(v) == 64 and len(bytes.fromhex(v)) == 32 for k, v in a.items()
                        if k.endswith("_hash")), (tag, key, "scores"))
        for field in ("weights", "rounds", "curves"):
            src = "curves_hash" if field == "curves" else field
            require(r[field+"_hash"] == _checksum([a[src] for a in parts]), (tag, key, field))
        require(r["run_hash"] == _checksum({k: v for k, v in r.items() if k not in (*TIMES, "run_hash")}),
                (tag, key, "run hash"))
        if m != NATIVE:
            e = r["explain"]
            require(r["explain_hash"] == _checksum(e) and (e["method"], e["seed"]) == (m, s) and
                    all(e[k] == r[k] for k in ("raw_hash", "design_hash", "groups", "eligible", "n")) and
                    0 <= e["error"] <= 1e-8 and 0 <= e["mask_points"] <= 128*32 and
                    0 <= e["active"] <= 32 and 0 <= e["half_hits"] <= 96 and
                    e["active"]+(32-e["active"])*r["groups"] <= e["size_sum"] <= 32*r["groups"],
                    (tag, key, "explanation"))
            if m == OWN:
                require(len(r["keep"]) == r["groups"] and all(0 <= w <= 1 for w in r["keep"]) and
                        0 <= e["group_error"] <= 1e-8 and 0 <= e["exact_points"] <= 128*32,
                        (tag, key, "groups"))
            for triples in [e["top"]] + ([e["exact_top"]] if m == OWN else []):
                require(len(triples) == 32 and all(len(v) == 3 and max(map(abs, v)) <= r["groups"] and
                        len(set(map(abs, v))-{0}) == sum(bool(i) for i in v) for v in triples),
                        (tag, key, "top 3"))
        by[key] = r
    return by


def _hits(a, b, signed=False):
    convert = (lambda x: x) if signed else abs
    return [len((set(map(convert, u)) & set(map(convert, v)))-{0}) for u, v in zip(a, b, strict=True)]


def _pair(a, b):
    rows = a, b
    e, f = exp = a["explain"], b["explain"]
    n, g = e["n"], e["groups"]
    hits = _hits(e["top"], f["top"])
    full = [v for v, x, y in zip(hits, e["top"], f["top"], strict=True) if all(x) and all(y)]
    sizes = sum(r["size_sum"] for r in exp)
    zeros = 2*n-sum(r["active"] for r in exp)
    score = {k: a[k] for k in ("n", "groups", "features", "n_train", "n_test", "categorical")}
    score.update({k: mean(r[k] for r in rows) for k in (*PRED, *TIMES) if k in a})
    score.update(fraction90=sizes/(2*n*g), count90=sizes/(2*n), zero_rows=zeros,
                 active_fraction90=(sizes/g-zeros)/(2*n-zeros) if zeros < 2*n else None,
                 max_error=max(r["error"] for r in exp), top3=mean(hits)/3,
                 signed_top3=mean(_hits(e["top"], f["top"], True))/3,
                 full_pairs=len(full), full_top3=mean(full)/3 if full else None,
                 half_top3=mean(r["half_hits"] for r in exp)/(3*n),
                 mask_win=mean(r["mask_points"] for r in exp)/(128*n),
                 mask_change=mean(r["mask_change"] for r in exp),
                 random_change=mean(r["random_change"] for r in exp),
                 prediction_us=score["predict_cpu"]*1e6/a["n_test"],
                 steps=mean(sum(sum(c["evaluated"]) for c in r["components"]) for r in rows))
    if a["model"] == OWN:
        valid = [r for r in exp if r["exact_mass"] > 1e-10]
        score.update(group_error=max(r["group_error"] for r in exp),
                     exact_fraction90=mean(r["exact_size"] for r in exp)/(n*g),
                     exact_top3=mean(_hits(e["exact_top"], f["exact_top"]))/3,
                     exact_agree=mean(mean(_hits(r["top"], r["exact_top"])) for r in exp)/3,
                     exact_mask_win=mean(r["exact_points"] for r in exp)/(n*128),
                     keep=mean(mean(r["keep"]) for r in rows), l1_fits=len(valid))
        for k in ("permutation", "column"):
            score[k+"_l1"] = mean(r[k+"_gap"]/r["exact_mass"] for r in valid) if valid else None
    return score


def _aggregate(rows):
    result = {}
    for k in rows[0]:
        values = [r[k] for r in rows if r[k] is not None]
        op = max if k in ("max_error", "group_error") else mean
        result[k] = op(values) if values else None
    return result


def _rank(scores, tasks, models):
    for t in tasks:
        for m in models:
            value = scores[t, m]["logloss"]
            scores[t, m]["rank"] = 1+sum((x < value)+.5*(x == value)
                                         for x in (scores[t, v]["logloss"] for v in models if v != m))


def _panel(cases):
    tasks = sorted({t for t, o, s, m in cases})
    splits, panel, games = {}, {}, []
    for t in tasks:
        for m in MODELS:
            for o in OUTERS:
                pair = [cases[t, o, s, m] for s in (o, o+3)]
                splits[t, m, o] = _pair(*pair)
                if m == OWN:
                    for r in pair:
                        for unit, total in (("columns", r["features"]), ("groups", r["groups"])):
                            check = r["explain"]["oracle"][unit]
                            require(0 <= check["changed"] <= total and 0 <= check.get("error", 0) <= 1e-8
                                    and ("error" in check) == (check["changed"] <= 10), (t, o, unit))
                            games.append(dict(task=t, outer=o, seed=r["seed"], unit=unit, **check))
            panel[t, m] = _aggregate([splits[t, m, o] for o in OUTERS])
    _rank(panel, tasks, MODELS)
    return tasks, panel, splits, games


def _contrast(tasks, lhs, rhs, tests):
    """Two-sided paired t interval and descriptive statistics, one value per task."""
    n = len(tasks)
    differences = {t: x-y for t, x, y in zip(tasks, lhs, rhs, strict=True)}
    d = sorted(differences.values())
    wins, losses = sum(x < -1e-12 for x in d), sum(x > 1e-12 for x in d)
    trials = wins+losses
    sign = 2*sum(comb(trials, k) for k in range(min(wins, losses)+1))/2**trials
    leave = [(sum(d)-x)/(n-1) for x in d]
    critical = student(n-1, 1-.025/tests)/sqrt(n)
    width = critical*stdev(d)
    target = [x-.99*y for x, y in zip(lhs, rhs, strict=True)]
    return dict(delta=mean(d), level=1-.05/tests, low=mean(d)-width, high=mean(d)+width,
                reduction=1-mean(lhs)/mean(rhs), upper_1pct=mean(target)+critical*stdev(target),
                loo_low=min(leave), loo_high=max(leave), median=median(d), trimmed20=mean(d[n//5:n-n//5]),
                wins=wins, losses=losses, ties=n-trials, sign_p=min(1., sign),
                harm_01=sum(x > .01 for x in d), worst=max(differences, key=differences.get),
                best=min(differences, key=differences.get))


def _compare(tasks, panel):
    pred, effects = [], []
    n = len(tasks)
    for rival in LIBS:
        def values(m, metric="logloss"):
            return [panel[t, m][metric] for t in tasks]

        diff = _contrast(tasks, values(OWN), values(rival), 3)
        pred.append(dict(rival=rival, tasks=n, **diff, passed=max(diff["high"], diff["loo_high"]) < 0))
        for metric, direction in SIGNS.items():
            x, y = values(OWN, metric), values(rival, metric)
            d = [direction*(a-b) for a, b in zip(x, y, strict=True)]
            upper = mean(d)+student(n-1, 1-.05/9)*stdev(d)/sqrt(n)
            effects.append(dict(rival=rival, metric=metric, tasks=n, own=mean(x), other=mean(y),
                                delta=mean(d), upper=upper, passed=upper < .03,
                                **{f"below_{p}pp": upper < p/100 for p in (0, 1, 2, 3, 5)}))
    return pred, effects


def _summaries(cases):
    tasks, scores, splits, games = _panel(cases)
    pred, effects = _compare(tasks, scores)
    p = sum(r["passed"] for r in pred)
    e = sum(r["passed"] for r in effects)
    direct = [r["error"] for r in games if "error" in r]
    err = max(max(r["max_error"], r.get("group_error", 0)) for r in splits.values())
    complete = len(splits) == len(games) == len(tasks)*12 and len(cases) == len(tasks)*24
    verdict = dict(tasks=len(tasks), complete=complete, predictive=p, explanation=e, max_error=err,
                   oracle_checks=len(direct), oracle_error=max(direct),
                   joint=complete and p == 3 and e == 9 and err <= 1e-8)
    return tasks, scores, splits, games, pred, effects, verdict


def _benchmark(tag, cases):
    tasks, scores, splits, games, pred, effects, verdict = _summaries(cases)
    parts = _json(143)["parts"]
    names = {m: ("cluster" if tag == 154 and m == OWN else m) for m in MODELS}
    _csv(tag, "splits", "task outer model", [
        dict(task=t, part=parts[t], outer=o, model=names[m], eligible=True, **v)
        for (t, m, o), v in splits.items()])
    _csv(tag, "tasks", "task model", [dict(task=t, part=parts[t], model=names[m], **v)
                                     for (t, m), v in scores.items()])
    _csv(tag, "means", "model", [dict(model=names[m], **_aggregate([scores[t, m] for t in tasks]))
                                 for m in MODELS])
    _csv(tag, "coalitions", "task outer seed unit", games)
    _csv(tag, "predictive", "rival", pred)
    _csv(tag, "effects", "rival metric", effects)
    _csv(tag, "decision", "tasks", [verdict])
    strata = []
    for label in ("a", "b", "small", "large"):
        subset = [t for t in tasks if (parts[t] == label if label in ("a", "b")
                                       else (scores[t, OWN]["n_train"] <= 2000) == (label == "small"))]
        sub_pred, sub_effects = _compare(subset, scores)
        for row in sub_pred:
            row["stratum"] = label
            for f in sub_effects:
                if f["rival"] == row["rival"]:
                    for field in ("delta", "upper"):
                        row[f["metric"]+"_"+field] = f[field]
            strata.append(row)
    _csv(tag, "strata", "stratum rival", strata)
    print(f"{tag}: {len(cases)} runs on {len(tasks)} tasks, {verdict['predictive']}/3 predictive, "
          f"{verdict['explanation']}/9 explanation, joint={verdict['joint']}.")
    return tasks, scores


def check143():
    _benchmark(143, _records(143))


def check146():
    candidates = _records(143) | _records(146)
    tasks, first = sorted(_json(146)["tasks"]), OUTERS[0]
    methods = (OWN, "catboost", NATIVE)
    scores = {(t, m): {k: candidates[t, first, first, m][k] for k in (*PRED, *TIMES[:2])}
              for t in tasks for m in methods}
    _rank(scores, tasks, methods)
    expected = []
    for (t, m), v in scores.items():
        r = candidates[t, first, first, m]
        v["delta"] = v["logloss"]-scores[t, NATIVE]["logloss"]
        fields = ("task", "part", "model", "outer", "seed", "n_train", "n_test", "features",
                  "groups", "categorical")
        expected.append(dict(**{k: r[k] for k in fields}, **v))
    _csv(146, "tasks", "task model", expected)
    _csv(146, "means", "model", [dict(model=m, **_aggregate([scores[t, m] for t in tasks])) for m in methods])
    losses = {m: [scores[t, m]["logloss"] for t in tasks] for m in methods}
    _csv(146, "effects", "model", [dict(model=m, reference=NATIVE, tasks=len(tasks),
                                         **_contrast(tasks, losses[m], losses[NATIVE], 2)) for m in methods[:-1]])
    hashes = _json(146, "report_checksums.json")
    require(hashes["main"] == _json(143, "checksums.json") and hashes["native"] == _json(146, "checksums.json")
            and hashes["tables"] == {k+".csv": _sha(146, k+".csv") for k in ("tasks", "means", "effects")},
            "146 mismatched report")
    print("146: verified 23 native fits and both paired controls on the first split.")


def check153():
    base, fixed, p = _records(143), _records(153), _json(153)
    exclude = set(p["excluded"])
    require(p["tasks"] == ["sebudget"] and p["parent"] == _json(143, "checksums.json") and
            p["corrected_source_indices"] == [909, 1765] and len(exclude) == 16 and "sebudget" in exclude and
            exclude < set(_json(143)["tasks"]), "153 scope")
    for outer, n in zip(map(str, OUTERS), (0, 0, 1), strict=True):
        labels = p["labels"][outer]
        a = _json(143)["splits"]["sebudget"][outer]
        b = p["splits"]["sebudget"][outer]
        require(labels["rows_hash"] == a["rows_hash"] and labels["before"] != labels["after"] and
                a["data_hash"] != b["data_hash"] and labels["test_changes"] == n and
                labels["train_changes"] == 2-n and
                labels["split_changes"] == sum(v != b["splits"][k] for k, v in a["splits"].items()),
                "153 corrections")
    limited = {k: v for k, v in base.items() if k[0] not in exclude}
    pred, effects, verdicts, budget = [], [], [], []
    for label, rows in (("original", base), ("decimal", base | fixed), ("restricted", limited)):
        tasks, scores, _, _, pp, ee, verdict = _summaries(rows)
        require(len(tasks) == (18 if label == "restricted" else 34), "153 tasks")
        pred.extend(dict(scenario=label, **r) for r in pp)
        effects.extend(dict(scenario=label, **r) for r in ee)
        verdicts.append(dict(scenario=label, **verdict))
        budget.extend(dict(task=t, model=m, part="a", scenario=label, **v)
                      for (t, m), v in scores.items() if t == "sebudget")
    _csv(153, "sebudget", "scenario model", budget)
    _csv(153, "predictive", "scenario rival", pred)
    _csv(153, "effects", "scenario rival metric", effects)
    _csv(153, "decision", "scenario", verdicts)
    print("153: verified 24 replacement fits, 18-task restriction and all three sensitivity decisions.")


def check154():
    runs, p = _records(154), _json(154)
    tasks, scores = _benchmark(154, runs)
    prior = {(r["task"], r["model"]): r for r in archive(152, 78)}
    require(p["archive"] == _sha(143) and p["model"] == {OWN: "ClusterTableBoost"} and
            len(prior) == 78 and set(tasks) == {t for t, m in prior}, "154 links")
    for t in tasks:
        for m, old in ((OWN, "cluster"), ("catboost", "cat_whole")):
            a, b = runs[t, OUTERS[0], OUTERS[0], m], prior[t, old]
            require(all(a[k] == b[k] for k in ("data_hash", "groups_hash", "rows_hash",
                                               "raw_hash", "pred_hash", *PRED)) and
                    p["units"][t][str(OUTERS[0])] == b["units_hash"] and
                    [c["split_hash"] for c in a["components"]] == b["split_hash"] and
                    [c["n_valid"] for c in a["components"]] == b["validation"], (t, m, "152 linkage"))
    base = _panel(_records(143))[1]
    expected = []
    for m in MODELS:
        lhs, rhs = ([data[t, m]["logloss"] for t in tasks] for data in (scores, base))
        expected.append(dict(model="cluster" if m == OWN else m, **_contrast(tasks, lhs, rhs, 1)))
    _csv(154, "grouping", "model", expected)
    print("154: verified 52 links to 152 and four grouped comparisons against 143.")


if __name__ == "__main__":
    check143()
    check146()
    check153()
    check154()
