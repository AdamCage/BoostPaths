"""Verify the results of 157–164 offline. Requires only the Python standard library."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import sqrt, comb, exp
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_bench import LIBS, PRED, SIGNS, _csv, _hits, _rank
from research.confirm143.check_scale import _protocol
from research.duo157.check_methods import DUO, check157, check158, check159, check160
from research.joint115.verify import RESULTS, archive, close, require, student


FOLDERS = ("duo157", "budget158", "order159", "control160", "external161", "proposal162", "stability163", "matched164")
MANIFEST = RESULTS/"164/manifest.json"
MODELS = (*DUO, *LIBS)
METRICS = {"logloss": 1, **SIGNS}


def hashes():
    paths = {ROOT/"src/boostpaths/duo_table.py", ROOT/"src/boostpaths/stable_duo.py", RESULTS/"156/manifest.json", ROOT/"research/scale_candidates.md"}
    for number, name in enumerate(FOLDERS, 157):
        paths.add(ROOT/f"research/{number}.md")
        paths.update(p for p in (ROOT/"research"/name).iterdir() if p.suffix in (".md", ".py"))
        paths.update((ROOT/"tests").glob(f"test_*{number}*.py"))
        paths.update(p for p in (RESULTS/str(number)).rglob("*") if p != MANIFEST and
                     p.suffix in (".json", ".jsonl", ".gz", ".csv", ".html"))
    result = {}
    for p in sorted(paths):
        data = p.read_bytes()
        if p.suffix in (".py", ".md", ".html", ".jsonl"):
            data = data.replace(b"\r\n", b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
    return result


def records(panel):
    tasks = set(panel["data"])
    require(tasks == {"cfs2017", "chifood", "beijing", "fpafod", "shuttle", "nfdb", "gzh"}
            and panel["seeds"] == [161011, 161014] and set(panel["methods"]) == set(MODELS)
            and panel["limit"] == 96, "161 design")
    expected = set(product(tasks, panel["seeds"], MODELS))
    data = {}
    for r in archive(161, len(expected)):
        task, seed, m = key = r["task"], r["seed"], r["model"]
        require(key in expected and key not in data, ("161", key))
        d, e = panel["data"][task], r["attribution"]
        require(all(r[k] == v for k, v in d.items()) and d["eligible"] and d["n"] == 32
                and all(e[k] == d[k] for k in ("eligible", "design_hash", "n", "groups"))
                and (e["method"], e["seed"]) == (m, seed), (key, "unpaired"))
        require(0 <= r["logloss"] < 100 and 0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1
                and 0 <= e["error"] <= 1e-8 and 0 <= e["mask_points"] <= 4096
                and 32 <= e["size_sum"] <= 32*d["groups"] and 0 <= e["active"] <= 32
                and len(r["weights"]) == len(r["rounds"]) == len(r["evaluated"]) == 6
                and min(r["weights"]) >= 0 and all(1 <= i <= j <= 96 for i, j in zip(
                    r["rounds"], r["evaluated"], strict=True)), (key, "fit"))
        close(sum(r["weights"]), 1.)
        for k in ("top", "exact_top") if m in DUO else ("top",):
            require(len(e[k]) == 32 and all(len(row) == 3 and max(map(abs, row)) <= d["groups"]
                    and len(set(map(abs, row))-{0}) == sum(bool(i) for i in row) for row in e[k]),
                    (key, "triple"))
        if m in DUO:
            geom = r["geometry"]
            require(0 <= e["group_error"] <= 1e-8 and 0 <= e["exact_points"] <= 4096
                    and set(e["oracle"]) == {"groups", "columns"} and all(
                    0 <= v.get("error", 0) <= 1e-8 for v in e["oracle"].values()), (key, "exact"))
            close(geom["local"], sum(r["weights"][1::2]))
            w = 0.
            for j, (v, n, a) in enumerate(zip(geom["structure"], r["rounds"], r["weights"], strict=True)):
                require(0 <= v["continued"] <= v["joint"] <= n and v["levels"] <= 4*n
                        and (not v["joint"] or m != "duo" and j in (1, 5))
                        and (not v["rejected"] or m == "screened"), (key, "gate geometry"))
                w += a*v["joint"]/n
            close(geom["weighted"], w)
        else:
            require(r["geometry"] is None, (key, "library"))
        data[key] = r
    return data


def aggregate(a, b):
    rows = a, b
    e, f = exp = a["attribution"], b["attribution"]
    n, g = e["n"], e["groups"]
    h = _hits(e["top"], f["top"])
    valid = [v for v, x, y in zip(h, e["top"], f["top"], strict=True) if all(x) and all(y)]
    active = e["active"]+f["active"]
    count = e["size_sum"]+f["size_sum"]
    result = {k: a[k] for k in ("task", "model", "eligible", "n", "n_test", "n_train", "features", "groups")}
    result.update({k: mean(r[k] for r in rows) for k in (*PRED, "cpu", "predict")})
    result.update(fraction90=count/(2*n*g), count90=count/(2*n), zero_rows=2*n-active,
                  active_fraction90=(count/g-(2*n-active))/active if active else None,
                  max_error=max(r["error"] for r in exp), top3=mean(h)/3,
                  signed_top3=mean(_hits(e["top"], f["top"], True))/3,
                  full_pairs=len(valid), full_top3=mean(valid)/3 if valid else None,
                  half_top3=mean(r["half_hits"] for r in exp)/(3*n),
                  mask_win=mean(r["mask_points"] for r in exp)/(128*n),
                  mask_change=mean(r["mask_change"] for r in exp),
                  random_change=mean(r["random_change"] for r in exp),
                  explain_cpu=mean(r["explain"]["seconds"] for r in rows))
    if a["model"] in DUO:
        present = [v for v in exp if v["exact_mass"] > 1e-10]
        result.update(group_error=max(v["group_error"] for v in exp), l1_fits=len(present),
                      exact_fraction90=mean(v["exact_size"] for v in exp)/(n*g),
                      exact_top3=mean(_hits(e["exact_top"], f["exact_top"]))/3,
                      exact_agree=mean(mean(_hits(v["top"], v["exact_top"])) for v in exp)/3,
                      exact_mask_win=mean(v["exact_points"] for v in exp)/(128*n))
        for field in ("permutation", "column"):
            result[field+"_l1"] = mean(v[field+"_gap"]/v["exact_mass"] for v in present) if present else None
        for k in ("local", "weighted"):
            result[k] = mean(r["geometry"][k] for r in rows)
        for k in ("levels", "joint", "continued", "rejected"):
            result[k] = sum(v[k] for r in rows for v in r["geometry"]["structure"])
    return result


def compare(scores, tasks):
    rows = []
    for metric, direction in METRICS.items():
        for rival in (*LIBS, "duo", "screened"):
            diff = {k: direction*(scores[k, "grid"][metric]-scores[k, rival][metric]) for k in sorted(tasks)}
            values = list(diff.values())
            n = len(values)
            pred, primary = metric == "logloss", rival in LIBS
            cutoff = 0. if pred else .03
            q = (1-.025/3 if pred else 1-.05/9) if primary else .975
            radius = student(n-1, q)*stdev(values)/sqrt(n)
            avg = mean(values)
            loo = [(sum(values)-d)/(n-1) for d in values]
            rows.append(dict(metric=metric, rival=rival, primary=primary, delta=avg,
                             low=avg-radius if pred or not primary else None, high=avg+radius,
                             threshold=cutoff, passed=avg+radius < cutoff, wins=sum(d < -1e-12 for d in values),
                             losses=sum(d > 1e-12 for d in values), loo_low=min(loo), loo_high=max(loo),
                             worst=max(diff, key=diff.get), best=min(diff, key=diff.get)))
    return rows


def check161():
    panel = _protocol(161)
    fits = records(panel)
    tasks = sorted(panel["data"])
    scores = {(k, m): aggregate(*(fits[k, s, m] for s in panel["seeds"])) for k, m in product(tasks, MODELS)}
    _rank(scores, tasks, MODELS)
    _csv(161, "tasks", "task model", list(scores.values()))
    means = []
    for m in MODELS:
        row = dict(model=m)
        for name in (*PRED, "rank", *SIGNS, "cpu", "predict", "explain_cpu", "exact_fraction90",
                     "exact_top3", "exact_mask_win", "local", "weighted", "max_error", "group_error"):
            op = max if name.endswith("_error") else mean
            if name in scores[tasks[0], m]:
                row[name] = op(scores[k, m][name] for k in tasks)
        means.append(row)
    _csv(161, "means", "model", means)
    effects = compare(scores, tasks)
    _csv(161, "effects", "metric rival", effects)
    subset = []
    for rm in (["fpafod"], ["nfdb"], ["fpafod", "nfdb"]):
        subset.extend(dict(v, excluded="+".join(rm)) for v in compare(scores, set(tasks)-set(rm)))
    _csv(161, "sensitivity", "metric rival excluded", subset)
    pred, attr = (sum(r["passed"] for r in effects if r["primary"] and (r["metric"] == "logloss") == b)
                  for b in (True, False))
    joint = pred == 3 and attr == 9
    _csv(161, "decision", "tasks", [dict(tasks=7, fits=84, rows=1314401, predictive=pred,
                                         explanation=attr, joint=joint)])
    print(f"161 verified all 84 fits, {pred}/3 predictive, {attr}/9 explanation, joint={joint}.")


def check162():
    cfg = _protocol(162)
    trials = archive(162, 1024)
    require(cfg["seeds"] == list(range(162001, 162257)) and cfg["n"] == 6144 and cfg["pilot"] == 1536,
            "162 registry")
    expected = []
    for w in (5, 9, 32, 128):
        sample = [r for r in trials if r["width"] == w]
        require([r["seed"] for r in sample] == cfg["seeds"], "162 positions")
        for r in sample:
            require(r["minimum"] >= .21 and r["deviation"] <= .078 and r["certified"]
                    and r["offered"] == r["selected"] and r["detected"] and r["guided"], "162 event")
        k = comb(w, 2)
        b = 4*k*(exp(-2*6144*.04**2)+2*exp(-2*6144*.21*.078**2))
        m = exp(-768*.14**2)+2*(k-1)*exp(-768*.18**2)
        expected.append(dict(width=w, trials=256, probability=8/k, beta=b, miss=m, lower=1-b-m,
                             minimum=min(r["minimum"] for r in sample), deviation=max(r["deviation"] for r in sample),
                             **{a: sum(r[a] for r in sample) for a in ("offered", "selected", "detected",
                                                                       "guided", "certified")}))
    _csv(162, "means", "width", expected)
    print("162 verified 1,024 random designs, proposal frequencies and analytic bounds.")


def weights(loss, budget):
    excess = [v-min(loss) for v in loss]
    if mean(excess) <= budget:
        return [1./len(loss)]*len(loss)
    def gibbs(beta):
        values = [exp(-beta*d) for d in excess]
        return [z/sum(values) for z in values]
    lo, hi = 0., 1e10
    for _ in range(110):
        mid = (lo+hi)/2
        if sum(x*y for x, y in zip(gibbs(mid), excess)) <= budget:
            hi = mid
        else:
            lo = mid
    return gibbs(hi)


def check163():
    p = _protocol(163)
    original = records(_protocol(161))
    scores, adjusted, costs = {}, {}, {}
    opts = ("entropy", "projected", "stable")
    tasks = sorted(p["order"])
    require(p["modes"] == {"entropy": [.0005, 0.], "projected": [None, .65], "stable": [.0005, .65]}
            and p["seeds"] == [161011, 161014], "163 settings")
    for row in archive(163, 14):
        task, seed = row["task"], row["seed"]
        ref = original[task, seed, "grid"]
        require(row["original"] == ref["attribution"]["raw_hash"], "163 original")
        costs[task, seed] = row["cpu"]
        loss = row["path_losses"]
        gibbs = weights(loss, .0005)
        for name in opts:
            after = row["updated"][name]
            w0 = ref["weights"] if name == "projected" else gibbs
            for v, w in zip(after["weights"], w0, strict=True):
                close(v, w)
            close(after["excess"], sum((l-min(loss))*w for l, w in zip(loss, w0, strict=True)))
            field, e = after["retention"], after["attribution"]
            require(len(field) == ref["groups"] and 0 <= min(field) <= max(field) <= 1
                    and (name != "entropy" or min(field) == 1) and abs(after["drift"]) <= 1e-10
                    and (e["method"], e["seed"], e["design_hash"]) == (name, seed, ref["design_hash"])
                    and max(e["error"], e["group_error"]) < 1e-8, "163 projection")
            adjusted[task, seed, name] = {**ref, **after}
    methods = (*LIBS, "grid", *opts)
    for k, m in product(tasks, methods):
        rows = [(adjusted if m in opts else original)[k, s, m] for s in p["seeds"]]
        a = aggregate(*rows)
        point = {name: a[name] for name in (*PRED, *SIGNS, "max_error")}
        point.update(task=k, model=m, paths=mean(1/sum(z*z for z in r["weights"]) for r in rows))
        if m not in LIBS:
            point.update({name: a[name] for name in ("exact_fraction90", "exact_top3", "exact_mask_win", "group_error")})
            point.update(training=mean(costs[k, s]["training"] for s in p["seeds"]),
                         extra=mean(costs[k, s].get(m, 0.) for s in p["seeds"]),
                         retention=mean(mean(r.get("retention", [1.])) for r in rows))
        scores[k, m] = point
    _rank(scores, tasks, methods)
    _csv(163, "tasks", "task model", list(scores.values()))
    _csv(163, "means", "model", [dict(model=m, **{key: mean(scores[k, m][key] for k in tasks)
         for key in scores[tasks[0], m] if key not in ("task", "model")}) for m in methods])
    effects = []
    for name in opts:
        for rival in (*LIBS, "grid"):
            for metric, direction in METRICS.items():
                values = [direction*(scores[k, name][metric]-scores[k, rival][metric]) for k in tasks]
                q = .975 if rival == "grid" else (1-.025/3 if metric == "logloss" else 1-.05/9)
                radius, d = student(6, q)*stdev(values)/sqrt(7), mean(values)
                threshold = 0. if metric == "logloss" else .03
                effects.append(dict(model=name, rival=rival, metric=metric, delta=d,
                                    low=d-radius if rival == "grid" or metric == "logloss" else None,
                                    high=d+radius, threshold=threshold, passed=d+radius < threshold,
                                    wins=sum(v < -1e-12 for v in values), losses=sum(v > 1e-12 for v in values)))
    _csv(163, "effects", "metric model rival", effects)
    print("163 verified original model matches, entropy constraints, projections and 48 comparisons.")


def check164():
    p = _protocol(164)
    tasks, seeds = sorted(p["order"]), p["seeds"]
    require(p["slack"] == .0005 and seeds == [161011, 161014], "164 settings")
    base = records(_protocol(161))
    fresh = {}
    opts = ("entropy", "stable")
    methods = (*opts, *LIBS)
    for r in archive(163, 14):
        k, s = r["task"], r["seed"]
        for m in opts:
            fresh[k, s, m] = {**base[k, s, "grid"], **r["updated"][m]}
    for r in archive(164, 42):
        k, s, m = key = r["task"], r["seed"], r["model"]
        ref = base[key]
        require(key not in fresh and m in LIBS and r["original"] == ref["attribution"]["raw_hash"]
                and r["attribution"]["design_hash"] == ref["design_hash"]
                and r["attribution"]["error"] < 1e-8, ("164 record", key))
        for w, v in zip(weights(r["path_losses"], p["slack"]), r["weights"], strict=True):
            close(w, v)
        fresh[key] = {**ref, **r}
    scores = {}
    for task, m in product(tasks, methods):
        rows = [fresh[task, s, m] for s in seeds]
        cur = aggregate(*rows)
        ref = aggregate(*(base[task, s, "grid" if m in opts else m] for s in seeds))
        scores[task, m] = dict(task=task, model=m, **{k: cur[k] for k in (*PRED, *SIGNS)},
                               **{"change_"+k: cur[k]-ref[k] for k in METRICS},
                               paths=mean(1/sum(v*v for v in x["weights"]) for x in rows))
    _rank(scores, tasks, methods)
    _csv(164, "tasks", "task model", list(scores.values()))
    effects = []
    for tag in ("all", "without_fires"):
        use = [k for k in tasks if tag == "all" or k not in ("nfdb", "fpafod")]
        points = [dict(model=m, **{k: mean(scores[a, m][k] for a in use)
                  for k in scores[use[0], m] if k not in ("task", "model")}) for m in methods]
        _csv(164, "means" if tag == "all" else tag, "model", points)
        for name, rival in product(opts, LIBS):
            for metric, direction in METRICS.items():
                values = [direction*(scores[k, name][metric]-scores[k, rival][metric]) for k in use]
                pred = metric == "logloss"
                radius = student(len(use)-1, 1-.025/3 if pred else 1-.05/9)*stdev(values)/sqrt(len(use))
                d = mean(values)
                effects.append(dict(panel=tag, model=name, rival=rival, metric=metric, delta=d,
                                    low=d-radius if pred else None, high=d+radius,
                                    passed=d+radius < (0. if pred else .03),
                                    wins=sum(v < -1e-12 for v in values), losses=sum(v > 1e-12 for v in values)))
    _csv(164, "effects", "panel metric model rival", effects)
    print("164 verified 42 library refits, matched entropy budgets and 48 paired contrasts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    for fn in (check157, check158, check159, check160, check161, check162, check163, check164):
        fn()
    actual = hashes()
    if args.seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(actual, f, indent=2, sort_keys=True)
            f.write("\n")
    require(actual == json.loads(MANIFEST.read_bytes()), "Unsealed or changed files")
    print("Verified", len(actual), "hashes for studies 157 through 164.")


if __name__ == "__main__":
    main()
