"""Recompute descriptive contrasts in history.md from published development CSVs."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with (ROOT / f"{path}.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def series(name):
    return rows(f"results/{name}")


def early():
    d = series("005/metrics")
    for k in ("base", "support", "full", "permuted"):
        print("005", k, mean(float(row[k]) for row in d))
    for budget in ("0", "50"):
        d = [
            row
            for row in series("014/paired")
            if row["noise"] == "symmetric" and row["budget"] == budget
        ]
        assert len(d) == 96
        for omit in ("none", "banknote"):
            print(
                "014",
                budget,
                omit,
                mean(float(x["difference"]) for x in d if x["dataset"] != omit),
            )

    def entropy(p):
        return -p * math.log(p) - (1 - p) * math.log1p(-p)

    diff = []
    brier = []
    for row in series("016/pairs"):
        p, q = float(row["p25"]), float(row["p50_hidden"])
        diff.append(entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2)
        brier.append((p - q) ** 2 / 4)
    assert len(diff) == 128
    print("016", mean(diff), mean(brier))
    for n, other in [("024", "standard"), ("025", "zero")]:
        data = [
            x
            for x in series(f"{n}/metrics")
            if x["source"] in ("linear", "credit", "interaction")
        ]
        for k in ("val_loss", "log_loss", "C"):
            a, b = [
                mean(float(x[k]) for x in data if x["arm"] == m)
                for m in ("history", other)
            ]
            print(n, k, a, b, a - b)
    for n, a, b in [
        ("028", "history", "lightgbm"),
        ("030", "shuffle", "lightgbm"),
        ("033", "tuned_shuffle", "tuned_lightgbm"),
    ]:
        differences = [
            float(x[a]) - float(x[b])
            for x in series(f"{n}/tasks")
            if x.get("mode", "fresh") == "fresh"
        ]
        print(n, len(differences), mean(differences), sum(v < 0 for v in differences))
    for x in series("049/levels"):
        if x["horizon"] == "far" and x["method"] == "order":
            print("049", x["diag_n"], float(x["variance"]) / float(x["expected_mse"]))


def paired_windows():
    oracle = series("051/oracle")
    print("051", len(oracle), max(abs(float(x["gain_error"])) for x in oracle))
    pairs = defaultdict(dict)
    for x in series("052/paired"):
        if x["n"] == "1000" and x["mode"] == "fixed":
            pairs[x["source"], x["window"]][x["horizon"]] = x
    assert len(pairs) == 144
    for pair in pairs.values():
        assert (
            float(pair["shift"]["holdout_C"]) == float(pair["joint"]["holdout_C"]) < 0
        )
    losses = [
        [float(v[h]["holdout_loss"]) for v in pairs.values()]
        for h in ("shift", "joint")
    ]
    print(
        "052",
        [(mean(d), sum(v < 0 for v in d)) for d in losses],
        "opposite",
        sum(a * b < 0 for a, b in zip(*losses)),
    )
    for mode in ("fixed", "selected"):
        for source in ("sba", "prosper"):
            d = [
                x
                for x in series("053/paired")
                if x["source"] == source and x["mode"] == mode and x["n"] == "1000"
            ]
            print(
                "053",
                mode,
                source,
                len(d),
                [
                    (k, mean(float(v[k]) for v in d), sum(float(v[k]) < 0 for v in d))
                    for k in ("S", "holdout_C", "holdout_loss")
                ],
            )


def portfolio():
    data = defaultdict(dict)
    for x in series("054/choices"):
        if x["draw"] == "0" and x["cap"] == "640":
            models = data[x["task"], x["repeat"]]
            assert x["method"] not in models
            models[x["method"]] = x
    kind = {x["task"]: x["kind"] for x in rows("research/development-registry")}
    scores = defaultdict(list)
    tasks = sorted({task for task, _ in data})
    switches, internal = [], []
    for (task, _), m in data.items():
        candidates = ["extra", "cat_random", "xgb"]
        cv = {k: float(m[k]["cv"]) for k in candidates}
        two, three = min(candidates[:2], key=cv.get), min(candidates, key=cv.get)
        loss = {k: float(row["logloss"]) for k, row in m.items()}
        assert m["portfolio"]["fitted"] == three and loss[three] == loss["portfolio"]
        internal.append(cv[three] - cv[two])
        if three != two:
            assert three == "xgb"
            switches.append(loss[three] - loss[two])
        loss["two"] = loss[two]
        for k, value in loss.items():
            scores[task, k].append(value)
    assert len(tasks) == 42 and len(data) == 336
    assert all(len(v) == 8 for v in scores.values())
    assert sum(kind[t] == "uci-observed" for t in tasks) == 34
    print(
        "054 switches",
        len(switches),
        sum(v > 0 for v in switches),
        mean(switches),
        "internal",
        mean(internal),
    )
    for k in ("cat_default", "two", "portfolio", "cat_random"):
        print("054", k, mean(mean(scores[t, k]) for t in tasks))
    for a, b in [
        ("cat_random", "cat"),
        ("extra", "lgb"),
        ("path", "lgb"),
        ("extra", "cat_random"),
        ("portfolio", "two"),
        ("two", "cat_default"),
    ]:
        diff = {t: mean(scores[t, a]) - mean(scores[t, b]) for t in tasks}
        obs, built = [
            mean(x for t, x in diff.items() if kind[t] == k)
            for k in ("uci-observed", "uci-constructed")
        ]
        print(
            "054",
            a,
            b,
            sum(x < 0 for x in diff.values()),
            mean(diff.values()),
            obs,
            built,
        )
        if (a, b) == ("extra", "cat_random"):
            print("054 break-even share", -obs / (built - obs))
        if (a, b) == ("portfolio", "two"):
            loo = [mean(x for t, x in diff.items() if t != skip) for skip in tasks]
            print(
                "054 leave-one-out",
                min(loo),
                max(loo),
                "worse",
                sum(x > 0 for x in diff.values()),
                "ties",
                sum(x == 0 for x in diff.values()),
            )


def late():
    d = series("055/interventions")
    for group in (d, [x for x in d if x["method"] == "history"]):
        print(
            "055",
            [
                sum(int(x[k]) for x in group)
                for k in ("changed", "swapped_next", "same_multiset")
            ],
            sum(float(x["final_mae"]) for x in group)
            / sum(float(x["now_mae"]) for x in group),
        )
    for n in ("056", "057"):
        for x in series(f"{n}/gate"):
            if x["right"] in ("plain", "extra", "cat_random", "adaptive_independent"):
                print(n, x["right"], x["mean"], x["worlds_won"])
    for k in ("1", "2", "3", "8"):
        d = [x for x in series("059/effects") if x["k"] == k]
        print(
            "059",
            k,
            [
                (
                    name,
                    sum(float(x[name]) < 0 for x in d),
                    mean(float(x[name]) for x in d),
                )
                for name in ("hard_minus_cv", "local_minus_global")
            ],
        )


def split_agreement():
    for a, b in [("cal", "full"), ("cal", "cv"), ("hard", "cv"), ("local", "amp")]:
        results = []
        for name, prefix, count in [("mixture", "std_", 8), ("random", "", 4)]:
            by_task = defaultdict(list)
            for x in rows(f"research/strategy_review/{name}_runs"):
                by_task[x["task"]].append(float(x[prefix + a]) - float(x[prefix + b]))
            assert len(by_task) == 42 and all(len(d) == count for d in by_task.values())
            results.append({t: mean(d) for t, d in by_task.items()})
        x, y = results
        assert x.keys() == y.keys()
        rho = spearmanr([x[t] for t in x], [y[t] for t in x]).statistic
        print(
            "059",
            a,
            b,
            mean(x.values()),
            mean(y.values()),
            rho,
            "both win",
            sum(x[t] < 0 and y[t] < 0 for t in x),
            "both lose",
            sum(x[t] > 0 and y[t] > 0 for t in x),
            "flip",
            sum(x[t] * y[t] < 0 for t in x),
            "ties",
            sum(x[t] * y[t] == 0 for t in x),
        )


if __name__ == "__main__":
    early()
    paired_windows()
    portfolio()
    late()
    split_agreement()
