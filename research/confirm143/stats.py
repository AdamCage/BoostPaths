"""Study 143. One prospective joint decision, with tasks as the units of comparison."""
import argparse
import itertools

from . import bench
from research.validation078.bench import paired
import numpy as np
import pandas as pd
from scipy.stats import t


SIGNS = {"fraction90": 1, "top3": -1, "mask_win": -1}
THRESHOLDS = (0, 1, 2, 3, 5)
ERRORS = ("max_error", "group_error")


def combine(records, tasks):
    rows = {}
    checks = []
    for r in records:
        key = r["task"], r["outer"], r["seed"], r["model"]
        if key in rows or not r["eligible"] or r["n"] != 32:
            raise ValueError(f"Duplicate or ineligible run {key}")
        rows[key] = r
        if key[-1] == bench.OWN:
            for unit in ("groups", "columns"):
                case = r["explain"]["oracle"][unit]
                if (case["changed"] <= 10) != ("error" in case):
                    raise ValueError("Incomplete oracle")
                checks.append(dict(task=key[0], outer=key[1], seed=key[2], unit=unit,
                                   changed=case["changed"], error=case.get("error", np.nan)))
    if set(rows) != set(bench.keys(dict(tasks=tasks))):
        raise ValueError("Incomplete panel")
    scores = []
    for task, outer, m in itertools.product(tasks, bench.OUTERS, bench.METHODS):
        a, b = [rows[task, outer, s, m] for s in bench.slots(outer)]
        score = bench.pair(a, b)
        if (score["task"], score["model"]) != (task, m):
            raise ValueError("Wrong pairing")
        score.update(part=a["part"], outer=outer, n_train=a["n_train"], categorical=a["categorical"])
        for k in (*bench.METRICS, *bench.TIMES):
            if k in a:
                score[k] = (a[k]+b[k])/2
        score["prediction_us"] = score["predict_cpu"]*1e6/a["n_test"]
        score["steps"] = sum(sum(c["evaluated"]) for r in (a, b) for c in r["components"])/2
        if m == bench.OWN:
            score["keep"] = np.mean([np.mean(r["keep"]) for r in (a, b)])
        scores.append(score)
    splits = pd.DataFrame(scores)
    by_task = aggregate(splits.drop(columns=["outer", "eligible"]), ["task", "part", "model"])
    by_task["rank"] = by_task.groupby("task").logloss.rank()
    return splits, by_task, pd.DataFrame(checks)


def aggregate(df, by):
    reducers = {c: ("max" if c in ERRORS else "mean")
                for c in df.select_dtypes(include="number").columns if c not in by}
    return df.groupby(by, sort=False, as_index=False).agg(reducers)


def compare(tasks):
    """Bonferroni intervals within each family, orient positive differences as harm."""
    values = {k: tasks.pivot(index="task", columns="model", values=k)
              for k in ("logloss", *SIGNS)}
    n = len(values["logloss"])
    if n < 2 or any(set(p.columns) != set(bench.METHODS)
                    or not np.isfinite(p.values).all() for p in values.values()):
        raise ValueError("Missing or non-finite task score")
    pred, effects = [], []
    for rival in bench.LIBS:
        loss = values["logloss"]
        result = paired(loss[bench.OWN], loss[rival], 1-.05/3)
        pred.append(dict(rival=rival, tasks=n, **result,
                         passed=result["high"] < 0 and result["loo_high"] < 0))
        for metric, direction in SIGNS.items():
            v = values[metric]
            d = direction*(v[bench.OWN]-v[rival])
            upper = d.mean()+t.ppf(1-.05/9, n-1)*d.std(ddof=1)/np.sqrt(n)
            flags = {f"below_{p}pp": upper < p/100 for p in THRESHOLDS}
            effects.append(dict(rival=rival, metric=metric, tasks=n, own=v[bench.OWN].mean(),
                                other=v[rival].mean(), delta=d.mean(), upper=upper,
                                passed=flags["below_3pp"], **flags))
    return pd.DataFrame(pred), pd.DataFrame(effects)


def decision(n, pred, effects, splits, checks):
    n_pred, n_attr = int(pred.passed.sum()), int(effects.passed.sum())
    complete = (len(pred) == 3 and len(effects) == 9 and len(splits) == 12*n
                and len(checks) == 12*n and splits.eligible.all()
                and splits.max_error.notna().all()
                and splits.loc[splits.model == bench.OWN, "group_error"].notna().all())
    max_error = max(splits.max_error.max(), splits.group_error.max())
    exact = checks.error.dropna()
    return dict(tasks=n, complete=bool(complete), predictive=n_pred, explanation=n_attr,
                max_error=max_error, oracle_checks=len(exact), oracle_error=exact.max(),
                joint=bool(complete and n_pred == 3 and n_attr == 9 and max_error <= 1e-8))


def tables(records, tasks):
    splits, panel, checks = combine(records, tasks)
    pred, effects = compare(panel)
    verdict = decision(len(tasks), pred, effects, splits, checks)
    strata = []
    for label, scope in (("a", panel.part == "a"), ("b", panel.part == "b"),
                         ("small", panel.n_train <= 2000), ("large", panel.n_train > 2000)):
        sub = panel[scope]
        for rival in bench.LIBS:
            n = sub.task.nunique()
            if n < 2:
                strata.append(dict(stratum=label, rival=rival, tasks=n))
                continue
            p, e = compare(sub)
            row = p[p.rival == rival].iloc[0].to_dict()
            for item in e[e.rival == rival].itertuples():
                row[item.metric+"_delta"] = item.delta
                row[item.metric+"_upper"] = item.upper
            strata.append(dict(stratum=label, **row))
    return dict(splits=splits, tasks=panel, means=aggregate(panel, ["model"]),
                predictive=pred, effects=effects, decision=pd.DataFrame([verdict]),
                strata=pd.DataFrame(strata), coalitions=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = tables(bench.read(), bench.locked()[0]["tasks"])
    for key, frame in outputs.items():
        path = bench.ROOT / f"{key}.csv"
        data = frame.to_csv(index=False, lineterminator="\n").encode()
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Different table {path}")
        elif args.build:
            with path.open("xb") as file:
                file.write(data)
        else:
            raise FileNotFoundError(path)
    print(outputs["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
