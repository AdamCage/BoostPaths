"""Post hoc noninferiority planning at 128 labels. Task-weighted, split-paired."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from power import required

HERE = Path(__file__).parent


def report():
    scores = pd.read_csv("results/054/choices.csv").query("draw == 0")
    metrics = ["logloss", "auc", "actual"]
    task = scores.groupby(["method", "cap", "task"])[metrics].mean()
    task.index = pd.MultiIndex.from_tuples([(f"{a}_{b}", c) for a, b, c in task.index])
    real = pd.read_csv(HERE / "real_runs.csv").query("design == 'strat' and method == 'blend3'")
    add = real.groupby(["method", "task"])[["logloss", "auc"]].mean()
    counts = sum(task.loc[m+"_640", "actual"] for m in ("extra", "cat_random", "xgb"))
    add["actual"] = counts.loc[add.index.get_level_values("task")].to_numpy()
    table = pd.concat([task, add])
    pairs = [(m+"_160", m+"_640") for m in ("extra", "cat_random", "lgb", "path", "portfolio")]
    pairs += [(m, "cat_default_640") for m in
              ("portfolio_640", "path_160", "extra_160", "cat_random_640", "blend3")]
    pairs.append(("cat_random_640", "cat_random_1280"))
    if (HERE / "size_runs.csv").is_file():
        model = pd.read_csv(HERE / "size_runs.csv")
        assert len(model[model.method == "cat_default"]) == 336
        add = model[model.method.isin(["cat_pre250", "cat_pre500", "cat_pre750", "cat_auto250"])]
        table = pd.concat([table, add.groupby(["method", "task"])[["logloss", "auc", "trees"]]
                           .mean().rename(columns={"trees": "actual"})])
        pairs.extend((m, "cat_default_640") for m in add.method.unique())
    rows = []
    for a, b in pairs:
        x, y = table.loc[a], table.loc[b]
        assert len(x) == len(y) == 42 and set(x.index) == set(y.index)
        assert np.isfinite(x.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
        for eps in [.0001, .0005, .001]:
            d = x.logloss - (1+eps)*y.logloss
            harm = y.auc-x.auc
            c = t.ppf(.975, len(d)-1)/np.sqrt(len(d))
            allowed = eps*y.logloss.mean()
            row = dict(first=a, second=b, tolerance_pct=100*eps,
                       tree_ratio=x.actual.mean()/y.actual.mean(),
                       ll_pct=100*(x.logloss.mean()/y.logloss.mean()-1),
                       auc_loss_pp=100*harm.mean(), auc_upper_pp=100*(harm.mean()+c*harm.std()),
                       allowed=allowed, noninf=d.mean(), upper=d.mean()+c*d.std(), sd=d.std(),
                       k_if_equal=required(d.std(), allowed),
                       k_if_gain_001=required(d.std(), allowed+.001))
            rows.append(row)
            if eps == .0001:
                print(a, b, *(round(row[k], 7) for k in ("tree_ratio", "ll_pct", "auc_loss_pp",
                      "upper", "sd", "k_if_equal", "k_if_gain_001")))
    with (HERE/"occam.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report()
