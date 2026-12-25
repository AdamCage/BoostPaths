"""Task-level, paired summaries of pilot.py. NumPy only."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = ("logloss", "brier", "auc")
N_BOOT = 20000


def export(name, data):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def collect():
    pairs = defaultdict(dict)
    panel = {}
    with (ROOT / "pilot_runs.csv").open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            name = r["task"]
            assert panel.setdefault(name, r["panel"]) == r["panel"]
            key = (name, r["budget"], r["policy"], int(r["repeat"]))
            assert r["method"] not in pairs[key]
            pairs[key][r["method"]] = r
    assert len(panel) == 42
    groups = defaultdict(list)
    for (name, b, mode, rep), rows in pairs.items():
        assert rep in range(6)
        assert len({tuple(r[k] for k in ("split_seed", "n_test", "positives"))
                    for r in rows.values()}) == 1
        assert set(rows) == {"lgb","path","cat","xgb","zero","shuffle","l2_30"} | (
            {"logit","selector"} if mode == "cv" else set())
        if mode == "cv":
            best = min(("lgb","cat","xgb"), key=lambda m: float(rows[m]["cv_loss"]))
            assert rows["selector"]["fitted"] == best
            assert rows["selector"]["logloss"] == rows[best]["logloss"]
        for m, r in rows.items():
            groups[(b, mode, name, m)].append([float(r[k]) for k in METRICS])
    assert all(len(rr) == 6 for rr in groups.values())
    means = {k: np.mean(v, axis=0) for k, v in groups.items()}
    tasks = [dict(panel=panel[name], task=name, budget=b, policy=mode, method=m,
                  **dict(zip(METRICS, val)))
             for (b, mode, name, m), val in sorted(means.items())]
    export("pilot_tasks.csv", tasks)
    return means, panel


def main():
    means, panel = collect()
    common = sorted({t for b, _, t, _ in means if b == "512"})
    assert set(means) == {(b, mode, t, m) for b in ["128","512"]
                          for t in (panel if b == "128" else common)
                          for mode in ["cv","80"]
                          for m in (["lgb","path","cat","xgb","zero","shuffle","l2_30"]
                                    + (["logit","selector"] if mode == "cv" else []))}
    summaries = []
    for b in ("128", "512", "128_common", "128_minus_512"):
        for profile in ("all", "28", "33"):
            names = [name for name in sorted(panel if b == "128" else common)
                     if profile in ("all", panel[name])]
            n = len(names)
            rng = np.random.default_rng(8541931)
            blocks = [np.array([j for j, t in enumerate(names) if panel[t] == k], dtype=int)
                      for k in sorted({panel[t] for t in names})]
            indices = np.hstack([rng.choice(block, (N_BOOT, len(block))) for block in blocks])
            for mode in ("cv", "80"):
                def values(m):
                    v = np.stack([means[b.split("_")[0], mode, t, m] for t in names])
                    if b == "128_minus_512":
                        v -= np.stack([means["512", mode, t, m] for t in names])
                    return v
                a = values("path")
                for m in ("lgb","zero","shuffle","cat","xgb","l2_30","logit","selector"):
                    if mode == "80" and m in ("logit", "selector"):
                        continue
                    control = values(m)
                    delta = a-control
                    d = delta[:,0]
                    ci = np.quantile(d[indices].mean(axis=1), [.025, .975])
                    loo = (d.sum()-d)/(n-1)
                    summaries.append(dict(
                        budget=b, panel=profile, policy=mode, vs=m, tasks=n,
                        path_loss=a[:,0].mean(), other_loss=control[:,0].mean(),
                        mean=d.mean(), median=np.median(d), sd=np.std(d, ddof=1),
                        wins=int(sum(d < 0)), ties=int(sum(d == 0)), lo=ci[0], hi=ci[1],
                        loo_min=loo.min(), loo_max=loo.max(),
                        d_brier=delta[:,1].mean(), d_auc=delta[:,2].mean()))
    export("pilot_summary.csv", summaries)


if __name__ == "__main__":
    main()
