"""Paired descriptive checks. No fitting and no external source access."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
TWO = HERE.parent / "two_phase"


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"phase_{name}.csv", index=False, lineterminator="\n", float_format="%.11g")
    return df


def stats(d):
    pairs = np.asarray(d).reshape(-1, 2).mean(axis=1)
    assert np.isfinite(pairs).all()
    half = t.ppf(.975, len(pairs)-1) * pairs.std(ddof=1) / np.sqrt(len(pairs))
    return dict(mean=d.mean(), lower=d.mean()-half, upper=d.mean()+half,
                negative=np.mean(d < 0), q95=np.quantile(d, .95))


def replay():
    df = pd.read_csv(HERE / "phase_replay.csv")
    rows = []
    for (k, world), g in df.groupby(["k", "world"]):
        z = g.set_index("r").sort_index()
        np.testing.assert_array_equal(z.index, np.arange(64))
        for a, b in (("soft", "hard"), ("fixed", "soft"), ("sequential", "fixed"),
                     ("sequential", "hard"), ("hard", "cv"), ("hard", "global"),
                     ("hard", "random"), ("soft", "soft_cv"), ("soft", "global"),
                     ("sequential", "global"), ("sequential", "local"),
                     ("soft_cv", "global"), ("global", "cv")):
            rows.append(dict(k=k, world=world, a=a, b=b, lhs=z[a].mean(), rhs=z[b].mean(),
                             **stats(z[a]-z[b])))
    res = save("contrasts", rows)
    print(res.pivot(index=["k", "world"], columns=["a", "b"], values="mean").round(6).to_string())


def ceiling():
    frame = pd.read_csv(TWO / "main_draws.csv.gz")
    rows = []
    for (k, world), g in frame.groupby(["k", "world"]):
        p = g.pivot(index="r", columns="mode", values="risk").sort_index()
        np.testing.assert_array_equal(p.index, np.arange(320))
        base = g[g["mode"] == "plain"].set_index("r")
        p["constant"] = base.at_zero
        p["stop"] = base.at_switch
        p["oracle"] = p[["constant", "stop", "plain", "shrink", "short", "cv"]].min(axis=1)
        for control in ("shrink", "cv", "oracle"):
            gain = (p[control] - p.late).clip(lower=0)
            rows.append(dict(k=k, world=world, control=control, wins=int((gain > 0).sum()),
                             avg_late_minus_control=(p.late-p[control]).mean(),
                             oracle_gain=gain.mean(), max_gain=gain.max()))
    print(save("ceiling", rows).round(6).to_string(index=False))


def observed():
    frame = pd.read_csv(TWO / "observed_runs.csv")
    rows = []
    for task, g in frame.groupby("task"):
        col = "end_test_norm_mse" if task == "diabetes" else "end_test_risk"
        p = g.pivot(index=["repeat", "side"], columns="method", values=col).sort_index()
        assert p.shape == (32, 18) and not p.isna().any().any()
        cat = p.cat1000
        internal = p.drop(columns=["cat750", "cat1000"])
        oracle = internal.min(axis=1)
        best = internal.mean().idxmin()
        rows.append(dict(task=task, cat1000=cat.mean(), best_fixed=best,
                         best_fixed_mean=internal[best].mean(), oracle=oracle.mean(),
                         oracle_gap=(oracle-cat).mean(), cat_wins=int((cat < oracle).sum()),
                         min_gap=(oracle-cat).min(), max_gap=(oracle-cat).max()))
    print(save("observed", rows).round(6).to_string(index=False))


if __name__ == "__main__":
    replay()
    ceiling()
    observed()
