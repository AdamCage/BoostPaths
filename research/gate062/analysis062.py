"""Rebuild paired contrasts and integrity checks from the 062 simulation records."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
CELL = ["shape", "theta"]
KEY = [*CELL, "rep"]
MODELS = ["early", "fb", "gate", "rand"]


def read(name):
    df = pd.read_csv(HERE / name)
    assert not df.isna().any().any()
    assert np.isfinite(df.select_dtypes(include=np.number)).all().all()
    return df


def estimate(x, primary=False):
    x = np.array(x, float)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    q = t.ppf(0.9875 if primary else 0.975, n - 1)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "low": mean - q * se,
        "high": mean + q * se,
        "level": 0.975 if primary else 0.95,
        "negative": (x < 0.0).sum(),
        "median": np.median(x),
        "primary": primary,
    }


def check_design(a, l, p, m):
    pilot = read("pilot.csv")
    grid = read("pilot_grid.csv")
    assert len(pilot) == len(grid) == 128 and set(pilot.rep) == set(range(16))
    assert set(pilot.seed).isdisjoint(set(a.seed))
    pilot_diff = pilot.pivot(index=KEY, columns="model", values="cal")
    delta = (pilot_diff.gate - pilot_diff.early).unstack("theta")
    sd = (delta[0.5] - delta[0]).groupby("shape").std().max()
    assert np.clip(32 * np.ceil((2.3 * sd / 0.003) ** 2 / 32), 128, 256) == 128
    assert len(a) == 8192 and len(l) == 49152 and len(p) == 3072 and len(m) == 1024
    for df, key in (
        (a, ["model", "norm"]),
        (l, ["path", "tree"]),
        (p, ["model", "part"]),
        (m, ["rival"]),
    ):
        assert not df.duplicated([*KEY, *key]).any()
        assert set(df.rep) == set(range(128))
    assert (a.groupby([*CELL, "norm", "model"]).size() == 128).all()
    assert (a.groupby("rep")[["seed", "cvseed"]].nunique() == 1).all().all()
    assert a.seed.nunique() == a.cvseed.nunique() == 128
    assert set(a.model) == set(MODELS)
    assert (a.slope >= 0).all() and a.clipped.sum() == 0
    assert set(a.loc[a.norm == 1, "theta"]) == {0, 0.5}
    assert (a.attempts == 13824).all()
    assert (a[["d0", "d1", "d2", "d3"]].sum(axis=1) == 1536).all()
    np.testing.assert_allclose(
        a.depth, (a.d1 + 2 * a.d2 + 3 * a.d3) / 1536, atol=1.0e-14
    )
    groups = a.set_index([*KEY, "norm", "model"]).sort_index()
    cols = ["d0", "d1", "d2", "d3"]
    pd.testing.assert_frame_equal(
        groups.xs("gate", level="model")[cols], groups.xs("rand", level="model")[cols]
    )
    for h, v in a.groupby(["shape", "norm"]):
        expected = (
            {1.0, 2.0}
            if h[0] == "rotate"
            else ({0.0, 0.5} if h[1] else {0.0, 0.1, 0.25, 0.4, 0.5})
        )
        assert set(v.theta) == expected
    merge = a[a.norm == 0].merge(p, on=[*KEY, "model"], validate="one_to_many")
    assert len(merge) == len(p)
    for var in ["cal", "raw"]:
        np.testing.assert_allclose(
            merge[var + "_x"], merge[var + "_y"], rtol=0.0, atol=2.0e-13
        )
    for part, col in (("all", "pair"), ("recovered", "recovered_pair")):
        mask = merge.part == part
        assert (merge.loc[mask, "trees"] == merge.loc[mask, col]).all()
    assert (p.loc[p.part == "held", "trees"] == 0).all()
    assert m.max_error.max() < 1.0e-14 and (m.skipped == 0).all()
    assert (m.positive + m.zeros == 6144).all()
    assert (m.groupby([*CELL, "rival"]).size() == 128).all()
    assert l.tree.between(1, 512).all() and set(l.path) == {0, 1, 2}
    assert (l.groupby(KEY).size() == 96).all()
    assert (
        not l.assign(window=(l.tree - 1) // 16)
        .duplicated([*KEY, "path", "window"])
        .any()
    )
    assert (l.gate_depth >= l.early_depth).all()
    eq = l.gate_depth == l.early_depth
    assert (l.gate_risk[eq] == l.early_risk[eq]).all()
    assert (l.early_match[eq] == 0).all()
    assert not ((l.gate_pair == 0) & (l.early_pair == 1)).any()
    assert not ((l.gate_depth > l.early_depth) & (l.early_pair == 1)).any()


def paired(a, m):
    rows = []

    def contrasts(frame, norm, rival, metric):
        for (h, theta), v in frame.groupby(level=CELL):
            rows.append(
                dict(
                    shape=h,
                    theta=theta,
                    norm=norm,
                    rival=rival,
                    metric=metric,
                    term="simple",
                    **estimate(v),
                )
            )
        if rival == "half":
            return
        for h in ["sign", "linear"]:
            delta = frame.xs(h, level="shape").unstack("theta")
            primary = metric == "cal" and norm == "natural" and rival == "early"
            rows.append(
                dict(
                    shape=h,
                    theta=0.5,
                    norm=norm,
                    rival=rival,
                    metric=metric,
                    term="difference",
                    **estimate(delta[0.5] - delta[0.0], primary),
                )
            )

    for metric in ("raw", "cal"):
        for norm, part in a.groupby("norm"):
            wide = part.pivot(index=KEY, columns="model", values=metric)
            for tag in ("early", "fb", "rand", "half"):
                contrasts(
                    wide.gate - (np.log(2.0) if tag == "half" else wide[tag]),
                    "pilot" if norm else "natural",
                    tag,
                    metric,
                )
        for tag, part in m.groupby("rival"):
            w = part.set_index(KEY)
            contrasts(w["gate_" + metric] - w["other_" + metric], "exact", tag, metric)
    result = pd.DataFrame(rows)
    assert result.primary.sum() == 2
    return result


def pooled(v, w, rep):
    # Ratio of summed numerators to summed counts. The delta method clusters by
    # history, including histories without a single event of the relevant type.
    count = np.bincount(rep, weights=w, minlength=128)
    numer = np.bincount(rep, weights=v * w, minlength=128)
    value = numer.sum() / count.sum()
    influence = (numer - count * value) / count.mean()
    se = influence.std(ddof=1) / np.sqrt(len(count))
    d = t.ppf(0.975, len(count) - 1) * se
    return {
        "mean": value,
        "se": se,
        "low": value - d,
        "high": value + d,
        "events": int(count.sum()),
        "histories": int((count > 0).sum()),
        "fraction": count.sum() / len(v),
        "contribution": numer.sum() / len(v),
    }


def local_table(l):
    rows = []
    for (h, theta), g in l.groupby(CELL):
        rec = g.gate_depth > g.early_depth
        pair = g.gate_pair == 1
        measures = {}
        for arm in ("early", "fb", "rand", "prev"):
            raw = g.gate_risk - g[arm + "_risk"]
            rms = g[arm + "_match"]
            zero = (g.gate_rms == 0) | (g[arm + "_rms"] == 0)
            measures.update(
                {
                    arm + "_raw": raw,
                    arm + "_energy": g.gate_energy - g[arm + "_energy"],
                    arm + "_match": rms,
                    arm + "_keep": np.where(zero, raw, rms),
                    arm + "_zero": zero,
                    arm + "_improves": raw < 0.0,
                }
            )
        for tag in ("gate", "early", "fb", "rand", "prev"):
            for name in (
                "risk",
                "signal",
                "depth",
                "leaves",
                "size",
                "small",
                "rms",
                "pair",
            ):
                measures[tag + "_" + name] = g[tag + "_" + name]
        for group, mask in (
            ("all", np.ones(len(g), bool)),
            ("recovered", rec),
            ("pair", rec & pair),
            ("other", rec & ~pair),
            ("rest", ~rec),
            ("start", g.tree <= 128),
            ("end", g.tree > 384),
        ):
            for metric, v in measures.items():
                rows.append(
                    dict(
                        shape=h,
                        theta=theta,
                        group=group,
                        metric=metric,
                        **pooled(np.asarray(v, float), np.asarray(mask, float), g.rep),
                    )
                )
    return pd.DataFrame(rows)


def tables():
    a, l, p, m = map(
        read, ["main.csv", "local.csv.gz", "projection.csv", "matched.csv"]
    )
    check_design(a, l, p, m)
    agg = a.assign(blocked=a.slope == 0).drop(columns=["rep", "cvseed", "seed"])
    means = agg.groupby([*CELL, "norm", "model"]).mean().reset_index()
    prows = []
    for (h, t0, model, part), g in p.groupby([*CELL, "model", "part"]):
        for metric in ("cost_raw", "cost_cal", "signal", "rms"):
            prows.append(
                dict(
                    shape=h,
                    theta=t0,
                    model=model,
                    part=part,
                    metric=metric,
                    trees=g.trees.mean(),
                    **estimate(g[metric]),
                )
            )
    return {
        "effects": paired(a, m),
        "means": means,
        "steps": local_table(l),
        "knockout": pd.DataFrame(prows),
        "norms": m.drop(columns="rep").groupby([*CELL, "rival"]).mean().reset_index(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, frame in tables().items():
        if args.check:
            pd.testing.assert_frame_equal(
                read(name + ".csv"),
                frame,
                check_dtype=False,
                check_exact=False,
                atol=2.0e-13,
                rtol=1.0e-11,
            )
        else:
            frame.to_csv(HERE / (name + ".csv"), index=False, float_format="%.17g")
        print(name, len(frame))
        if name == "effects":
            print(frame.loc[frame.primary].to_string(index=False))
