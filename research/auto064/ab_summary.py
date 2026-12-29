"""Policy ablations at one seed. Stratum-adjusted randomized controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from analysis64 import SPLIT, compare, save

D = Path(__file__).resolve().parent


def matched_control(frame, chosen, groups, prefix=""):
    p = chosen.groupby(level=groups).transform("mean")
    return (1 - p) * frame[prefix + "Fresh"] + p * frame[prefix + "Always"]


def calculate(name):
    sim = name == "sim"
    data = pd.read_csv(D / ("ab_" + name + ".csv.gz"))
    fields = ["B", "p", "law", "repeat"] if sim else SPLIT
    assert not data.duplicated(fields + ["model"]).any()
    assert data.groupby(fields).model.nunique().eq(14).all()
    assert data.groupby(fields).chosen.nunique().eq(1).all()
    f = data.pivot(index=fields, columns="model", values="loss").sort_index()
    choice = data[data.model == "AutoPair"].set_index(fields).sort_index()
    yes = choice.chosen
    assert yes.dtype == bool and np.isfinite(f).all().all()
    assert (
        yes
        == (
            choice.gain
            > 0.5 * choice.spread + 1e-10 / choice.index.get_level_values("B")
        )
    ).all()
    assert np.array_equal(f.AutoPair, np.where(yes, f.Always, f.Fresh))
    if not sim:
        tag = "cpu" if name == "real" else name
        curve = pd.read_csv(D / (tag + "_curve.csv.gz"))
        first = curve[(curve.step == 1) | (curve.fallback == 1)]
        key = fields + ["model"]
        joined = first.merge(data, on=key, validate="one_to_one", suffixes=("", "_a"))
        assert len(joined) == 2 * len(f)
        for k in ("loss", "brier", "auc"):
            np.testing.assert_allclose(
                joined[k], joined[k + "_a"], atol=2e-10, rtol=0.0
            )
        for k in ("train_hash", "fold_hash", "test_hash", "seed"):
            assert (joined[k] == joined[k + "_a"]).all()
        assert (
            joined.query("model=='AutoPair'").chosen
            == joined.query("model=='AutoPair'").policy.eq("coverage")
        ).all()
        print(
            "replayed",
            name,
            len(joined),
            "of which bitwise",
            int((joined.digest == joined.hash).sum()),
            flush=True,
        )
    groups = ["B", "p"] if sim else ["panel", "B"]
    for prefix in ("", "Joint"):
        f[prefix + "Randomized"] = matched_control(f, yes, groups, prefix)
        if sim:
            f[prefix + "Within"] = matched_control(f, yes, groups + ["law"], prefix)
    effect = []
    means = []
    cols = list(f.columns)
    f["chosen"] = yes.astype(float)
    f["correct"] = np.where(
        (f.Always - f.Fresh).abs() > 1.0e-12,
        (yes == (f.Always < f.Fresh)).astype(float),
        np.nan,
    )
    f["observed"] = np.where(yes, f.Always - f.Fresh, np.nan)
    f["avoided"] = np.where(~yes, f.Always - f.Fresh, np.nan)
    f["gain"] = choice.gain
    idx = groups + ["law"] if sim else groups
    slices = [
        (dict(zip(idx, key, strict=True)), item) for key, item in f.groupby(level=idx)
    ]
    if not sim:
        slices.extend(
            [({"panel": key, "B": 0}, item) for key, item in f.groupby(level="panel")]
        )
    for meta, w in slices:
        tab = w.groupby(level="repeat" if sim else "task").mean()
        means.append(
            {
                **meta,
                "n": len(tab),
                **tab[cols].mean().to_dict(),
                **w[["chosen", "correct", "observed", "avoided", "gain"]]
                .mean()
                .to_dict(),
            }
        )
        for target in ("AutoPair", "JointAuto", "Global", "Signal"):
            for other in cols:
                if target == other:
                    continue
                if target.startswith("Joint") != other.startswith("Joint"):
                    continue
                effect.append(
                    {
                        **meta,
                        "target": target,
                        "other": other,
                        **compare(tab[target], tab[other]),
                    }
                )
    return pd.DataFrame(means), pd.DataFrame(effect)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("sim", "real", "external"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    means, effects = calculate(args.name)
    save("ab_" + args.name + "_summary", means, args.check)
    save("ab_" + args.name + "_effects", effects, args.check)
