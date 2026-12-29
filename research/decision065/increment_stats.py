"""Paired, exploratory estimation and matching against prior archived first fits."""

import argparse

import numpy as np
import pandas as pd
from analysis65 import HERE, SPLIT, compare, output
from increment65 import METHODS


def verify(df):
    assert len(df) == (512 + 744 + 180) * len(METHODS)
    assert df.groupby(["series", *SPLIT]).model.nunique().eq(len(METHODS)).all()
    assert np.isfinite(df.loss).all()
    assert df.bound.le(1e-10).all() and (df.change - df.bound).le(1e-10).all()
    assert (df[["main", "interaction"]] >= 0).all().all()
    for tag in ("known", "openwide"):
        z = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
        z = z[(z.step == 1) | z.fallback.eq(1)]
        names = METHODS[:4]
        keys = [*SPLIT, "model"]
        x = z[z.model.isin(names)].set_index(keys).loss.sort_index()
        y = (
            df[(df.series == tag) & df.model.isin(names)]
            .set_index(keys)
            .loss.sort_index()
        )
        pd.testing.assert_series_equal(x, y, atol=1e-11, rtol=1e-11)
        print(tag, len(x), "confirmed", (x - y).abs().max())


def groups(d):
    yield "known", d[d.series == "known"], "task"
    ext = d[d.series == "openwide"]
    yield "empirical", ext[~ext.task.isin(["madelon", "climate"])], "task"
    yield "simulated_tables", ext[ext.task.isin(["madelon", "climate"])], "task"
    art = d[d.series == "synthetic"]
    yield "interactions", art[art.task.ne("noise")], "repeat"
    for law, f in art.groupby("task"):
        yield law, f, "repeat"


def estimate(d):
    for group, f, key in groups(d):
        for size in (0, 64, 128):
            obs = f if size == 0 else f[f.B == size]
            v = obs.groupby([key, "model"]).loss.mean().unstack()
            for model, others in [
                ("Auto", [m for m in METHODS if m != "Auto"]),
                ("Main", ["DirectOff"]),
                ("Interaction", ["DirectOff"]),
                ("Decision", ["DirectOff", "DirectFresh", "DirectAlways"]),
            ]:
                for other in others:
                    yield {
                        "panel": group,
                        "B": size,
                        "model": model,
                        "other": other,
                        **compare(v[model], v[other]),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = pd.read_csv(HERE / "increment_rows.csv")
    verify(data)
    output(pd.DataFrame(estimate(data)), "increment_effects", args.check)
