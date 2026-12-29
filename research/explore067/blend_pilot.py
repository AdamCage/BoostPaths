"""067. Check the joint implementation against the independent pilot estimates."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import marginal_run as m
import numpy as np
import pandas as pd
from scout66 import init
from target_run import compare

from boostpaths.blendpair import BlendPairBoost

FIELDS = ["Signal", "Linear", "Guard", "Target", "Blend", "Damped"]


def one(j):
    x, y, test, yt, folds, seed = m.unpack(j)
    model = BlendPairBoost(seed=seed).fit(x, y, folds=folds)
    z, d, s, h = model.predict_components(test).T

    def blend(q):
        return q + model.simple_weight_ * (s - q)

    final = blend(z + d + h)
    np.testing.assert_allclose(
        final, model.decision_function(test), rtol=0, atol=1.0e-12
    )
    values = [
        z,
        z + d,
        blend(z + d),
        z + h,
        final,
        blend(z + np.clip(model.agreement_ / 2.0, 0, 1) * d + h),
    ]
    row = {k: m.risk(yt, q) for k, q in zip(FIELDS, values, strict=True)}
    return {
        **dict(zip(m.KEY, j[:4], strict=True)),
        **row,
        "replay": int(model.replay_),
        "term": int(model.target_ is not None),
        "stump": model.simple_weight_,
        "fallback": int(model.fallback_),
    }


def verify(x):
    v = x.set_index(m.KEY)
    raw = pd.read_csv(m.HERE / "linear_guard.csv.gz").set_index(m.KEY)
    extra = (
        pd.read_csv(m.HERE / "target_rows.csv.gz")
        .query("model=='local_24_soft'")
        .set_index(m.KEY)
    )
    assert len(v) == len(raw) == len(extra) == 1016 and v.index.is_unique
    for name, file, key in [
        ("Signal", raw, "Signal"),
        ("Linear", raw, "half"),
        ("Guard", raw, "half_guard"),
        ("Target", extra, "extra"),
        ("term", extra, "used"),
    ]:
        e = (v[name] - file.loc[v.index, key]).abs().max()
        print(name, e)
        assert e < 1e-9
    return True


def stats(x):
    z = x[x.panel == "sim"]
    groups = [
        ("all", x[x.panel != "sim"]),
        *z.groupby("task"),
        ("three", z[z.task.isin(["xor", "shift", "switch"])]),
    ]
    for group, f in groups:
        unit = "task" if group == "all" else "repeat"
        for b, q in [(0, f), *f.groupby("B")]:
            u = q.groupby(unit)[FIELDS].mean()
            for model in FIELDS[1:]:
                for ref in ["Signal", "Guard"] if model == "Blend" else ["Signal"]:
                    yield {
                        "group": group,
                        "B": b,
                        "model": model,
                        "ref": ref,
                        **compare(u[model], u[ref]),
                        "n_term": int(q.term.sum()),
                        "n_replay": int(q.replay.sum()),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--check", action="store_true")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    file = m.HERE / "blend_pilot.csv"
    dest = m.HERE / "blend_summary.csv"
    if a.check:
        x = pd.read_csv(file)
    else:
        with ProcessPoolExecutor(a.workers, initializer=init) as pool:
            x = pd.DataFrame(pool.map(one, [*m.cases("pilot"), *m.cases("synthetic")]))
    verify(x)
    out = pd.DataFrame(stats(x))
    if a.check or a.replay:
        for f, d in [(file, x), (dest, out)]:
            pd.testing.assert_frame_equal(
                pd.read_csv(f), d, check_dtype=False, atol=1e-10, rtol=1e-10
            )
    else:
        x.to_csv(file, index=False, float_format="%.17g")
        out.to_csv(dest, index=False, float_format="%.17g")
    print(
        out.query(
            "group in ['all','noise','three'] and ref=='Signal' and model in ['Blend','Damped']"
        )
        .round(6)
        .to_string(index=False)
    )
