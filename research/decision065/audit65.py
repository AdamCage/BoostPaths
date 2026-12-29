"""Audit timeout, quantization and equal-prefix sensitivity without evaluating new models."""

import argparse

import numpy as np
import pandas as pd
from analysis65 import KEY, SPLIT, compare, load, output, stop


def mask(name):
    if name == "cost":
        return ["Fresh", "Always"]
    return ["Gate", "CatWide" if name == "openwide" else "CatPath"]


def ready(df):
    return set(df.task) - set(df.loc[df.timeout, "task"])


def check_first(z, tag):
    a = z[z.step == 1].set_index(KEY).sort_index()
    h = a.digest.unstack()
    target = "PrefixPair" if tag == "cost" else "Decision"
    if tag == "cost":
        selected = a.xs(target, level="model")
        assert np.array_equal(
            h.PrefixPair, np.where(selected.policy == "coverage", h.Always, h.Fresh)
        )
        return
    q = a.xs(target, level="model")
    assert q.repeat_count.ge(0).all() and q.repeat_count.le(q.permits).all()
    assert q.permits.le(254).all()
    assert q.replays.eq(q.repeat_count.gt(0)).all()
    assert a.xs("DirectAlways", level="model").permits.eq(254).all()
    assert a.xs("DirectFresh", level="model").repeat_count.eq(0).all()
    assert a.xs("DirectOff", level="model").repeat_count.eq(0).all()


def trigger(z, tag):
    first = z[z.step == 1].set_index(KEY)
    h = first.digest.unstack()
    loss = first.loss.unstack()
    target = "PrefixPair" if tag == "cost" else "Decision"
    fresh, always = (
        ("Fresh", "Always") if tag == "cost" else ("DirectFresh", "DirectAlways")
    )
    a = first.xs(target, level="model").reindex(h.index)
    flag = a.replays.eq(1)
    for n in (0, 64, 128):
        b = a.index.get_level_values("B")
        for group, index in [("all", flag | ~flag), ("used", flag), ("unused", ~flag)]:
            use = index if not n else index & (b == n)
            if not use.any():
                continue
            x = loss[use]
            yield {
                "B": n,
                "group": group,
                "observations": len(x),
                "tasks": x.index.get_level_values("task").nunique(),
                "active": int(flag[use].sum()),
                "same_fresh": int(h.loc[use, target].eq(h.loc[use, fresh]).sum()),
                "same_always": int(h.loc[use, target].eq(h.loc[use, always]).sum()),
                "delta_fresh": (x[target] - x[fresh]).mean(),
                "delta_always": (x[target] - x[always]).mean(),
                "mean_extra": a.loc[use, "repeat_count"].mean()
                if tag != "cost"
                else np.nan,
            }


def rows(tag, z, methods, cap):
    a = stop(z, "cpu", cap)
    target = methods[0]
    primary = [target, *mask(tag)]
    tables = set(a.task) - ({"madelon", "climate"} if tag == "openwide" else set())
    ok_all = ready(a)
    ok_main = ready(a[a.model.isin(primary)])
    early = stop(z, "cpu", cap - 15_625_000)
    x = a[a.model == target].set_index(SPLIT)
    e = early[early.model == target].set_index(SPLIT)
    curve = z.set_index(KEY + ["step"]).loss
    for other in methods[1:]:
        y = a[a.model == other].set_index(SPLIT).reindex(x.index)
        steps = np.minimum(x.step, y.step)

        def common(method, steps=steps):
            keys = pd.MultiIndex.from_arrays(
                [*zip(*x.index, strict=True), np.repeat(method, len(x)), steps],
                names=KEY + ["step"],
            )
            return curve.reindex(keys).to_numpy()

        main = pd.DataFrame({"x": x.loss, "y": y.loss})
        same = pd.DataFrame({"x": common(target), "y": common(other)}, index=x.index)
        assert np.isfinite(same).all().all()
        tick = pd.DataFrame({"x": e.loss, "y": y.loss})
        for name, f in [
            ("full", main),
            ("all_ready", main),
            ("main_ready", main),
            ("equal_seeds", same),
            ("tick", tick),
        ]:
            q = f.groupby(level="task").mean()
            keep = tables.copy()
            if name == "all_ready":
                keep &= ok_all
            if name == "main_ready":
                keep &= ok_main
            q = q[q.index.isin(keep)]
            if len(q) < 2:
                continue
            row = compare(q.x, q.y, 0.975 if other in primary else 0.95)
            yield {"scope": name, "other": other, **row}


def main(tag, check):
    z, methods, cap = load(tag)
    check_first(z, tag)
    output(pd.DataFrame(rows(tag, z, methods, cap)), tag + "_audit", check)
    output(pd.DataFrame(trigger(z, tag)), tag + "_trigger", check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.tag, args.check)
