"""Source and cost sensitivity for 067, with one vote per task or family."""

import argparse

import numpy as np
import pandas as pd
from analysis67 import HERE, KEY, SPLIT, compare, load, output, stop


def subsets(tag, frame):
    tasks = set(frame.task)
    groups = {"all": tasks}
    if tag == "external":
        raw = pd.read_csv(HERE / "panel_stats.csv")
        panel = raw[raw.status.eq("include")]
        assert tasks == set(panel.task)
        assert (
            frame.set_index("task")
            .data_hash.eq(
                frame.task.map(
                    dict(zip(panel.task, panel.sha256, strict=True))
                ).to_numpy()
            )
            .all()
        )
        groups["unique80"] = set(panel[panel.sensitive.eq(0)].task)
        groups["compressed"] = set(panel[panel.sensitive.eq(1)].task)
        families = {}
        for i, k in enumerate(raw.task, start=1):
            if k not in tasks:
                continue
            key = next(
                (
                    str(a[0])
                    for a in ((1, 2), (4, 5, 10), (6, 7), (8, 9, 12, 13))
                    if i in a
                ),
                str(i),
            )
            families[k] = key
        first = {}
        for name, f in families.items():
            first.setdefault(f, name)
        groups["family_first"] = set(first.values())
        groups["family_mean"] = tasks
    else:
        families = {}
    return groups, families


def rows(tag, z, methods, cap):
    f = stop(z, "cpu", cap)
    groups, families = subsets(tag, f)
    groups["all_ready"] = groups["all"] - set(f[f.timeout].task)
    groups["main_ready"] = groups["all"] - set(
        f[f.timeout & f.model.isin(["Blend", "Gate", "CatWide"])].task
    )
    x = f[f.model.eq("Blend")].set_index(SPLIT)
    tick = stop(z, "cpu", cap - 15625000)
    early = tick[tick.model.eq("Blend")].set_index(SPLIT).reindex(x.index)
    curve = z.set_index(KEY + ["step"]).loss
    for other in methods[1:]:
        a = f[f.model.eq(other)].set_index(SPLIT).reindex(x.index)
        steps = np.minimum(a.step, x.step)

        def common(method, steps=steps):
            index = pd.MultiIndex.from_arrays(
                [*zip(*x.index, strict=True), np.repeat(method, len(x)), steps],
                names=KEY + ["step"],
            )
            return curve.reindex(index).to_numpy()

        normal = pd.DataFrame({"x": x.loss, "y": a.loss})
        equal = pd.DataFrame({"x": common("Blend"), "y": common(other)}, index=x.index)
        assert not equal.isna().any().any()
        q = normal.groupby(level="task").mean()
        valid = (
            normal[(x.fallback == 0) & ~x.timeout & ~a.timeout]
            .groupby(level=["task", "B"])
            .mean()
        )
        fitted = (
            valid[valid.groupby(level=0).transform("size") == 2].groupby(level=0).mean()
        )
        samples = {
            "equal_seeds": equal.groupby(level="task").mean(),
            "tick": pd.DataFrame({"x": early.loss, "y": a.loss})
            .groupby(level="task")
            .mean(),
            "fitted_only": fitted,
        }
        for scope, keep in groups.items():
            data = q[q.index.isin(keep)]
            if scope == "family_mean":
                data = data.rename(index=families).groupby(level=0).mean()
            samples[scope] = data
        for scope, data in samples.items():
            if data.empty:
                continue
            level = 0.975 if other in ["Gate", "CatWide"] else 0.95
            yield {"scope": scope, "other": other, **compare(data.x, data.y, level)}


def counts(z, cap):
    f = z[(z.step > 0) & z.fit_ns.le(cap) & z.model.eq("Blend")].copy()
    f["has_stumps"] = f.simple.gt(0)
    f["allowed"] = f.approved.gt(0)
    f["used"] = f.repeat_count.gt(0)
    f["weighted_but_fresh"] = f.active.eq(1) & ~f.used
    f["used_with_interaction"] = f.used & f.interaction.gt(0)
    for name, p in [("all", f), *f.groupby("task")]:
        for b, q in [(0, p), *p.groupby("B")]:
            yield {
                "group": name,
                "B": b,
                "seeds": len(q),
                "splits": len(q.groupby(SPLIT)),
                "splits_with_replay": len(q[q.used].groupby(SPLIT)),
                "tasks": q.task.nunique(),
                "tasks_with_replay": q[q.used].task.nunique(),
                **{
                    key: int(q[key].sum())
                    for key in [
                        "nominees",
                        "approved",
                        "has_stumps",
                        "allowed",
                        "active",
                        "weighted_but_fresh",
                        "used",
                        "used_with_interaction",
                        "repeat_count",
                        "targeted",
                    ]
                },
            }


def price(z, cap):
    f = z[z.fallback.eq(0)]
    raw = f.groupby(KEY).tail(1)
    retained = f[f.fit_ns.le(cap.loc[f.index])].groupby(KEY).tail(1)
    for name in sorted(f.model.unique()):
        for b in (0, 64, 128):
            a = raw[raw.model.eq(name)]
            h = retained[retained.model.eq(name)]
            if b:
                a = a[a.B == b]
                h = h[h.B == b]
            yield {
                "model": name,
                "B": b,
                "splits": len(h),
                "missed": int(h.step.eq(0).sum()),
                "fit_s": h.fit_ns.mean() * 1e-9,
                "pred_s": h.pred_ns.mean() * 1e-9,
                "total_s": a.fit_ns.mean() * 1e-9,
                "overshoot_s": (a.fit_ns - cap.loc[a.index]).mean() * 1e-9,
                "max_overshoot_s": (a.fit_ns - cap.loc[a.index]).max() * 1e-9,
            }


def main(tag, check):
    z, methods, cap = load(tag)
    output(pd.DataFrame(rows(tag, z, methods, cap)), tag + "_audit", check)
    output(pd.DataFrame(counts(z, cap)), tag + "_activity", check)
    output(pd.DataFrame(price(z, cap)), tag + "_price", check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.tag, args.check)
