"""Reproduce all stored predictions and vary only the final pair correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import budget69 as budget
import numpy as np
import pandas as pd
import sim69
from analysis69 import HERE, SPLIT, compare, load, output, stop
from control69 import alternatives, cases
from pilot69 import loss

OTHERS = ["Off", "Force", "Smooth", "Binary"]


def replay(item):
    j, table, sim = item
    if sim:
        x, y, test, yt, folds, seed = j[-1]
        assert table.case_hash.eq(
            budget.digest(
                np.concatenate([x.ravel(), y, test.ravel(), yt, np.array(j[-2])])
            )
        ).all()
        meta = dict(zip(sim69.KEYS, j[:5], strict=True))
    else:
        meta, x, y, test, yt, folds, seed = budget.ss.real(j)
        assert table.data_hash.eq(budget.matrix_hash(j)).all()
    for k, v in meta.items():
        assert table[k].eq(v).all(), k
    assert table.seed.eq(seed).all()
    init = np.full(len(test), float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))))
    cap = budget.ceiling(x.shape[1])
    checked = common = 0
    worst = 0.0
    alt = {name: np.zeros(len(test)) for name in OTHERS}
    refs = {}
    kept = active = 0
    final = init
    for name in budget.METHODS:
        prefix = np.zeros(len(test))
        for r in table[table.model == name].sort_values("step").itertuples():
            i = int(r.step)
            if not i:
                z = init
            else:
                s = budget.stream_seed(seed, i - 1)
                assert r.member_seed == s
                model = budget.fit(name, x, y, folds, s)
                assert int(getattr(model, "target_", None) is not None) == r.targeted
                pred = model.decision_function(test)
                prefix += pred
                z = prefix / i
                if name == "Probe" and r.fit_ns <= cap:
                    assert i == kept + 1
                    kept = i
                    active += int(model.replay_)
                    final = z
                    off, force, smooth = alternatives(model, x, y, test)
                    binary = force if model.replay_ else off
                    for k, v in zip(OTHERS, (off, force, smooth, binary), strict=True):
                        alt[k] += v
                        refs[k, i] = budget.digest(alt[k] / i)
                if (name, i) in refs:
                    assert refs[name, i] == r.digest, (meta, name, i)
                    common += 1
                if not sim:
                    assert r.repeat_count == getattr(model, "repeat_count_", 0)
                    assert r.permits == getattr(model, "permits_", 0)
                    assert r.approved == len(getattr(model, "approved_", ()))
                    assert abs(r.weight - getattr(model, "target_weight_", 0)) < 1e-12
            assert budget.digest(z) == r.digest, (meta, name, i)
            computed = {"loss": loss(yt, z)} if sim else budget.ss.study.metrics(yt, z)
            for k, val in computed.items():
                target = getattr(r, k)
                if np.isnan(val):
                    assert np.isnan(target)
                else:
                    worst = max(worst, abs(target - val))
                    assert worst < 1e-10
            checked += 1
    assert checked == len(table)
    record = {k: meta[k] for k in (sim69.KEYS if sim else SPLIT)}
    record.update(
        points=checked,
        common=common,
        worst=worst,
        members=kept,
        active=active,
        digest=budget.digest(final),
        Probe=loss(yt, final),
    )
    for k, v in alt.items():
        record[k] = loss(yt, v / kept if kept else init)
    return record


def alignment(sim):
    if sim:
        z, cap = sim69.load()
        retained = z[z.fit_ns <= cap].groupby(sim69.GROUP).tail(1)
        keys = sim69.KEYS
    else:
        z, _, cap = load("transfer")
        retained = stop(z, "cpu", cap)
        keys = SPLIT
    return z, retained[retained.model == "Probe"].set_index(keys), keys


def audit(sim, workers, check):
    tag = "sim" if sim else "transfer"
    z, retained, keys = alignment(sim)
    name = tag + "_replay"
    if check:
        df = pd.read_csv(HERE / (name + ".csv"))
    else:
        groups = {k: g for k, g in z.groupby(keys)}
        jobs = cases(690203, 1) if sim else budget.jobs(*budget.profile(tag)[1:])
        work = ((j, groups[tuple(j[: len(keys)])], sim) for j in jobs)
        rows = []
        with ProcessPoolExecutor(
            workers, initializer=budget.warm, initargs=("transfer",)
        ) as pool:
            for i, rec in enumerate(pool.map(replay, work), 1):
                rows.append(rec)
                if i % 90 == 0:
                    print(tag, i, flush=True)
        df = pd.DataFrame(rows)
        output(df, name, (HERE / (name + ".csv")).exists())
    f = df.set_index(keys).reindex(retained.index)
    assert len(df) == len(f) == len(retained)
    assert f.digest.eq(retained.digest).all() and f.members.eq(retained.step).all()
    np.testing.assert_allclose(f.Probe, retained.loss, rtol=0, atol=1e-12)
    assert int(df.points.sum()) == len(z) and df.worst.max() < 1.0e-10
    assert df.active.between(0, df.members).all()
    print(
        tag,
        "points",
        len(z),
        "common",
        df.common.sum(),
        "max error",
        df.worst.max(),
        flush=True,
    )
    data = []
    for group, g in (
        [("all", df), *df.groupby("law")]
        if sim
        else [("all", df), *df.groupby("panel")]
    ):
        for b in (0, 64, 128):
            h = g if not b else g[g.B == b]
            q = h.groupby("task")[["Probe", *OTHERS]].mean()
            for a, c in [
                *(("Probe", k) for k in OTHERS),
                ("Binary", "Off"),
                ("Force", "Off"),
            ]:
                data.append(
                    {
                        "group": group,
                        "B": b,
                        "left": a,
                        "right": c,
                        **compare(q[a], q[c]),
                    }
                )
    output(pd.DataFrame(data), tag + "_fixed", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=["transfer", "sim"])
    cli.add_argument("--workers", type=int, default=20)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    audit(args.tag == "sim", args.workers, args.check)
