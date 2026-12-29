"""Verify branch records and aggregate with one vote per source matrix."""

import branch_core as core
import numpy as np
import pandas as pd
from scipy.stats import t as student

KEY = ["task", "repeat", "B", "law"]
EPS = 1e-12


def audit(cases, windows):
    assert len(cases) == 592 and not cases.duplicated(KEY).any()
    assert set(cases.B) == {64, 128} and set(cases.repeat) == set(range(4))
    assert cases.groupby(["task", "law"]).size().eq(8).all()
    assert (cases.law == "observed").sum() == 112
    trained = cases[cases.skip == 0]
    assert len(windows) == len(trained) * core.N_SLOTS
    assert not windows.duplicated(KEY + ["t"]).any()
    w = windows.merge(trained, on=KEY, how="inner", validate="many_to_one")
    assert len(w) == len(windows)
    for (seed,), g in w.groupby(["seed"]):
        expected = np.sort(
            np.random.default_rng([690733, int(seed)]).permutation(np.arange(1, 113))[
                : core.N_SLOTS
            ]
        )
        assert len(g) % core.N_SLOTS == 0
        assert np.array_equal(g.t.to_numpy(), np.tile(expected, len(g) // core.N_SLOTS))
    assert w.groupby(KEY).size().eq(core.N_SLOTS).all()
    assert set(w.slot) <= {"planned", "single", "same", "missing", "different"}
    assert w.loc[w.slot != "different", "switched"].eq(0).all()
    assert (
        w.loc[w.slot == "single", ["known", "approved", "repeated"]].eq(0).all().all()
    )
    assert w.loc[w.known == 1, "truth"].eq(1).all()
    assert w.loc[w.known == 1, "true_won"].eq(1).all()
    assert (
        w.loc[w.known == 1, "approved"].eq(w.loc[w.known == 1, "true_approved"]).all()
    )
    assert w.loc[w.switched == 1, ["displaced", "repeated"]].sum(axis=1).ge(1).all()
    for h in core.HORIZONS:
        cols = [f"{k}{h}" for k in ("train", "test", "rms", "max")]
        assert np.isfinite(w[cols]).all().all()
        assert w.loc[w.switched == 0, cols].eq(0).all().all()
        assert w[cols[2]].ge(0).all() and (w[cols[3]] >= w[cols[2]] - EPS).all()
        assert (w[cols[1]].abs() <= w[cols[3]] + EPS).all()
    return w


def sections(g):
    eligible = g.slot == "different"
    a = g.approved == 1
    k = g.known == 1
    active = g.active == 1
    yield "all", g, None
    yield "auto", g, a & active
    for name, mask in (
        ("same", g.slot == "same"),
        ("different", eligible),
        ("switched", g.switched == 1),
        ("approved", eligible & a),
        ("enabled", eligible & a & active),
        ("true", eligible & k),
        ("true_ok", eligible & k & a),
        ("true_auto", eligible & k & a & active),
        ("true_no", eligible & k & ~a),
        ("not_true_ok", eligible & ~k & a & g.law.ne("observed")),
        ("displaced", eligible & g.displaced.eq(1)),
    ):
        if mask.any():
            yield name, g.loc[mask], None


def estimate(d, h, permit, unconditional):
    test = d[f"test{h}"]
    train = d[f"train{h}"]
    rms = d[f"rms{h}"]
    touched = d[f"max{h}"] > EPS
    switched = d.switched == 1
    if permit is not None:
        test = test.where(permit, 0.0)
        train = train.where(permit, 0.0)
        rms = rms.where(permit, 0.0)
        touched = touched & permit
        switched = switched & permit
    by_task = test.groupby(d.task).mean()
    mean = by_task.mean()
    count = len(by_task)
    width = (
        student.ppf(0.975, count - 1) * by_task.sem()
        if unconditional and count > 1
        else np.nan
    )
    return {
        "tasks": count,
        "histories": len(d[KEY].drop_duplicates()),
        "slots": len(d),
        "switched": switched.sum(),
        "changed": touched.sum(),
        "wins": (test < -EPS).sum(),
        "ties": (test.abs() <= EPS).sum(),
        "losses": (test > EPS).sum(),
        "train_win_test_loss": ((train < -EPS) & (test > EPS)).sum(),
        "train_delta": train.groupby(d.task).mean().mean(),
        "rms": rms.groupby(d.task).mean().mean(),
        "estimate": mean,
        "lo": mean - width,
        "hi": mean + width,
        "task_wins": (by_task < -EPS).sum(),
        "task_losses": (by_task > EPS).sum(),
    }


def summarize(cases, w):
    stats, sizes = [], []
    for law, raw in cases.groupby("law", sort=True):
        for b in (0, 64, 128):
            c = raw if b == 0 else raw[raw.B == b]
            g = w[(w.law == law) & ((b == 0) | (w.B == b))]
            sizes.append(
                {
                    "law": law,
                    "B": b,
                    "cases": len(c),
                    "skip": c.skip.sum(),
                    "active": c.active.sum(),
                    "true_nominated": c.true_nominated.sum(),
                    "true_approved": c.true_approved.sum(),
                    "true_won": c.true_won.sum(),
                    "true_joint": c.true_joint.sum(),
                    "slots": len(g),
                    "planned": (g.slot == "planned").sum(),
                    "same": (g.slot == "same").sum(),
                    "single": (g.slot == "single").sum(),
                    "missing": (g.slot == "missing").sum(),
                    "different": (g.slot == "different").sum(),
                    "approved": ((g.slot == "different") & g.approved.eq(1)).sum(),
                    "enabled": (
                        (g.slot == "different") & g.approved.eq(1) & g.active.eq(1)
                    ).sum(),
                    "switched": g.switched.sum(),
                    "previous_wins": g.loc[g.slot == "different", "repeated"].sum(),
                    "reserve_was_winner": g.displaced.sum(),
                }
            )
            for scope, d, permit in sections(g):
                for h in core.HORIZONS:
                    stats.append(
                        {
                            "law": law,
                            "B": b,
                            "scope": scope,
                            "horizon": h,
                            **estimate(d, h, permit, scope in ("all", "auto")),
                        }
                    )
    return pd.DataFrame(sizes), pd.DataFrame(stats)


def report(cases, windows, check):
    w = audit(cases, windows)
    counts, stats = summarize(cases, w)
    assert (stats.wins + stats.ties + stats.losses == stats.slots).all()
    assert (
        stats.loc[stats.scope == "same", ["estimate", "rms", "train_delta"]]
        .eq(0)
        .all()
        .all()
    )
    for stem, frame in (("branch_counts", counts), ("branch_summary", stats)):
        path = core.HERE / (stem + ".csv")
        if not check:
            frame.to_csv(path, mode="x", index=False)
        pd.testing.assert_frame_equal(
            pd.read_csv(path), frame, check_dtype=False, atol=1e-13, rtol=1e-13
        )
    print(counts[counts.B == 0].to_string(index=False))
    shown = stats[
        (stats.B == 0) & stats.scope.isin(["all", "auto"]) & (stats.horizon == 16)
    ]
    print(
        shown[
            ["law", "scope", "tasks", "slots", "wins", "losses", "estimate", "lo", "hi"]
        ].to_string(index=False)
    )
