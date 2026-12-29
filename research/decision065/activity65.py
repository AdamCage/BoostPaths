"""Post-hoc comparison of equally long Decision and DirectFresh prefixes."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SPLIT = ["panel", "task", "repeat", "B"]
TRACE = [*SPLIT, "model"]
PAIR = [*SPLIT, "step"]
MODELS = ["Decision", "DirectFresh"]
CONTROLS = ["madelon", "climate"]
ROLES = ["fixed", "no_fit", "same", "other", "active"]


def constant(row):
    pos = int(row.positives)
    value = np.log((pos + 0.5) / (row.B - pos + 0.5))
    return sha256(np.full(row.test_count, value, dtype="<f8").tobytes()).hexdigest()


def read(tag, size, repeats, cap):
    # No model or dataset loaders. The two archived trajectories are the only inputs.
    raw = pd.read_csv(
        HERE / f"{tag}_curve.csv.gz",
        converters=dict.fromkeys(
            ["loss", "brier", "auc", "rho"], lambda v: float(v) if v else np.nan
        ),
    )
    assert raw.digest.str.fullmatch("[a-f0-9]{64}").all()
    all_zero = raw.loc[raw.step == 0]
    assert all_zero.groupby(SPLIT).digest.nunique().eq(1).all()
    assert all_zero.groupby(SPLIT).model.nunique().eq(raw.model.nunique()).all()
    z = raw[raw.model.isin(MODELS)].sort_values(TRACE + ["step"]).copy()
    assert not z.duplicated(TRACE + ["step"]).any()
    assert z.groupby(SPLIT).model.nunique().eq(2).all()
    assert z.task.nunique() == size
    assert z.groupby("task").panel.nunique().eq(1).all()
    assert set(z.B) == {64, 128}
    assert z.groupby(["task", "B"]).repeat.nunique().eq(repeats).all()
    assert z.groupby(SPLIT).ngroups == size * 2 * repeats
    fields = [
        "p",
        "train_hash",
        "test_hash",
        "fold_hash",
        "test_count",
        "seed",
        "positives",
        "fallback",
    ]
    assert z.groupby(SPLIT)[fields].nunique(dropna=False).eq(1).all().all()
    assert z.fallback.eq((z.positives < 3) | (z.B - z.positives < 3)).all()
    assert z.loc[z.fallback == 1, "step"].eq(0).all()
    assert z.step.eq(z.groupby(TRACE).cumcount()).all()
    assert z.groupby(TRACE).fit_ns.diff().fillna(0).ge(0).all()
    end = z[z.fallback == 0].groupby(TRACE).tail(1)
    assert end.fit_ns.ge(cap * 10**9).all()
    assert z.drop(end.index).fit_ns.lt(cap * 10**9).all()
    assert np.isfinite(z[["loss", "brier"]]).all().all()
    starts = z[z.step == 0]
    assert starts[["fit_ns", "replays", "permits", "repeat_count"]].eq(0).all().all()
    assert starts.member_seed.eq(starts.seed).all()
    for row in starts.drop_duplicates(SPLIT).itertuples():
        assert row.digest == constant(row)
    sequence = z[z.step > 0].drop_duplicates(["seed", "step", "member_seed"])
    for row in sequence.itertuples():
        expected = (
            row.seed
            if row.step == 1
            else np.random.default_rng([row.seed, 641901, row.step - 1]).integers(
                1 << 30
            )
        )
        assert row.member_seed == expected
    assert (
        z.loc[z.model == "DirectFresh", ["repeat_count", "replays", "permits"]]
        .eq(0)
        .all()
        .all()
    )
    for model, policy in zip(MODELS, ["auto", "fresh"], strict=True):
        assert z.loc[(z.step > 0) & (z.model == model), "policy"].eq(policy).all()
    assert z.repeat_count.between(0, z.permits).all() and z.permits.le(254).all()
    z["executed"] = z.repeat_count.gt(0)
    assert z.replays.eq(z.groupby(TRACE).executed.cumsum()).all()
    q = (
        z[z.model == "Decision"]
        .merge(
            z[z.model == "DirectFresh"][
                PAIR
                + ["fit_ns", "member_seed", "digest", "loss", "brier", "auc", "rho"]
            ],
            on=PAIR,
            suffixes=("", "_f"),
            validate="one_to_one",
        )
        .sort_values(PAIR)
    )
    assert q.member_seed.eq(q.member_seed_f).all()
    common = z.groupby(TRACE).step.max().groupby(SPLIT).min()
    assert len(q) == int((common + 1).sum())
    assert q.step.eq(q.groupby(SPLIT).cumcount()).all()
    q["different"] = q.digest.ne(q.digest_f)
    q["active"] = q.replays.gt(0)
    q["no_final_diff"] = q.different & ~q.active
    q["rho_diff"] = q.rho.ne(q.rho_f)
    assert not q.loc[q.step == 0, "different"].any()
    same = q[~q.different]
    for metric in ("loss", "brier", "auc"):
        np.testing.assert_array_equal(same[metric], same[metric + "_f"])
    return z, q


def roles(f):
    return np.select(
        [f.fallback == 1, f.step == 0, f.active, f.different],
        ["fixed", "no_fit", "active", "other"],
        default="same",
    )


def match(z, q, cap):
    limit = cap * 10**9
    # Number of models completed on each side under the same fit-time cap.
    best = (
        z[z.fit_ns <= limit]
        .groupby(TRACE)
        .tail(1)
        .pivot(index=SPLIT, columns="model", values=["step", "loss"])
    )
    best.columns = ["_".join(v) for v in best.columns]
    f = q[(q.fit_ns <= limit) & (q.fit_ns_f <= limit)].copy()
    f["status"] = roles(f)
    f["unused_permit"] = (f.permits > 0) & ~f.executed
    f["prior_active"] = f.active & ~f.executed
    f["rho_no_final"] = f.rho_diff & ~f.active
    f["first_exec"] = f.step.where(f.executed)
    f["first_change"] = f.step.where(f.different)
    f["delta"] = f.loss - f.loss_f
    counts = f.groupby(SPLIT).agg(
        first_exec=("first_exec", "min"),
        first_change=("first_change", "min"),
        active_prefixes=("active", "sum"),
        changed_prefixes=("different", "sum"),
        no_final_diff_prefixes=("no_final_diff", "sum"),
        unused_permits=("unused_permit", "sum"),
        total_permissions=("permits", "sum"),
        total_executions=("repeat_count", "sum"),
        rho_no_final=("rho_no_final", "sum"),
        rho_changes=("rho_diff", "sum"),
    )
    cols = SPLIT + [
        "p",
        "fallback",
        "step",
        "status",
        "replays",
        "different",
        "loss",
        "loss_f",
        "delta",
        "fit_ns",
        "fit_ns_f",
    ]
    last = f.groupby(SPLIT).tail(1)[cols].set_index(SPLIT).join(counts).join(best)
    last["own_delta"] = last.loss_Decision - last.loss_DirectFresh
    last["length_difference"] = last.own_delta - last.delta
    for model in MODELS:
        last["step_" + model] = last["step_" + model].astype(int)
    assert last.step.eq(np.minimum(last.step_Decision, last.step_DirectFresh)).all()
    assert last.replays.le(last.active_prefixes).all()
    assert last.step.sum() == len(f) - len(last)
    assert last.loc[last.status.isin(["same", "fixed", "no_fit"]), "delta"].eq(0).all()
    assert (
        last.loc[last.step_Decision == last.step_DirectFresh, "length_difference"]
        .eq(0)
        .all()
    )
    assert last.first_exec.notna().eq(last.status == "active").all()
    assert last.changed_prefixes.le(last.step).all()
    return last.reset_index(), f


def sections(tag, points):
    if tag == "known":
        yield "known93", points
    else:
        ordinary = points[~points.task.isin(CONTROLS)]
        yield "applied13", ordinary
        yield "without_wilt12", ordinary[ordinary.task != "wilt"]
        yield "narrow9", ordinary[ordinary.p <= 64]
        yield "wide4", ordinary[ordinary.p > 64]
        yield "controls2", points[points.task.isin(CONTROLS)]


def interval(task_deltas):
    d = task_deltas.mean()
    eps = (
        t.ppf(0.975, len(task_deltas) - 1) * task_deltas.sem()
        if len(task_deltas) > 1
        else np.nan
    )
    return d - eps, d + eps


def describe(f):
    active = f.status == "active"
    other = f.status == "other"
    task = f.groupby("task")
    assert task.size().nunique() == 1
    assert task.B.nunique().nunique() == 1
    assert f.groupby(["task", "B"]).size().nunique() == 1
    d = task.delta.mean()
    lo, hi = interval(d)
    row = {
        "tasks": len(d),
        "splits": len(f),
        "trained": int((f.step > 0).sum()),
        "active_tasks": int(f.loc[active, "task"].nunique()),
        "changed_tasks": int(f.loc[f.different, "task"].nunique()),
        "seeds": int(f.step.sum()),
        "seeds_executed": int(f.replays.sum()),
        "seeds_permit_only": int(f.unused_permits.sum()),
        "executions": int(f.total_executions.sum()),
        "permissions": int(f.total_permissions.sum()),
        "first_late": int(f.first_exec.gt(1).sum()),
        "active_prefixes": int(f.active_prefixes.sum()),
        "no_final_diff_prefixes": int(f.no_final_diff_prefixes.sum()),
        "changed_prefixes": int(f.changed_prefixes.sum()),
        "diff_end": int(f.different.sum()),
        "first_diff_late": int(f.first_change.gt(1).sum()),
        "returned_equal": int((f.first_change.notna() & ~f.different).sum()),
        "diff_before_active": int((f.first_change < f.first_exec).sum()),
        "rho_no_final": int(f.rho_no_final.sum()),
        "other_with_rho_change": int((other & f.rho_no_final.gt(0)).sum()),
        "decision": f.loss.mean(),
        "fresh": f.loss_f.mean(),
        "delta": d.mean(),
        "low": lo,
        "high": hi,
        "active_mean": f.loc[active, "delta"].mean(),
        "active_abs": f.loc[active, "delta"].abs().mean(),
        "active_better": int((f.loc[active, "delta"] < 0).sum()),
        "active_part": f.delta.where(active, 0).mean(),
        "other_mean": f.loc[other, "delta"].mean(),
        "other_abs": f.loc[other, "delta"].abs().mean(),
        "other_better": int((f.loc[other, "delta"] < 0).sum()),
        "other_part": f.delta.where(other, 0).mean(),
        "different_size": int(f.step_Decision.ne(f.step_DirectFresh).sum()),
        "own_delta": f.own_delta.mean(),
        "length_difference": f.length_difference.mean(),
    }
    for key in ROLES:
        row[key] = int(f.status.eq(key).sum())
    assert sum(row[k] for k in ROLES) == len(f)
    np.testing.assert_allclose(
        row["delta"], row["active_part"] + row["other_part"], atol=1e-14
    )
    return row


def verify_prefixes(tag, cap, f, q):
    out = []
    for group, part in sections(tag, f):
        full = q[q.task.isin(part.task)]
        for scope, z in [("all_recorded", full), ("within_cap", part)]:
            for stage, mask in [
                ("zero", z.step == 0),
                ("positive", z.step > 0),
                ("no_final", (z.step > 0) & ~z.active),
                ("current_exec", z.executed),
                ("earlier_only", z.active & ~z.executed),
            ]:
                a = z.loc[mask]
                out.append(
                    {
                        "group": group,
                        "cpu_s": cap,
                        "scope": scope,
                        "stage": stage,
                        "prefixes": len(a),
                        "equal": int((~a.different).sum()),
                        "different": int(a.different.sum()),
                        "rho_diff": int(a.rho_diff.sum()),
                        "permits": int(a.permits.sum()),
                        "executions": int(a.repeat_count.sum()),
                    }
                )
    return out


def output(name, table, check):
    path = HERE / f"activity_{name}.csv"
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            table,
            check_dtype=False,
            check_exact=False,
            atol=2e-13,
            rtol=2e-11,
        )
    else:
        table.to_csv(path, index=False, float_format="%.17g")


def main(check):
    detail, tasks, summary, audit = [], [], [], []
    for tag, size, reps, caps in [("known", 93, 4, [1]), ("openwide", 15, 6, [3, 1])]:
        z, q = read(tag, size, reps, max(caps))
        for cap in caps:
            last, f = match(z, q, cap)
            detail.append(last.assign(cpu_s=cap))
            audit.extend(verify_prefixes(tag, cap, f, q))
            for group, part in sections(tag, last):
                for b in (0, 64, 128):
                    obs = part if b == 0 else part[part.B == b]
                    summary.append(
                        {"group": group, "cpu_s": cap, "B": b, **describe(obs)}
                    )
                if group not in ("known93", "applied13", "controls2"):
                    continue
                for task, obs in part.groupby("task"):
                    stats = describe(obs)
                    tasks.append(
                        {
                            "group": group,
                            "cpu_s": cap,
                            "task": task,
                            "p": int(obs.p.iloc[0]),
                            "contribution": stats["delta"] / part.task.nunique(),
                            **stats,
                        }
                    )
    totals = pd.DataFrame(summary)
    output("splits", pd.concat(detail, ignore_index=True), check)
    output("tasks", pd.DataFrame(tasks), check)
    output("summary", totals, check)
    output("audit", pd.DataFrame(audit), check)
    print(
        totals.query("B == 0")[
            [
                "group",
                "cpu_s",
                "seeds",
                "seeds_executed",
                "trained",
                "active",
                "other",
                "delta",
                "own_delta",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
