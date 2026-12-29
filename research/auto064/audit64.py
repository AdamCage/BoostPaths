"""Independent replay of 064 timing decisions and task contrasts from saved traces."""

import argparse
import itertools
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
MODELS = ("AutoPair", "Gate", "GateFull", "CatFast", "CatFull")
PRIMARY = {"Gate", "CatFull"}
PANEL_SIZE = {"dev": 42, "new": 12, "external": 13}
METRICS = ["loss", "brier", "auc"]
TICK = 15_625_000
SECOND = 64 * TICK
LIMITS = {
    "cpu500": 32 * TICK,
    "cpu750": 48 * TICK,
    "cpu1000": SECOND,
    "query1000": SECOND,
    "first": 0,
}
READING = {**LIMITS, "cpu984": 63 * TICK}


def read(name):
    return pd.concat(
        [pd.read_csv(ROOT / f"{tag}_{name}") for tag in ("cpu", "external")],
        ignore_index=True,
    )


def trace():
    d = read("curve.csv.gz")
    assert set(d.panel) == set(PANEL_SIZE)
    assert np.isfinite(d[METRICS]).all().all()
    assert (
        d.brier.between(0, 1).all()
        and d.auc.between(0, 1).all()
        and (d.loss >= 0).all()
    )
    assert (d[["fit_ns", "pred_ns"]] % TICK == 0).all().all()
    assert d.digest.str.fullmatch(r"[a-f0-9]{64}").all()
    history = defaultdict(lambda: defaultdict(list))
    for row in d.itertuples(index=False):
        history[row.panel, row.task, row.repeat, row.B][row.model].append(row)
    for panel, n in PANEL_SIZE.items():
        names = {task for p, task, _, _ in history if p == panel}
        assert len(names) == n
        for task in names:
            for rep in range(6):
                a = history[panel, task, rep, 64]["AutoPair"][0]
                b = history[panel, task, rep, 128]["AutoPair"][0]
                assert (a.test_hash, a.test_count, a.seed, a.p) == (
                    b.test_hash,
                    b.test_count,
                    b.seed,
                    b.p,
                )
                assert a.positives <= b.positives <= a.positives + 64
    assert len(history) == 12 * sum(PANEL_SIZE.values())

    for (panel, name, rep, n), paths in history.items():
        assert set(paths) == set(MODELS)
        a = paths["AutoPair"][0]
        stream = 640902 if panel == "external" else 640901
        rng = np.random.default_rng(
            [stream, int.from_bytes(name.encode(), "little"), rep]
        )
        order = rng.permutation(a.test_count + 128)
        assert a.seed == rng.integers(1 << 30)
        for k, indices in [(a.train_hash, order[:n]), (a.test_hash, order[128:])]:
            assert k == sha256(indices.astype("<i8").tobytes()).hexdigest()
        assert a.fallback == int(min(a.positives, n - a.positives) < 3)
        prior = np.log((a.positives + 0.5) / (n - a.positives + 0.5))
        assert (
            a.digest
            == sha256(np.full(a.test_count, prior, dtype="<f8").tobytes()).hexdigest()
        )
        seeds = [a.seed, a.seed] + [
            int(np.random.default_rng([a.seed, 641901, k]).integers(1 << 30))
            for k in range(1, max(map(len, paths.values())) - 1)
        ]
        for model, rows in paths.items():
            first = rows[0]
            assert (first.digest, first.loss, first.brier, first.auc) == (
                a.digest,
                a.loss,
                a.brier,
                0.5,
            )
            assert first.fit_ns == first.wall_ns == first.pred_ns == first.query_ns == 0
            assert len(rows) == 1 if a.fallback else rows[-1].fit_ns >= SECOND
            count = 0
            for i, r in enumerate(rows):
                assert r.step == i and r.member_seed == seeds[i]
                assert r[4:12] == a[4:12]
                if i:
                    prev = rows[i - 1]
                    assert prev.fit_ns < SECOND and r.fit_ns >= prev.fit_ns
                    assert (
                        r.wall_ns > prev.wall_ns
                        and r.pred_ns >= prev.pred_ns
                        and r.query_ns > prev.query_ns
                    )
                if i and model == "AutoPair":
                    use = r.gain > 0.5 * r.spread + 1e-10 / n
                    assert r.policy == ("coverage" if use else "fresh")
                    count += int(use)
                else:
                    assert r.policy == "-"
                assert r.replays == count
    print(len(d), "checkpoints", len(history), "splits")
    return history


def pick(rows, rule, cap=None):
    if rule == "first":
        return rows[0] if rows[0].fallback else rows[1]
    limit = READING[rule] if cap is None else cap
    return next(
        r
        for r in reversed(rows)
        if r.fit_ns + (r.pred_ns if rule == "query1000" else 0) <= limit
    )


def missed(row):
    return row.step == 0 and not row.fallback


def costs(history):
    measured = []
    diagnostic = []
    for panel in PANEL_SIZE:
        for n in (64, 128):
            for name in MODELS:
                sets = [
                    p[name]
                    for (s, _, _, b), p in history.items()
                    if s == panel and b == n
                ]
                for rule in LIMITS:
                    chosen = [pick(rows, rule) for rows in sets]
                    ok = [r for r in chosen if r.step]
                    info = {
                        "panel": panel,
                        "B": n,
                        "model": name,
                        "rule": rule,
                        "splits": len(sets),
                        "fallbacks": sum(r.fallback for r in chosen),
                        "missed": sum(map(missed, chosen)),
                        "mean_steps": np.mean([r.step for r in ok]),
                        "median_steps": median([r.step for r in ok]),
                        "median_cpu_ms": median([r.fit_ns for r in ok]) / 1e6,
                        "mean_cpu_ms": np.mean([r.fit_ns for r in ok]) / 1e6,
                        "median_wall_ms": median([r.wall_ns for r in ok]) / 1e6,
                        "median_query_ms": median([r.query_ns for r in ok]) / 1e6,
                        "rate": sum(r.replays for r in ok) / sum(r.step for r in ok)
                        if name == "AutoPair"
                        else np.nan,
                    }
                    for m in METRICS:
                        info[m] = np.mean([getattr(r, m) for r in chosen])
                    measured.append(info)
                    if rule != "cpu1000":
                        continue
                    active = [rows for rows in sets if not rows[0].fallback]
                    diagnostic.append(
                        {
                            **info,
                            "fit_s_used": sum(r.fit_ns for r in ok) / SECOND,
                            "fit_s_recorded": sum(rows[-1].fit_ns for rows in active)
                            / SECOND,
                            "pred_s_used": sum(r.pred_ns for r in ok) / SECOND,
                            "pred_s_recorded": sum(rows[-1].pred_ns for rows in active)
                            / SECOND,
                            "zero_prediction_cpu": sum(r.pred_ns == 0 for r in ok),
                            "exact_cap": sum(r.fit_ns == SECOND for r in ok),
                            "fit_wall_over_1s": sum(r.wall_ns > SECOND for r in ok),
                            "changed_when_including_prediction": sum(
                                pick(path, "query1000").step
                                != pick(path, "cpu1000").step
                                for path in active
                            ),
                            "prediction_zero_increments": sum(
                                x.pred_ns == y.pred_ns
                                for path in active
                                for x, y in itertools.pairwise(path)
                            ),
                            "recorded_fits": sum(len(path) - 1 for path in active),
                        }
                    )
    return pd.DataFrame(measured), pd.DataFrame(diagnostic)


@lru_cache(maxsize=256)
def critical(n, level):
    return t.isf((1 - level) / 2, n - 1)


def interval(d, level):
    half = critical(len(d), level) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - half, d.mean() + half


def compare(task_names, x, y, level):
    d = x - y
    lo, hi = interval(d, level)
    loo = (d.sum() - d) / (len(d) - 1)
    margin = x - 0.98 * y
    return {
        "n": len(d),
        "level": level,
        "target_mean": x.mean(),
        "other_mean": y.mean(),
        "estimate": d.mean(),
        "lo": lo,
        "hi": hi,
        "median": np.median(d),
        "wins": int(sum(d < -1e-12)),
        "ties": int(sum(abs(d) <= 1e-12)),
        "bad": int(sum(d > 0.01)),
        "best": task_names[d.argmin()],
        "min_delta": d.min(),
        "worst": task_names[d.argmax()],
        "max_delta": d.max(),
        "loo_low": loo.min(),
        "loo_high": loo.max(),
        "reduction_pct": 100 * (1 - x.mean() / y.mean()),
        "gap02": margin.mean(),
        "gap02_hi": interval(margin, level)[1],
    }


def pairs(history, panel, rival, rule, scope):
    out = defaultdict(list)
    for (s, task, _, b), entries in history.items():
        if s != panel:
            continue
        ref = pick(entries[rival], rule)
        left = pick(
            entries["AutoPair"], rule, ref.fit_ns if scope == "strict" else None
        )
        if scope != "normal" and (missed(ref) or missed(left)):
            continue
        if scope == "strict":
            assert left.fit_ns <= ref.fit_ns
        out[task, b].append((left, ref))
    return out


def units(p, n, metric):
    sizes = [n] if n else [64, 128]
    names = sorted({task for task, _ in p if all((task, b) in p for b in sizes)})
    groups = [[p[task, b] for b in sizes] for task in names]
    averages = np.array(
        [
            np.mean(
                [
                    np.mean(
                        [[getattr(a, metric), getattr(b, metric)] for a, b in cell],
                        axis=0,
                    )
                    for cell in task
                ],
                axis=0,
            )
            for task in groups
        ]
    )
    split = [pair for group in groups for cell in group for pair in cell]
    return np.array(names), averages[:, 0], averages[:, 1], split


def estimates(history):
    effects = []
    by_task = []
    for panel in PANEL_SIZE:
        for other in MODELS[1:]:
            for rule in READING:
                scopes = ["normal"]
                if rule != "first":
                    scopes.append("complete")
                if rule == "cpu1000":
                    scopes.append("strict")
                for scope in scopes:
                    paired = pairs(history, panel, other, rule, scope)
                    metrics = (
                        METRICS if rule == "cpu1000" and scope == "normal" else ["loss"]
                    )
                    for n in (0, 64, 128):
                        for metric in metrics:
                            tasks, x, y, split = units(paired, n, metric)
                            primary = (
                                panel != "new"
                                and not n
                                and rule == "cpu1000"
                                and other in PRIMARY
                                and metric == "loss"
                                and scope == "normal"
                            )
                            keys = {
                                "panel": panel,
                                "rule": rule,
                                "scope": scope,
                                "other": other,
                                "B": n,
                            }
                            s = compare(tasks, x, y, 0.975 if primary else 0.95)
                            if metric == "auc":
                                s = {
                                    **compare(tasks, y, x, 0.95),
                                    "target_mean": x.mean(),
                                    "other_mean": y.mean(),
                                }
                            if metric != "loss":
                                s.update(
                                    reduction_pct=np.nan, gap02=np.nan, gap02_hi=np.nan
                                )
                            effects.append(
                                {
                                    **keys,
                                    "metric": metric,
                                    "primary": primary,
                                    "splits": len(split),
                                    **s,
                                    "cpu_x_ms": np.mean([a.fit_ns for a, _ in split])
                                    / 1e6,
                                    "cpu_y_ms": np.mean([b.fit_ns for _, b in split])
                                    / 1e6,
                                }
                            )
                            if metric == "loss" and rule in LIMITS:
                                by_task.extend(
                                    [
                                        {
                                            **keys,
                                            "task": t,
                                            "auto": a,
                                            "rival": b,
                                            "delta": a - b,
                                        }
                                        for t, a, b in zip(tasks, x, y, strict=True)
                                    ]
                                )
    return pd.DataFrame(effects), pd.DataFrame(by_task)


def crosscheck(name, actual, keys):
    old = read(name + ".csv").set_index(keys).sort_index()
    got = actual.set_index(keys).sort_index()
    assert old.index.is_unique and got.index.is_unique
    assert got.index.equals(old.index) and set(got.columns) == set(old.columns), name
    # Compare values before interpreting directions. AUC is beneficial when positive.
    largest = 0.0
    for field in old.columns:
        if pd.api.types.is_numeric_dtype(old[field]) and not pd.api.types.is_bool_dtype(
            old[field]
        ):
            np.testing.assert_allclose(
                old[field], got[field], rtol=0, atol=2.0e-10, err_msg=field
            )
            largest = max(largest, (old[field] - got[field]).abs().max())
        else:
            assert old[field].eq(got[field]).all(), (
                field,
                old[old[field] != got[field]],
            )
    print(name, len(old), "rows checked, maximum error", largest)


def strict_all(history):
    # For each cohort retain whole tasks before looking at either size.
    # No averaging over a subset of a task's six repetitions.
    rows = []
    for panel in PANEL_SIZE:
        for ref in MODELS[1:]:
            for cap in ("same_limit", "no_more_cpu"):
                cohort = defaultdict(list)
                for (s, task, rep, b), paths in history.items():
                    if s != panel:
                        continue
                    points = {m: pick(path, "cpu1000") for m, path in paths.items()}
                    y = points[ref]
                    x = (
                        points["AutoPair"]
                        if cap == "same_limit"
                        else pick(paths["AutoPair"], "cpu1000", y.fit_ns)
                    )
                    if missed(x) or missed(y):
                        continue
                    if cap == "no_more_cpu":
                        assert x.fit_ns <= y.fit_ns
                    cohort[task].append(
                        (b, rep, x, y, any(map(missed, points.values())))
                    )
                for label in ("pair12", "all12", "all12_trained"):
                    clean = {}
                    for task, points in sorted(cohort.items()):
                        if len(points) != 12:
                            continue
                        assert {(b, r) for b, r, *_ in points} == {
                            (b, r) for b in (64, 128) for r in range(6)
                        }
                        if label != "pair12" and any(v[-1] for v in points):
                            continue
                        if label == "all12_trained" and any(
                            v[2].fallback for v in points
                        ):
                            continue
                        clean[task] = points
                    names = np.array(list(clean))
                    for budget in (0, 64, 128):
                        # Within each panel two pooled contrasts at 97.5% or
                        # two primary rivals x two sizes at 98.75% apiece.
                        level = 0.975 if budget == 0 else 0.9875
                        values = np.array(
                            [
                                [
                                    [
                                        x.loss,
                                        y.loss,
                                        x.fit_ns / 1.0e6,
                                        y.fit_ns / 1.0e6,
                                        x.fallback,
                                    ]
                                    for b, _, x, y, _ in obs
                                    if not budget or budget == b
                                ]
                                for obs in clean.values()
                            ]
                        )
                        x, y, cx, cy, _fb = values.mean(axis=1).T
                        d = x - y
                        drop = np.abs(d - d.mean()).argmax()
                        loo = [np.delete(d, i) for i in range(len(d))]
                        highs = np.array([interval(v, level)[1] for v in loo])
                        i = highs.argmax()
                        rows.append(
                            {
                                "panel": panel,
                                "other": ref,
                                "cap": cap,
                                "cohort": label,
                                "B": budget,
                                "splits": len(d) * values.shape[1],
                                "fallbacks": int(values[:, :, 4].sum()),
                                "cpu_x_ms": cx.mean(),
                                "cpu_y_ms": cy.mean(),
                                **compare(names, x, y, level),
                                "influential": names[drop],
                                "without_delta": loo[drop].mean(),
                                "without_lo": interval(loo[drop], level)[0],
                                "without_hi": highs[drop],
                                "weakest_loo": names[i],
                                "largest_loo_hi": highs[i],
                            }
                        )
    return pd.DataFrame(rows)


def main(check):
    history = trace()
    costs_s, durations = costs(history)
    effects, tasks = estimates(history)
    keys = ["panel", "other", "scope", "rule", "B"]
    crosscheck("costs", costs_s, ["panel", "rule", "B", "model"])
    crosscheck("tasks", tasks, [*keys, "task"])
    crosscheck("effects", effects[effects.rule.isin(LIMITS)], [*keys, "metric"])
    tables = {
        "times": durations,
        "complete": strict_all(history),
        "tick": effects[effects.rule == "cpu984"].reset_index(drop=True),
    }
    for name, obj in tables.items():
        dest = ROOT / ("audit_" + name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(dest),
                obj,
                check_dtype=False,
                check_exact=False,
                atol=2.0e-10,
                rtol=0,
            )
        else:
            obj.to_csv(dest, index=False, float_format="%.15g", lineterminator="\n")
        print(name, len(obj), "checked" if check else "written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
