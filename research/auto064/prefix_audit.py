"""Independent replay of 064b timing decisions and task contrasts from saved traces."""

import argparse
import itertools
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from audit64 import (
    LIMITS,
    METRICS,
    SECOND,
    TICK,
    compare,
    interval,
    missed,
    pick,
    units,
)

ROOT = Path(__file__).resolve().parent
MODELS = ("PrefixPair", "Gate", "GateFull", "CatPath", "CatFull")
PRIMARY = {"Gate", "CatPath"}
SIZES = {"prefix": {"dev": 42, "new": 12, "external": 13}, "further": {"further": 12}}
STREAM = {"dev": 641101, "new": 641101, "external": 641102, "further": 641103}
SKIP = {
    "dev": {"mushroom", "tictactoe", "votes", "chess"},
    "new": {"optdigits", "student", "balance", "concrete"},
    "external": {"smokeban", "caravan", "datacar"},
    "further": {"autobi", "charity"},
}
FAMILY = {
    "ames": "real_estate",
    "windsor": "real_estate",
    "jtrain2": "employment",
    "jobs": "employment",
}


def trace(tag, sizes):
    d = pd.read_csv(ROOT / f"{tag}_curve.csv.gz")
    assert d.rho.between(0, 1).all()
    assert d.loc[(d.model != "PrefixPair") | (d.step == 0), "rho"].eq(0).all()
    assert set(d.panel) == set(sizes)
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
    for panel, n in sizes.items():
        names = {task for p, task, _, _ in history if p == panel}
        assert len(names) == n
        for task in names:
            for rep in range(6):
                a = history[panel, task, rep, 64]["PrefixPair"][0]
                b = history[panel, task, rep, 128]["PrefixPair"][0]
                assert (a.test_hash, a.test_count, a.seed, a.p) == (
                    b.test_hash,
                    b.test_count,
                    b.seed,
                    b.p,
                )
                assert a.positives <= b.positives <= a.positives + 64
    assert len(history) == 12 * sum(sizes.values())

    for (panel, name, rep, n), paths in history.items():
        assert set(paths) == set(MODELS)
        a = paths["PrefixPair"][0]
        stream = STREAM[panel]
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
                assert (
                    r.p,
                    r.seed,
                    r.train_hash,
                    r.test_hash,
                    r.fold_hash,
                    r.positives,
                    r.test_count,
                    r.fallback,
                ) == (
                    a.p,
                    a.seed,
                    a.train_hash,
                    a.test_hash,
                    a.fold_hash,
                    a.positives,
                    a.test_count,
                    a.fallback,
                )
                if i:
                    prev = rows[i - 1]
                    assert prev.fit_ns < SECOND and r.fit_ns >= prev.fit_ns
                    assert (
                        r.wall_ns > prev.wall_ns
                        and r.pred_ns >= prev.pred_ns
                        and r.query_ns > prev.query_ns
                    )
                if i and model == "PrefixPair":
                    use = r.gain > 0.5 * r.spread + 1e-10 / n
                    assert r.policy == ("coverage" if use else "fresh")
                    count += int(use)
                else:
                    assert r.policy == "-"
                assert r.replays == count
    print(len(d), "checkpoints", len(history), "splits")
    return history


def costs(history, sizes):
    measured = []
    diagnostic = []
    for panel in sizes:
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
                        if name == "PrefixPair"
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


def crosscheck(tag, name, actual, keys):
    old = pd.read_csv(ROOT / f"{tag}_{name}.csv").set_index(keys).sort_index()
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


def pair_points(history, panel, ref, rule, scope):
    data = defaultdict(list)
    for (p, task, _, b), group in history.items():
        if p != panel:
            continue
        right = pick(group[ref], rule)
        left = pick(
            group["PrefixPair"], rule, right.fit_ns if scope == "strict" else None
        )
        if scope != "normal" and (missed(left) or missed(right)):
            continue
        assert scope != "strict" or left.fit_ns <= right.fit_ns
        data[task, b].append((left, right))
    return data


def loo_stats(names, x, y, level):
    d = x - y
    intervals = [interval(np.delete(d, j), level)[1] for j in range(len(d))]
    i = np.abs(d - d.mean()).argmax()
    return {
        "max_loo_hi": max(intervals),
        "influential": names[i],
        "without_delta": np.delete(d, i).mean(),
        "without_hi": intervals[i],
    }


def secondary(panel, ref, scope, raw, ready):
    cuts = ["all", "complete12", "filtered", "first3", "last3"]
    if panel == "further":
        cuts += ["family", "family_filtered"]
    for cut in cuts:
        groups = {}
        for (task, b), data in raw.items():
            if cut == "complete12" and task not in ready:
                continue
            if cut.endswith("filtered") and task in SKIP[panel]:
                continue
            values = [
                (x, y)
                for x, y in data
                if (
                    x.repeat < 3
                    if cut == "first3"
                    else x.repeat >= 3
                    if cut == "last3"
                    else True
                )
            ]
            if values:
                groups[task, b] = values
        for n in (0, 64, 128):
            names, x, y, split = units(groups, n, "loss")
            if cut.startswith("family"):
                keys = np.array([FAMILY.get(q, q) for q in names])
                names = np.unique(keys)
                x, y = np.array(
                    [(np.mean(x[keys == k]), np.mean(y[keys == k])) for k in names]
                ).T
            level = 0.975 if panel == "dev" and not n and ref in PRIMARY else 0.95
            item = compare(names, x, y, level)
            item.pop("gap02")
            item.pop("gap02_hi")
            item["relative_win_pct"] = item.pop("reduction_pct")
            yield {
                "panel": panel,
                "scope": scope,
                "slice": cut,
                "other": ref,
                "B": n,
                "splits": len(split),
                **item,
                "max_loo_hi": loo_stats(names, x, y, level)["max_loo_hi"],
            }


def reconstruct(history, sizes):
    effects, tasks, sensitivity = [], [], []
    for panel in sizes:
        incomplete = {
            task
            for (p, task, _, _), group in history.items()
            if p == panel
            and any(missed(pick(points, "cpu1000")) for points in group.values())
        }
        ready = {task for p, task, _, _ in history if p == panel} - incomplete
        for ref in MODELS[1:]:
            for rule in LIMITS:
                scopes = ["normal"]
                if rule != "first":
                    scopes.append("complete")
                if rule == "cpu1000":
                    scopes.append("strict")
                for scope in scopes:
                    data = pair_points(history, panel, ref, rule, scope)
                    if rule == "cpu1000" and scope != "complete":
                        sensitivity.extend(secondary(panel, ref, scope, data, ready))
                    full = rule == "cpu1000" and scope == "normal"
                    for metric in METRICS if full else ["loss"]:
                        for b in (0, 64, 128):
                            names, x, y, split = units(data, b, metric)
                            keys = {
                                "panel": panel,
                                "rule": rule,
                                "scope": scope,
                                "other": ref,
                                "B": b,
                            }
                            primary = bool(
                                full
                                and panel == "dev"
                                and not b
                                and ref in PRIMARY
                                and metric == "loss"
                            )
                            s = compare(names, x, y, 0.975 if primary else 0.95)
                            if metric == "auc":
                                s = {
                                    **compare(names, y, x, 0.95),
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
                                    "cpu_y_ms": np.mean([v.fit_ns for _, v in split])
                                    / 1e6,
                                }
                            )
                            if metric == "loss":
                                tasks.extend(
                                    {
                                        **keys,
                                        "task": t,
                                        "auto": a,
                                        "rival": v,
                                        "delta": a - v,
                                    }
                                    for t, a, v in zip(names, x, y, strict=True)
                                )
    return pd.DataFrame(effects), pd.DataFrame(tasks), pd.DataFrame(sensitivity)


def verify(tag):
    sizes = SIZES[tag]
    history = trace(tag, sizes)
    costs_s, durations = costs(history, sizes)
    effects, tasks, sensitivity = reconstruct(history, sizes)
    keys = ["panel", "other", "scope", "rule", "B"]
    crosscheck(tag, "costs", costs_s, ["panel", "rule", "B", "model"])
    crosscheck(tag, "tasks", tasks, [*keys, "task"])
    crosscheck(tag, "effects", effects, [*keys, "metric"])
    crosscheck(
        tag, "sensitivity", sensitivity, ["panel", "scope", "slice", "other", "B"]
    )
    return history, durations


def selected(seq, cap, rule):
    # All counterfactuals shorten a recorded trajectory. No extrapolation.
    if rule == "tick_per_fit":
        return next(r for r in reversed(seq) if r.fit_ns + TICK * r.step <= cap)
    return pick(seq, "cpu1000", cap - TICK if rule == "one_tick_less" else cap)


def perturbation(history, panel, rival, cap, rule):
    events = []
    for (p, name, r, b), group in history.items():
        if p != panel:
            continue
        anchor = selected(group["PrefixPair"], cap, "normal")
        ref = selected(group[rival], cap, "normal")
        choices = {model: selected(seq, cap, rule) for model, seq in group.items()}
        x, y = choices["PrefixPair"], choices[rival]
        if rule == "strict_tick":
            x = pick(group["PrefixPair"], "cpu1000", max(0, ref.fit_ns - TICK))
        elif rule == "strict":
            x = pick(group["PrefixPair"], "cpu1000", ref.fit_ns)
        if rule in ("strict", "strict_tick") and x.step:
            assert x.fit_ns <= ref.fit_ns - (TICK if rule == "strict_tick" else 0)
        events.append(
            (
                name,
                r,
                b,
                x,
                y,
                x.step != anchor.step,
                y.step != ref.step,
                any(missed(v) for v in choices.values()),
            )
        )
    return events


def stress(history, panel):
    for rival in MODELS[1:]:
        for cap in (SECOND, SECOND // 2):
            for rule in (
                "normal",
                "one_tick_less",
                "tick_per_fit",
                "strict",
                "strict_tick",
            ):
                points = perturbation(history, panel, rival, cap, rule)
                incomplete = {
                    t
                    for t, _, _, x, y, _, _, miss in points
                    if missed(x) or missed(y) or miss
                }
                rare = {t for t, _, _, x, *_ in points if x.fallback}
                scopes = (
                    ["complete"]
                    if rule.startswith("strict")
                    else ["normal", "complete"]
                )
                if cap == SECOND:
                    scopes += ["all12", "all12_trained"]
                for scope in scopes:
                    cells = defaultdict(list)
                    events = []
                    for t, r, b, x, y, xx, yy, _ in points:
                        if scope != "normal" and (missed(x) or missed(y)):
                            continue
                        if scope.startswith("all12") and t in incomplete:
                            continue
                        if scope == "all12_trained" and t in rare:
                            continue
                        cells[t, b].append((x, y))
                        events.append((t, b, xx, yy))
                    for budget in (0, 64, 128):
                        names, a, c, split = units(cells, budget, "loss")
                        if scope.startswith("all12"):
                            assert len(split) == len(names) * (6 if budget else 12)
                        selected_events = [
                            (xx, yy)
                            for t, b, xx, yy in events
                            if (not budget or b == budget) and t in names
                        ]
                        assert len(split) == len(selected_events)
                        level = (
                            0.975
                            if panel == "dev" and budget == 0 and rival in PRIMARY
                            else 0.95
                        )
                        yield {
                            "panel": panel,
                            "other": rival,
                            "B": budget,
                            "cap_ms": cap // 1000000,
                            "rule": rule,
                            "scope": scope,
                            "splits": len(split),
                            "x_changed": sum(xx for xx, _ in selected_events),
                            "y_changed": sum(yy for _, yy in selected_events),
                            "miss_x": sum(missed(x) for x, _ in split),
                            "miss_y": sum(missed(y) for _, y in split),
                            "fallback": sum(x.fallback for x, _ in split),
                            "x_cpu_ms": np.mean([x.fit_ns for x, _ in split]) / 1.0e6,
                            "y_cpu_ms": np.mean([y.fit_ns for _, y in split]) / 1.0e6,
                            **compare(names, a, c, level),
                            **loo_stats(names, a, c, level),
                        }


def bands(history, panel):
    # Extremal scores, never a deployment rule. Keep all tasks equally weighted.
    for cap in (SECOND, SECOND // 2):
        for rival in MODELS[1:]:
            points = []
            for (p, _, _, b), group in history.items():
                if p != panel:
                    continue
                x, y = [group[m] for m in ("PrefixPair", rival)]
                a, c = selected(x, cap, "normal"), selected(y, cap, "normal")
                l, r = (
                    selected(x, cap, "one_tick_less"),
                    selected(y, cap, "one_tick_less"),
                )
                low = min(l.loss, a.loss) - max(r.loss, c.loss)
                high = max(l.loss, a.loss) - min(r.loss, c.loss)
                points.append(
                    (
                        b,
                        low,
                        a.loss - c.loss,
                        high,
                        l.step != a.step,
                        r.step != c.step,
                        missed(l) or missed(r) or missed(a) or missed(c),
                    )
                )
            for budget in (0, 64, 128):
                z = np.array([v[1:] for v in points if not budget or v[0] == budget])
                assert (z[:, 0] <= z[:, 1]).all() and (z[:, 1] <= z[:, 2]).all()
                yield {
                    "panel": panel,
                    "other": rival,
                    "B": budget,
                    "cap_ms": cap // 1000000,
                    "splits": len(z),
                    "x_on_cap": int(z[:, 3].sum()),
                    "y_on_cap": int(z[:, 4].sum()),
                    "miss_either": int(z[:, 5].sum()),
                    "lowest_delta": z[:, 0].mean(),
                    "delta": z[:, 1].mean(),
                    "highest_delta": z[:, 2].mean(),
                }


def main(check):
    times, rows, bounds = [], [], []
    for tag, sizes in SIZES.items():
        history, durations = verify(tag)
        times.append(durations)
        for panel in sizes:
            rows.extend(stress(history, panel))
            bounds.extend(bands(history, panel))
    tables = {
        "times": pd.concat(times, ignore_index=True),
        "tick": pd.DataFrame(rows),
        "bounds": pd.DataFrame(bounds),
    }
    for name, obj in tables.items():
        dest = ROOT / ("prefix_audit_" + name + ".csv")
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
