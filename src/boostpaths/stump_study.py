"""055. Matched training-only controls and isolated interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from .mechanism_design import WORLDS, HISTORIES, POLICIES, STEPS, cuts, sample
from .stump_control import StumpControl


def csv_bytes(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def risk(z, prob):
    return float((np.logaddexp(0.0, z) - z * prob).mean())


def experiment(pair):
    world, repeat = pair
    X, y, Q, p = sample(world, repeat)
    sim = StumpControl(X, y, Q, cuts(X))
    reduced = StumpControl(X[:, :4], y, Q[:, :4], cuts(X)[:4]) if world == "duplicate" else None
    args = dict(rounds=40, seed=55000 + repeat)
    paths = []

    def store(method, r, ref=None):
        keys = sim.feature[r.choice[: r.n_trees]]
        times = np.flatnonzero(keys == 1) + 1
        rows = dict(
            world=world,
            repeat=repeat,
            events=int(y.sum()),
            method=method,
            length=r.n_trees,
            reason=r.reason,
            fallback=int(r.fallback.sum()),
            repeats=int(r.repeats.sum()),
            opportunities=max(0, r.n_trees - 1),
            first_second=int(times[0]) if times.size else 41,
            mismatch=None if ref is None else int((r.repeats != ref.repeats).sum()),
            length_gap=None if ref is None else r.n_trees - ref.n_trees,
            **{f"loss{t}": risk(r.test[:, t], p) for t in (0, 3, 12, 40)},
        )
        paths.append(dict(**rows, choices=r.choice.tolist()))

    baseline = sim.fit(**args)
    store("standard", baseline)
    for mode in POLICIES:
        arm = baseline if mode == "standard" else sim.fit(mode, **args)
        if reduced:
            compact = reduced.fit(mode, **args)
            for k in ("train", "test", "choice"):
                np.testing.assert_array_equal(getattr(compact, k), getattr(arm, k))
        if mode == "standard":
            continue
        store(mode, arm)
        matched = sim.fit(**args, stop_after=arm.n_trees)
        store(mode + "_length", matched, arm)
        repeated = sim.fit(**args, stop_after=arm.n_trees, repeat_mask=arm.repeats)
        store(mode + "_mask", repeated, arm)
        for t in STEPS[:-1]:
            run = sim.fit(**args, overrides={t: mode})
            np.testing.assert_array_equal(run.choice[: t - 1], baseline.choice[: t - 1])
            if run.choice[t - 1] == baseline.choice[t - 1]:
                np.testing.assert_array_equal(run.test, baseline.test)
            store(mode + f"_at{t}", run)
    return paths


def vector(records, key):
    return np.array([r[key] for r in records], dtype=float)


def describe(diff):
    return (float(np.mean(diff)), float(np.std(diff, ddof=1) / np.sqrt(len(diff))))


def summarize(rows):
    summaries, contrasts, impulses, paired = [], [], [], []
    gaps = {}
    if len(rows) != len(WORLDS) * HISTORIES * 16:
        raise ValueError("Unexpected path count")
    for world in WORLDS:

        def records(m):
            group = [r for r in rows if r["world"] == world and r["method"] == m]
            if [r["repeat"] for r in group] != list(range(HISTORIES)):
                raise ValueError("Incomplete paired scenario")
            return group

        base = records("standard")
        for m in POLICIES:
            group = records(m)
            turn = vector(group, "first_second") - vector(base, "first_second")
            gaps[world, m] = turn
            diff = vector(group, "loss40") - vector(base, "loss40")
            delta, se = describe(diff)
            delay, delay_se = describe(turn)
            summaries.append(
                dict(
                    world=world,
                    method=m,
                    mean_length=vector(group, "length").mean(),
                    early=int((vector(group, "length") < 40).sum()),
                    repeats=int(vector(group, "repeats").sum()),
                    opportunities=int(vector(group, "opportunities").sum()),
                    repeat_rate=vector(group, "repeats").sum()
                    / max(1.0, vector(group, "opportunities").sum()),
                    first_second=vector(group, "first_second").mean(),
                    never_second=int((vector(group, "first_second") == 41).sum()),
                    **{f"loss{t}": vector(group, f"loss{t}").mean() for t in (0, 3, 12, 40)},
                    vs_plain=delta,
                    se=se,
                    delay=delay,
                    delay_se=delay_se,
                    wins=int((diff < 0).sum()),
                )
            )
            if m == "standard":
                continue
            denom = np.abs(diff).mean()
            last = denom
            for suffix in ("length", "mask"):
                other = records(m + "_" + suffix)
                d = vector(group, "loss40") - vector(other, "loss40")
                avg, err = describe(d)
                absolute = np.abs(d).mean()
                contrasts.append(
                    dict(
                        world=world,
                        method=m,
                        control=suffix,
                        mean=avg,
                        se=err,
                        mae=absolute,
                        baseline_mae=denom,
                        ratio_to_plain=absolute / denom if denom else None,
                        ratio_to_previous=absolute / last if last else None,
                        length_mismatches=int((vector(other, "length_gap") != 0).sum()),
                        repeat_mismatches=int(vector(other, "mismatch").sum()),
                        fallbacks=int(vector(other, "fallback").sum()),
                        identical_paths=sum(
                            r["choices"] == c["choices"] for r, c in zip(group, other)
                        ),
                    )
                )
                last = absolute
            for t in STEPS[:-1]:
                other = records(m + f"_at{t}")
                changed = np.array(
                    [r["choices"][t - 1] != s["choices"][t - 1] for r, s in zip(other, base)]
                )
                stats = {}
                # Exploratory check of how later decisions compensate an intervention.
                revisions = [
                    (r["choices"], s["choices"]) for r, s, flag in zip(other, base, changed) if flag
                ]
                for j, prefix in [(t, "now"), (40, "final")]:
                    d = vector(other, f"loss{j}") - vector(base, f"loss{j}")
                    avg, err = describe(d)
                    stats.update(
                        {
                            prefix + "_mean": avg,
                            prefix + "_se": err,
                            prefix + "_mae": np.abs(d).mean(),
                            prefix + "_conditional": d[changed].mean() if changed.any() else None,
                        }
                    )
                impulses.append(
                    dict(
                        world=world,
                        method=m,
                        t=t,
                        changed=int(changed.sum()),
                        swapped_next=sum(
                            a[t - 1 : t + 1] == b[t - 1 : t + 1][::-1] for a, b in revisions
                        ),
                        same_multiset=sum(sorted(a) == sorted(b) for a, b in revisions),
                        eligible=int((vector(base, "length") >= t).sum()),
                        **stats,
                    )
                )
    for world in ("proxy", "duplicate"):
        for m in POLICIES[1:]:
            delta, se = describe(gaps[world, m] - gaps["regular", m])
            paired.append(dict(world=world, method=m, delay_interaction=delta, se=se))
    return {
        "stumps.csv": csv_bytes(summaries),
        "matched.csv": csv_bytes(contrasts),
        "interventions.csv": csv_bytes(impulses),
        "delays.csv": csv_bytes(paired),
    }


def run(folder, jobs, refit=False):
    work = [(w, r) for w in WORLDS for r in range(HISTORIES)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [row for block in pool.map(experiment, work) for row in block]
    data = b"".join(
        (json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n").encode() for r in rows
    )
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "paths.jsonl.gz"
    if refit:
        if gzip.decompress(file.read_bytes()) != data:
            raise ValueError("Refitted paths differ")
    else:
        file.write_bytes(gzip.compress(data, mtime=0))
        for name, value in summarize(rows).items():
            (folder / name).write_bytes(value)
    verify(folder)


def verify(folder):
    with gzip.open(folder / "paths.jsonl.gz", "rb") as stream:
        rows = [json.loads(line) for line in stream]
    for r in rows:
        seq = np.array(r["choices"])
        n = r["length"]
        if (
            len(seq) != 40
            or np.any(seq[:n] < 0)
            or np.any(seq[n:] != -1)
            or np.sum(np.diff(seq[:n]) == 0) != r["repeats"]
            or not all(np.isfinite(r[f"loss{t}"]) for t in (0, 3, 12, 40))
        ):
            raise ValueError("Invalid training path")
    for name, value in summarize(rows).items():
        if (folder / name).read_bytes() != value:
            raise ValueError(name)
    print("055 matched controls verified", len(rows), "paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "refit", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/055"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.out)
    else:
        run(args.out, args.jobs, args.mode == "refit")
