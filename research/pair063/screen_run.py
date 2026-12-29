"""063: paired CPU timings and equality audit of all temporal screens."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import pandas as pd
from scipy.special import expit
from screen_kernel import MODES, encode, fit, path
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
TASKS = (
    "haberman",
    "rice",
    "magic",
    "grid",
    "diabetes",
    "tictactoe",
    "wdbc",
    "adult",
    "spam",
    "votes",
    "mushroom",
    "sonar",
)
ROUNDS = 128
REPEATS = 4


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(np.asarray(a).tobytes())
    return checksum.hexdigest()


def synthetic():
    for n, p in ((128, 12), (128, 48), (512, 48), (2048, 24)):
        for rep in range(4):
            seed = [630721, n, p, rep]
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(n + 2048, p))
            if n == 2048:
                x = np.sign(x)
            labels = rng.random(n)
            for name, z in (
                ("noise", np.zeros(len(x))),
                ("xor", 1.5 * np.sign(x[:, 0] * x[:, 1])),
                ("sum", 1.5 * (x[:, 0] + x[:, 1]) / np.sqrt(2.0)),
            ):
                prob = expit(z)
                y = np.array(labels < prob[:n], dtype=float)
                yield (
                    {
                        "panel": "synthetic",
                        "task": f"{name}_{n}_{p}",
                        "rep": rep,
                        "seed": "-".join(map(str, seed)),
                    },
                    x[:n],
                    y,
                    x[n:],
                    prob[n:],
                )


def real():
    sys.path.insert(0, str(HERE.parent / "maxbias"))
    import study

    prior = study.read(HERE.parent / "gate062" / "dev_models.csv")
    prior = prior[prior.model == "Gate"].set_index(["task", "repeat"])
    for item in study.jobs("development"):
        _, task, rep, _, x, y, tr, te, _, seed = item
        if task not in TASKS:
            continue
        meta = study.metadata(item)
        assert all(
            meta[k] == prior.loc[(task, rep), k]
            for k in ("seed", "positives", "train_hash", "test_hash", "p", "B")
        )
        yield (
            {"panel": "development", "task": task, "rep": rep, "seed": str(seed)},
            x[tr],
            y[tr].astype(float),
            x[te],
            y[te].astype(float),
        )


def compare(actual, exact):
    for j in range(5):
        np.testing.assert_array_equal(actual[j], exact[j])


def experiment(inputs, repeats):
    meta, x, y, query, truth = inputs
    y = np.ascontiguousarray(y, dtype=np.float64)
    xt, test, counts, pairs = encode(x, query)
    params = (xt, y, counts, pairs)
    meta.update(
        n=len(x), p=x.shape[1], pairs=len(pairs), input_hash=digest(xt, y, test, truth)
    )
    prep_ns = []
    runs = []
    results = {}
    for trial in range(repeats):
        start = perf_counter_ns()
        fresh = encode(x, x[:0])
        prep_ns.append(perf_counter_ns() - start)
        assert np.array_equal(fresh[0], xt)
        for pos in range(4):
            mode = (pos + trial) % 4
            cpu0 = process_time_ns()
            t0 = perf_counter_ns()
            result = fit(*params, mode, ROUNDS, False)
            wall = perf_counter_ns() - t0
            cpu = process_time_ns() - cpu0
            if mode not in results:
                results[mode] = result
            else:
                compare(result, results[mode])
            runs.append(
                {
                    "panel": meta["panel"],
                    "task": meta["task"],
                    "rep": meta["rep"],
                    "model": MODES[mode],
                    "trial": trial,
                    "position": pos,
                    "prep_ns": prep_ns[-1],
                    "wall_ns": wall,
                    "cpu_ns": cpu,
                }
            )
    ref = results[0]
    train_ref = path(xt, *ref[:3])
    test_ref = path(test, *ref[:3])
    assert np.array_equal(train_ref[-1], ref[4])
    total = len(pairs) * ROUNDS
    assert ref[5][:, 0].sum() == total
    loss = np.mean(np.logaddexp(0.0, test_ref[-1]) - truth * test_ref[-1])
    rows = []
    for mode, name in enumerate(MODES):
        if mode not in results:
            result = fit(*params, mode, ROUNDS, False)
        else:
            result = results[mode]
        compare(result, ref)
        verify = fit(*params, mode, ROUNDS, True)
        compare(verify, ref)
        np.testing.assert_array_equal(verify[5][:, :3], result[5][:, :3])
        np.testing.assert_array_equal(path(xt, *result[:3]), train_ref)
        np.testing.assert_array_equal(path(test, *result[:3]), test_ref)
        assert verify[6] <= 1.0e-10 * (1.0 + np.sqrt(len(y)))
        assert verify[7] > 0.0
        work = verify[5]
        built, bounds, refresh, compared = work.sum(axis=0)
        rows.append(
            dict(
                **meta,
                model=name,
                rounds=ROUNDS,
                all_pairs=total,
                built=built,
                skipped=total - built,
                early_built=work[:32, 0].sum(),
                late_built=work[-32:, 0].sum(),
                bound_calls=bounds,
                forced=refresh,
                audited=compared,
                violation=verify[6],
                min_gap=verify[7] if np.isfinite(verify[7]) else 0.0,
                root=np.sum(verify[1][:, 0] < 0),
                two_level=np.sum(verify[1][:, 1] >= 0),
                output_hash=digest(*result[:4], train_ref, test_ref),
                loss=loss,
            )
        )
    return rows, runs


def tables(data, runs):
    key = ["panel", "task", "rep"]
    assert len(data) == 384 and len(runs) == 1536
    assert data.groupby(key).output_hash.nunique().eq(1).all()
    assert data.groupby(key).input_hash.nunique().eq(1).all()
    assert data.groupby(key).model.nunique().eq(4).all()
    assert data.groupby(["panel", "task"]).rep.nunique().eq(4).all()
    assert data.rounds.eq(128).all() and data.violation.max() <= 1.0e-8
    assert (data.skipped + data.built == data.all_pairs).all()
    assert data.loc[data.skipped > 0, "min_gap"].min() > 0.0
    assert runs.groupby(key + ["model"]).position.nunique().eq(4).all()
    assert runs.groupby(key + ["model"]).trial.nunique().eq(4).all()
    assert runs.wall_ns.min() > 0 and runs.prep_ns.min() > 0
    durations = runs.groupby(key + ["model"])[["wall_ns", "cpu_ns", "prep_ns"]].median()
    t = data.join(durations, on=key + ["model"], validate="one_to_one")
    costs = (
        t[t.model == "full"]
        .set_index(key)[["wall_ns", "cpu_ns"]]
        .rename(columns=lambda v: "full_" + v)
    )
    t = t.join(costs, on=key, validate="many_to_one")
    t["wall_ms"] = t.wall_ns / 1.0e6
    t["prep_ms"] = t.prep_ns / 1.0e6
    t["speed"] = t.full_wall_ns / t.wall_ns
    t["incl_prep"] = (t.full_wall_ns + t.prep_ns) / (t.wall_ns + t.prep_ns)
    t["saved"] = t.skipped / t.all_pairs
    t["early"] = 1 - 4 * t.early_built / t.all_pairs
    t["late"] = 1 - 4 * t.late_built / t.all_pairs
    cols = [
        "n",
        "p",
        "pairs",
        "wall_ms",
        "prep_ms",
        "speed",
        "incl_prep",
        "saved",
        "early",
        "late",
    ]
    tasks = t.groupby(["panel", "task", "model"])[cols].median().reset_index()
    return tasks


def save(name, frame):
    frame.to_csv(HERE / (name + ".csv"), index=False, float_format="%.17g")


def read(name):
    return pd.read_csv(HERE / (name + ".csv"))


def summaries(tasks):
    for panel, g in tasks.groupby("panel"):
        print(panel)
        print(
            g.groupby("model")
            .agg(
                median_speed=("speed", "median"),
                slowest=("speed", "min"),
                fastest=("speed", "max"),
                faster=("speed", lambda x: (x > 1).sum()),
                with_prep=("incl_prep", "median"),
                skip=("saved", "median"),
            )
            .round(4)
        )


def run(action):
    if action == "check":
        tasks = tables(read("screen_rows"), read("screen_time"))
        pd.testing.assert_frame_equal(
            tasks,
            read("screen_tasks"),
            check_dtype=False,
            check_exact=False,
            atol=1.0e-11,
            rtol=1.0e-11,
        )
        summaries(tasks)
        return
    clock = perf_counter_ns()
    rows, runs = [], []
    inputs = [*real(), *synthetic()]
    assert len(inputs) == 96
    experiment(inputs[-1], 1)
    for i, job in enumerate(inputs):
        r, u = experiment(job, REPEATS if action == "build" else 1)
        rows.extend(r)
        runs.extend(u)
        if i % 4 == 3:
            print(
                i + 1,
                job[0]["task"],
                round((perf_counter_ns() - clock) * 1.0e-9, 2),
                flush=True,
            )
    data = pd.DataFrame(rows)
    if action == "replay":
        saved = read("screen_rows")
        pd.testing.assert_frame_equal(
            data,
            saved,
            check_exact=False,
            atol=1.0e-12,
            rtol=1.0e-11,
            check_dtype=False,
        )
        return
    ticks = pd.DataFrame(runs)
    tasks = tables(data, ticks)
    save("screen_rows", data)
    save("screen_time", ticks)
    save("screen_tasks", tasks)
    summaries(tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "check", "replay"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.action)
