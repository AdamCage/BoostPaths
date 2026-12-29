"""Resume the same 062 CatBoost engine on 7 processes, without touching saved fits."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dev_controls as controls
from dev_controls import CAT, HERE, cat_job, pd, save, study, warm_cat


def main():
    path = HERE / "dev_cat.csv"
    spec = study.inputs("development")
    for source in (HERE / "dev_plan.md", Path(controls.__file__)):
        spec["sha256_lf"][source.relative_to(study.ROOT).as_posix()] = study.digest(
            source
        )
    signature = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    initial = pd.read_csv(path, float_precision="round_trip")
    assert set(initial.signature) == {signature}
    jobs = {j[1:3]: j for j in study.jobs("development")}
    assert len(jobs) == 168
    blocks = {}
    for key, block in initial.groupby(["task", "repeat"]):
        assert len(block) == 4 and set(block.model) == set(CAT)
        assert all(block[k].eq(v).all() for k, v in study.metadata(jobs[key]).items())
        blocks[key] = block.to_dict("records")
    # Pre-existing runtimes only influence scheduling. Preserve all original seeds.
    times = study.read(HERE.parent / "budget" / "cat.csv")
    duration = times.set_index(["task", "repeat"]).seconds_cal
    pending = sorted(set(jobs) - set(blocks), key=lambda k: (-duration.loc[k], k))
    print("Validated", len(blocks), "saved splits, pending", len(pending), flush=True)
    start = perf_counter()
    with ProcessPoolExecutor(7, initializer=warm_cat) as pool:
        futures = {pool.submit(cat_job, jobs[k]): k for k in pending}
        for future in as_completed(futures):
            key = futures[future]
            rows = future.result()
            assert len(rows) == 4 and {r["model"] for r in rows} == set(CAT)
            blocks[key] = [dict(**row, signature=signature) for row in rows]
            if len(blocks) % 6 == 0:
                data = pd.DataFrame(
                    [row for k in jobs if k in blocks for row in blocks[k]]
                )
                save(data, path)
                print(
                    "CatBoost",
                    len(blocks),
                    "/168",
                    round(perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    assert len(blocks) == 168
    complete = pd.read_csv(path, float_precision="round_trip").set_index(controls.KEY)
    first = initial.set_index(controls.KEY)
    pd.testing.assert_frame_equal(
        complete.loc[first.index, first.columns],
        first,
        check_dtype=False,
        check_exact=True,
    )


if __name__ == "__main__":
    main()
