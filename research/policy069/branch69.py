"""Reproduce the 069 single-slot study. Calculations are deterministic."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import branch_core as core
import inject69 as inj
import pandas as pd
from threadpoolctl import threadpool_limits

REAL = [
    "abalone",
    "bands",
    "churn",
    "concrete",
    "diabetes",
    "glass",
    "healthinsurance",
    "kidney",
    "mammography",
    "psid1976",
    "shoppers",
    "spectf",
    "thyroid",
    "wells",
]
SIM = [
    "approval",
    "chess",
    "cleveland",
    "datacar",
    "donation",
    "glioma",
    "grid",
    "liver",
    "maintenance",
    "mushroom",
    "optdigits",
    "psid1976",
]
ORDER = ["task", "repeat", "B", "law"]
SUMMARY = core.HERE / "branch_cases.csv"
EVENTS = core.HERE / "branch_windows.csv.gz"


def cases():
    import data66

    matrices = sorted(inj.tables(), key=lambda z: z[0])[:12]
    assert [k for k, _ in matrices] == SIM
    for task, x in matrices:
        for i in range(4):
            h = inj.make(task, x, i, 690731, balanced=True)
            for law in inj.LAWS:
                truth = h.pair if law in ("weak", "strong", "mixed") else None
                for b in (64, 128):
                    yield (task, i, b, law), h.split(b, law), truth
    keys = set()
    for j in data66.jobs("pilot", 690732, 4):
        _, task, i, b = j[:4]
        keys.add(task)
        if task in REAL:
            yield (task, i, b, "observed"), data66.unpack(j), None
    assert sorted(keys)[::5] == REAL


def run(item):
    key, sample, truth = item
    _task, i, _b, _law = key
    with threadpool_limits(limits=1):
        # On the first history of each matrix and law crosscheck every window
        # by invoking the stock selective kernel through the permissions mask.
        base, windows = core.experiment(sample, truth, verify=(i == 0))
    head = dict(zip(ORDER, key, strict=True))
    return {**head, **base}, [{**head, **r} for r in windows]


def simulate(workers):
    start = time.monotonic()
    head, rows = [], []
    with ProcessPoolExecutor(workers) as pool:
        for j, (case, windows) in enumerate(pool.map(run, cases(), chunksize=2), 1):
            head.append(case)
            rows.extend(windows)
            if j % 80 == 0 or j == 592:
                print(f"{j} / 592 cases, {time.monotonic() - start:.1f} s", flush=True)
    return pd.DataFrame(head), pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    option = parser.add_mutually_exclusive_group()
    option.add_argument(
        "--check",
        action="store_true",
        help="Verify all recorded windows and rebuild summaries without fitting.",
    )
    option.add_argument(
        "--replay",
        action="store_true",
        help="Recompute all fits and verify all recorded windows and summaries.",
    )
    args = parser.parse_args()
    if not args.check:
        cases_df, rows = simulate(args.workers)
        for df, path in ((cases_df, SUMMARY), (rows, EVENTS)):
            if args.replay:
                pd.testing.assert_frame_equal(
                    pd.read_csv(path), df, check_dtype=False, atol=1e-13, rtol=1e-13
                )
            else:
                compression = {"method": "gzip", "mtime": 0} if path == EVENTS else None
                df.to_csv(path, mode="x", index=False, compression=compression)
    from branch_stats import report

    report(pd.read_csv(SUMMARY), pd.read_csv(EVENTS), args.replay or args.check)


if __name__ == "__main__":
    main()
