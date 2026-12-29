"""063. Repeat the original restart harness after parallel work ended."""

import argparse

import bench_curve as curve
import bench_targets as targets
import pandas as pd

D = curve.HERE
OUTPUT = D / "timing_repeat.csv"
REPORT = D / "timing_targets.csv"


def main(run, shared):
    loaded = curve.study.read(curve.DEST)
    if run:
        curve.DEST = OUTPUT
        for attempt in range(6):
            try:
                curve.run(replay=False, shared=shared)
                break
            except RuntimeError as err:
                if attempt == 5 or "Background load" not in str(err):
                    raise
    targets.DEST = OUTPUT
    data = targets.verify()
    cols = [k for k in loaded if not k.endswith(("_cpu", "_seconds"))]
    pd.testing.assert_frame_equal(
        data[cols],
        loaded[cols],
        check_dtype=False,
        check_exact=False,
        atol=1e-11,
        rtol=1e-10,
    )
    print("Within initial criterion:", data.initial_cpu.max() < 20)
    summary = targets.summarize(targets.targets(targets.metrics(data)))
    if run:
        summary.to_csv(REPORT, index=False, float_format="%.17g", lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(
            curve.study.read(REPORT),
            summary,
            check_dtype=False,
            check_exact=False,
            atol=1e-11,
            rtol=1e-10,
        )
    print(
        summary.query("reference=='Light'")[
            ["model", "hits", "median_ttq", "policy_seconds"]
        ]
    )
    print(
        "Background",
        data.initial_cpu.median(),
        "cycles",
        data.cycle_cpu.min(),
        data.cycle_cpu.median(),
        data.cycle_cpu.max(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    p.add_argument("--shared", action="store_true")
    args = p.parse_args()
    main(args.run, args.shared)
