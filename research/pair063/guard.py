"""063c. A static interaction contrast guards adaptive repeated search."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from extension import jobs
from study063 import LAWS, evaluate, pd, save


def test_case(job):
    scores, stats = evaluate(job, ("coverage", "fresh", "selective", "guard"), True)
    if stats:
        assert len({m["pairs"] for m in stats}) == 1
        assert all(m["granted"] >= m["replayed"] for m in stats[-2:])
    return scores, stats


def median_case(job):
    scores, stats = evaluate(job, ("coverage", "fresh", "guard", "median"), True)
    if stats:
        assert len({m["pairs"] for m in stats}) == 1
        assert all(m["granted"] >= m["replayed"] for m in stats[-2:])
    return scores, stats


def main(workers, check, median=False):
    begin = 5000 if median else 4000
    laws = (*LAWS, "mixed", "shift") if median else (*LAWS, "mixed")
    prefix = "median" if median else "guard"
    evaluate_job = median_case if median else test_case
    synthetic = [
        (128, p, r, law)
        for r in range(begin, begin + 64)
        for p in (12, 128)
        for law in laws
    ]
    actual = list(jobs(range(10, 14)))
    assert (len(synthetic), len(actual)) == (1024 if median else 896, 216)
    evaluate_job(synthetic[0])
    with ProcessPoolExecutor(workers) as pool:
        for name, cases in ((prefix + "_real", actual), (prefix + "_sim", synthetic)):
            rows, stats = [], []
            for i, (scores, log) in enumerate(pool.map(evaluate_job, cases), 1):
                rows.extend(scores)
                stats.extend(log)
                if i % 72 == 0:
                    print(i, len(cases), flush=True)
            save(name, pd.DataFrame(rows), check)
            save(name + "_paths", pd.DataFrame(stats), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--check", action="store_true")
    p.add_argument("--median", action="store_true")
    args = p.parse_args()
    main(args.workers, args.check, args.median)
