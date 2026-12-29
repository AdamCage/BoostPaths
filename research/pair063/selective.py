"""063b. Conditional replay and its block-permuted negative control."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from extension import jobs
from study063 import LAWS, evaluate, pd, save


def test_case(job):
    scores, stats = evaluate(job, ("coverage", "fresh", "selective", "permuted"), True)
    if stats:
        assert len({m["pairs"] for m in stats}) == 1
        assert stats[-1]["granted"] == stats[-2]["granted"]
        assert all(m["granted"] >= m["replayed"] for m in stats[-2:])
    return scores, stats


def main(workers, check):
    synthetic = [
        (128, p, r, law)
        for r in range(2000, 2032)
        for p in (12, 48, 128)
        for law in LAWS
    ]
    actual = list(jobs(range(6, 10)))
    assert (len(synthetic), len(actual)) == (576, 216)
    test_case(synthetic[0])
    with ProcessPoolExecutor(workers) as pool:
        for name, cases in (("select_real", actual), ("select_sim", synthetic)):
            rows, stats = [], []
            for i, (scores, log) in enumerate(pool.map(test_case, cases), 1):
                rows.extend(scores)
                stats.extend(log)
                if i % 72 == 0:
                    print(i, len(cases), flush=True)
            save(name, pd.DataFrame(rows), check)
            save(name + "_paths", pd.DataFrame(stats), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.workers, args.check)
