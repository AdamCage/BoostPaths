"""063, additional low-label check at B=64, same test rows as 061 at B=128."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from study063 import evaluate, save, study


def main(workers, check):
    cases = [j for j in study.jobs("new") if j[3] == 64]
    assert len(cases) == 72
    results = evaluate(cases[0])[0]
    with ProcessPoolExecutor(workers) as pool:
        for rows, _ in pool.map(evaluate, cases[1:]):
            results.extend(rows)
    save("small", pd.DataFrame(results), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.check)
