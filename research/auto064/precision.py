"""Two fixed blocks of new splits on the same 26 tasks. Frozen 064b learners."""

import argparse

import numpy as np
import prefix_budget
from inputs64 import split


def cases(block):
    import further64
    import third64

    assert block in (1, 2)
    for task, x, y in [*further64.panels(), *third64.panels()]:
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(6):
            rng = np.random.default_rng([641104 + block, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (
                    "precision" + str(block),
                    task,
                    r,
                    n,
                    x,
                    y,
                    tr,
                    te,
                    split(x, y, tr, seed),
                    seed,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=18)
    args = p.parse_args()
    for block in (1, 2):
        jobs = list(cases(block))
        assert len(jobs) == 312
        prefix_budget.main(jobs, args.workers, "precision" + str(block))
