"""Run the frozen 064b protocol on the last replication panel."""

import argparse

import numpy as np
import prefix_budget
from inputs64 import split


def experiments(group):
    if group in ("precision1", "precision2"):
        from precision import cases

        yield from cases(int(group[-1]))
        return
    if group != "third":
        yield from prefix_budget.experiments(group)
        return
    import third64

    for task, x, y in third64.panels():
        assert len(y) >= 328 and np.isfinite(x).all()
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(6):
            rng = np.random.default_rng([641104, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield ("third", task, r, n, x, y, tr, te, split(x, y, tr, seed), seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    prefix_budget.main(list(experiments("third")), args.workers, "third")
