"""Additional public replication using the frozen 064 estimators."""

import argparse

from inputs64 import np, split


def jobs():
    from public64 import panels

    for task, x, y in panels():
        key = int.from_bytes(task.encode("utf8"), "little")
        assert len(y) >= 328 and np.isfinite(x).all()
        for r in range(6):
            rng = np.random.default_rng([640902, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (
                    "external",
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
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.ablation:
        import ablation

        ablation.run("external", list(jobs()), args.workers, args.check)
    else:
        import budget

        budget.main(list(jobs()), args.workers, "external")
