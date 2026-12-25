"""Post-hoc sensitivity for 029. Cross the two centers with both sets of settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import shuffle_draws as s
from .selection import csv_bytes, digest


def replay(task):
    name, f, choices, previous = task
    p, k = choices[s.h.METHODS.index("zero")]
    original = previous[s.h.METHODS.index("zero")]
    if not p % 3:
        return np.tile(original, (s.REPS, 1))
    X, y = s.load_task(name)
    tr, te, _ = s.h.split_info(name, y, f)
    A, u, V = X[tr], y[tr], X[te]
    count = int(s.h.PREFIX[k])
    states = s.fresh_seeds(s.TASKS.index(name), f, "shuffle")
    return np.stack([s.h.fit("shuffle", p, A, u, seed, count).margin(V) for seed in states])


def cross(own_s, swap_s, swap_z, own_z):
    # Average the method difference over both profiles, and vice versa.
    at_s = own_s-swap_z
    at_z = swap_s-own_z
    center = (at_s+at_z)/2
    settings = ((own_s-swap_s)+(swap_z-own_z))/2
    np.testing.assert_allclose(center+settings, own_s-own_z, atol=1e-14, rtol=0.)
    return dict(S_at_S=own_s, S_at_Z=swap_s, Z_at_S=swap_z, Z_at_Z=own_z,
                effect_at_S=at_s, effect_at_Z=at_z, total=own_s-own_z,
                center=center, settings=settings)


def analyze(tasks, original, extra):
    rows = []
    for i, name in enumerate(s.TASKS):
        _, y = s.load_task(name)
        z = np.full(len(y), np.nan)
        swapped = extra[name]
        if swapped.shape != (s.REPS, len(y)) or not np.isfinite(swapped).all():
            raise ValueError("Invalid crossover logits")
        for _, f, choices, previous in tasks[5*i:5*i+5]:
            _, te, _ = s.h.split_info(name, y, f)
            m = s.h.METHODS.index("zero")
            z[te] = previous[m]
            if choices[m][0] % 3 == 0:
                np.testing.assert_allclose(swapped[:, te], np.tile(z[te], (s.REPS, 1)),
                                           atol=1e-14, rtol=0.)
        scores = s.losses(original[name], y)
        if not np.isfinite(z).all() or not np.isfinite(scores).all():
            raise ValueError("Missing or nonfinite predictions")
        row = cross(scores[:s.REPS].mean(), s.losses(swapped, y).mean(),
                    scores[-2].mean(), s.losses(z, y).mean())
        rows.append(dict(task=name, **row))
    return csv_bytes(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/029"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    folder = args.out
    path = folder/"crossed.npz"
    table = folder/"crossed.csv"
    log = folder/"crossed.json"
    tasks = list(s.work())
    inputs = {**s.snapshot(), "src/boostpaths/shuffle_crossover.py": digest(__file__)}
    if args.action == "run":
        if any(f.exists() for f in (path, table, log)):
            raise FileExistsError("Use a fresh 029 replay directory")
        extra = {name: np.full((s.REPS, len(s.load_task(name)[1])), np.nan) for name in s.TASKS}
        with ProcessPoolExecutor(args.jobs) as pool:
            for task, pred in zip(tasks, pool.map(replay, tasks), strict=True):
                name, f = task[:2]
                _, te, _ = s.h.split_info(name, s.load_task(name)[1], f)
                extra[name][:, te] = pred
        with np.load(folder/"logits.npz") as original:
            table.write_bytes(analyze(tasks, original, extra))
        np.savez_compressed(path, **extra)
        files = {f.name: sha256(f.read_bytes()).hexdigest() for f in (path, table, folder/"logits.npz")}
        n = sum(choice[s.h.METHODS.index("zero")][0] % 3 != 0 for _, _, choice, _ in tasks)
        log.write_bytes(s.h.encode(dict(inputs=inputs, files=files, extra_fits=n*s.REPS)))
    info = json.loads(log.read_bytes())
    if (info["inputs"] != inputs or any(sha256((folder/k).read_bytes()).hexdigest() != v
                                       for k, v in info["files"].items())):
        raise ValueError("Crossover checksum mismatch")
    with np.load(folder/"logits.npz") as original, np.load(path) as extra:
        if analyze(tasks, original, extra) != table.read_bytes():
            raise ValueError("Crossover mismatch")
    print("Crossover verified", info["extra_fits"], "additional fits")


if __name__ == "__main__":
    main()
