"""Second official repeat of the 18 TabArena tasks pinned in study 252."""
import argparse
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd

from research.capped246.data import digest, disjoint
from research.capped246.ledger import ROOT, encode, require, save
from research.gate252 import arena


CACHE = ROOT / "outputs/energy255"
BASE = CACHE / "arrays"
META = CACHE / "meta.json"
SEED = 255011
TASKS = tuple(sorted(arena.SOURCES))


def _repeat(blob, n):
    """Each three-fold repeat has 3*n rows and one test membership per ID."""
    data = blob.split(b"@data", 1)[1].lstrip()
    a = pd.read_csv(BytesIO(data), header=None, names=["part", "row", "rep", "fold"],
                    skiprows=3*n, nrows=3*n)
    require(len(a) == 3*n and (a.rep == 1).all() and set(a.part) == {"TRAIN", "TEST"}
            and a.row.dtype.kind in "iu" and a.fold.dtype.kind in "iu", "Invalid repeat 1")
    for j in range(3):
        require(np.array_equal(np.sort(a.row[a.fold == j]), np.arange(n)), "Invalid fold rows")
    test = a[a.part == "TEST"].sort_values("row")
    require(np.array_equal(test.row, np.arange(n)), "Invalid test membership")
    return test.fold.to_numpy(dtype=np.int64)


def _file(t, j, z, var):
    require(t in TASKS and type(j) is int and j in range(3)
            and type(z) is int and z in range(3), "Unknown source, fold or role")
    return BASE / f"{t}-{j}-{z}-{var}.npy"


def part(t, j, z, info):
    """Read one role only (0 train, 1 validation, 2 test) and verify its digest."""
    x, y = (np.load(_file(t, j, z, v), allow_pickle=False) for v in ("x", "y"))
    require(digest(x, y) == info["groups"][z] and x.shape == (info["n"][z], info["width"])
            and y.shape == (len(x),) and y.sum() == info["positive"][z], "Changed input cache")
    return x, y


def _design(t, j, arrays, check):
    x, y, tr, va, te, fields = arrays
    ids = tr, va, te
    require(np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(y)))
            and disjoint(x, ids), f"Invalid partition or binary32 collision in {t} fold {j}")
    require(len(fields) == x.shape[1] and set(fields) == set(range(arena.SOURCES[t].fields)),
            "Field mapping")
    token = int.from_bytes(sha256(t.encode()).digest()[:4], "little")
    rng = np.random.default_rng([SEED, token, j])
    info = dict(width=x.shape[1], n=[len(i) for i in ids], positive=[int(y[i].sum()) for i in ids],
                groups_x=fields, source=digest(x, y, *ids), groups=[])
    for z, rows in enumerate((np.sort(tr), np.sort(va), rng.permutation(te))):
        u, v = x[rows], y[rows]
        info["groups"].append(digest(u, v))
        if not check:
            for var, a in (("x", u), ("y", v)):
                path = _file(t, j, z, var)
                if not path.exists():
                    with path.open("xb") as f:
                        np.save(f, a, allow_pickle=False)
        part(t, j, z, info)
    return info


def materialize(check=False):
    arena.inventory()
    if not check:
        BASE.mkdir(parents=True, exist_ok=True)
    meta = {}
    for t in TASKS:
        s = arena.SOURCES[t]
        fields, y, first = arena._source(s)
        outer = _repeat(arena._read(*arena._files(s)[1]), s.n)
        require(all(not np.array_equal(first == j, outer == j) for j in range(3)), "Repeat 0 reused")
        meta[t] = [_design(t, j, arena._prepare(fields, y, outer, j, [SEED, s.task, j]), check)
                   for j in range(3)]
    if check:
        require(META.read_bytes() == encode(meta), "Changed design metadata")
    else:
        save(META, encode(meta))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Regenerate in memory and verify all caches")
    mode.add_argument("--fetch", action="store_true", help="Fetch missing pinned OpenML inputs first")
    args = parser.parse_args()
    if args.fetch:
        arena.fetch()
    meta = materialize(args.check)
    print("Verified", len(meta), "sources, repeat 1, three folds each.", sha256(encode(meta)).hexdigest())
