"""Fourth official TabArena repeat, using the cohort and role checks of 252–256."""
import argparse
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd

from research.capped246.ledger import ROOT, encode, require, save
from research.energy255 import native
from research.gate252 import arena
from research.offset256 import data as previous


SEED = 257011
CACHE = ROOT / "outputs/loom257"
BASE = CACHE / "arrays"
META = CACHE / "meta.json"
META_SHA = "5beccb5019cf88739fed335f8ef9d3620dfe81d299b12215af85dfece9db55a4"
_roles = previous._role_store()
_roles.BASE, _roles.SEED, _roles.CACHE, _roles.META = BASE, SEED, CACHE, META
TASKS = _roles.TASKS


def part(t, j, z, info):
    return _roles.part(t, j, z, info)


def _fourth(blob, n):
    block = blob.split(b"@data", 1)[1].lstrip()
    a = pd.read_csv(BytesIO(block), header=None, names=["part", "row", "rep", "fold"],
                    skiprows=9*n, nrows=3*n)
    require(len(a) == 3*n and (a.rep == 3).all() and set(a.part) == {"TRAIN", "TEST"}
            and a.row.dtype.kind in "iu" and a.fold.dtype.kind in "iu"
            and set(a.fold) == {0, 1, 2} and a.row.between(0, n-1).all()
            and not a.duplicated(["fold", "row"]).any(), "Invalid repeat 3")
    test = a.loc[a.part == "TEST"].sort_values("row")
    require(np.array_equal(test.row, np.arange(n)), "Incorrect test membership")
    return test.fold.to_numpy(dtype=np.int64)


def materialize(check=False):
    arena.inventory()
    if not check:
        BASE.mkdir(parents=True, exist_ok=True)
    meta = {}
    for t in TASKS:
        s = arena.SOURCES[t]
        fields, y, first = arena._source(s)
        cats = native.categorical(s)
        require(cats == [i for i, v in enumerate(fields) if v.dtype.kind != "f"], "ARFF field type")
        blob = arena._read(*arena._files(s)[1])
        past = first, _roles._repeat(blob, s.n), previous._third(blob, s.n)
        outer = _fourth(blob, s.n)
        require(all(not np.array_equal(old == k, outer == j) for old in past
                    for j in range(3) for k in range(3)), "Earlier test fold reused")
        meta[t] = []
        for j in range(3):
            arrays = arena._prepare(fields, y, outer, j, [SEED, s.task, j])
            meta[t].append(dict(_roles._design(t, j, arrays, check), cats=cats))
    require(sha256(encode(meta)).hexdigest() == META_SHA, "Unexpected repeat 3 design")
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
    print("Verified", len(meta), "sources, repeat 3, three folds each.", sha256(encode(meta)).hexdigest())
