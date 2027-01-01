"""Repeat index 2 of the pinned TabArena cohort, with original categorical field IDs."""
import argparse
from hashlib import sha256
from importlib.util import find_spec, module_from_spec
from io import BytesIO

import numpy as np
import pandas as pd

from research.capped246.ledger import ROOT, encode, require, save
from research.energy255 import native
from research.gate252 import arena


SEED = 256011
CACHE = ROOT / "outputs/offset256"
META = CACHE / "meta.json"
BASE = CACHE / "arrays"
META_SHA = "6f00ca43036a24db7895856baaa6c037b3404ac73dea4864624de30b031dca5c"


def _role_store():
    # 255 binds its cache and seed at module scope. Load a private instance so
    # its tested writer/reader can be reused without changing the frozen study.
    spec = find_spec("research.energy255.data")
    store = module_from_spec(spec)
    spec.loader.exec_module(store)
    store.SEED, store.BASE, store.CACHE, store.META = SEED, BASE, CACHE, META
    return store


_roles = _role_store()
TASKS = _roles.TASKS


def part(t, j, z, info):
    """Read only one role, validating its array digests against the fold metadata."""
    return _roles.part(t, j, z, info)


def _third(blob, n):
    """Read repeat 2, checking one assignment per fold and one test role per row."""
    data = blob.split(b"@data", 1)[1].lstrip()
    a = pd.read_csv(BytesIO(data), header=None, names=["part", "row", "rep", "fold"],
                    skiprows=6*n, nrows=3*n)
    require(len(a) == 3*n and (a.rep == 2).all() and set(a.part) == {"TRAIN", "TEST"}
            and a.row.dtype.kind in "iu" and a.fold.dtype.kind in "iu"
            and set(a.fold) == {0, 1, 2} and a.row.between(0, n-1).all()
            and not a.duplicated(["fold", "row"]).any(), "Invalid repeat 2")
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
        second, outer = _roles._repeat(blob, s.n), _third(blob, s.n)
        require(all(not np.array_equal(old == k, outer == j) for old in (first, second)
                    for j in range(3) for k in range(3)), "Earlier test fold reused")
        meta[t] = []
        for j in range(3):
            arrays = arena._prepare(fields, y, outer, j, [SEED, s.task, j])
            info = _roles._design(t, j, arrays, check)
            meta[t].append(dict(info, cats=cats))
    require(sha256(encode(meta)).hexdigest() == META_SHA, "Unexpected repeat 2 design")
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
    print("Verified", len(meta), "sources, repeat 2, three folds each.", sha256(encode(meta)).hexdigest())
