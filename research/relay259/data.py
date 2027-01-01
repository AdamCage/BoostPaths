"""Reproduce the 257 and 258 roles with train-only ranks and nested group IDs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json

from research.capped246.ledger import ROOT, encode, require, save


CACHE = ROOT / "outputs/relay259"
ARRAYS = CACHE / "arrays"
SOURCES = ROOT / "results/259/sources.json"
CARTE_SHA = "8627629f82e8d2c49a75f219742de4aed0ae34fe7afbf87f0d2291e313deaa11"


def _file(t, j, z):
    require(isinstance(t, str) and t.isidentifier() and type(j) is int and j in range(3)
            and type(z) is int and z in range(3), "Expected task, fold and role")
    return ARRAYS / f"{t}-{j}-{z}.npz"


def part(t, j, z, info):
    """Authenticate and read a single role. g is for splitting, never a predictor."""
    import numpy as np
    blob = _file(t, j, z).read_bytes()
    require(sha256(blob).hexdigest() == info["sha256"][z], "Changed role SHA-256")
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        x, y, g = (data[key] for key in ("x", "y", "g"))
    n = info["n"][z]
    require(x.shape == (n, info["width"]) and y.shape == g.shape == (n,)
            and x.dtype == np.float64 and y.dtype == g.dtype == np.int64
            and all(a.flags.c_contiguous for a in (x, y, g))
            and np.isfinite(x).all() and np.isin(y, [0, 1]).all()
            and y.sum() == info["positive"][z] and len(np.unique(g)) == info["groups"][z],
            "Role schema or counts")
    return x, y, g


def _pack(**arrays):
    import numpy as np
    stream = BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def _arena_parts(t, j, fields, y, groups, outer, reference):
    """Recover 257 row IDs before its array compaction. Check the original design."""
    import numpy as np
    from research.capped246.data import digest
    from research.gate252 import arena
    from research.loom257 import data as loom

    test = np.flatnonzero(outer == j)
    pool = np.flatnonzero((outer != j) & ~np.isin(groups, groups[test]))
    train, valid = arena._inner(groups, pool, [loom.SEED, arena.SOURCES[t].task, j])
    # On this fixed repeat only validation lost additional rows in arena._prepare.
    # Reconstruct that filter with the *old* encoding, then discard the encoding.
    old, mapping = arena._encode(fields, train)
    key = arena._keys(old)
    valid = valid[~np.isin(key[valid], key[test])]
    rows = np.sort(np.concatenate([train, valid, test]))
    ids = [np.searchsorted(rows, u).astype(np.int64) for u in (train, valid, test)]
    require(mapping == reference["groups_x"] and
            digest(old[rows], y[rows], *ids) == reference["source"], "Changed 257 partition")
    token = int.from_bytes(sha256(t.encode()).digest()[:4], "little")
    rng = np.random.default_rng([loom.SEED, token, j])
    parts = [train, valid, rng.permutation(test)]
    require([digest(old[u], y[u]) for u in parts] == reference["groups"], "Changed 257 roles")
    return parts


def _carte_parts(t, j, y, groups, outer):
    import numpy as np
    from research.carte258 import prepare as carte

    rng = np.random.default_rng([carte.SEED, list(carte.TABLES).index(t), 1+j])
    pool, test = np.flatnonzero(outer != j), np.flatnonzero(outer == j)
    valid = carte.validation(groups[pool], y[pool], rng)
    return [rng.permutation(u) for u in (pool[~valid], pool[valid], test)]


def _audit(matrix, groups, parts, panel):
    """Check disjoint entities and closure of training profiles at binary32 precision."""
    import numpy as np
    from research.carte258 import prepare as carte
    from research.gate252 import arena

    n_groups = [len(np.unique(groups[u])) for u in parts]
    require(sum(n_groups) == len(np.unique(groups[np.concatenate(parts)])), "Shared group")
    train = parts[0]
    _, first, code = np.unique(arena._keys(matrix[train]), return_index=True, return_inverse=True)
    require(np.array_equal(groups[train], groups[train[first[code]]]), "Split training profile")
    overlap = carte.overlap(matrix, parts)
    require(overlap["train_valid"] == overlap["train_test"] == [0, 0]
            and (panel == "carte" or overlap["valid_test"] == [0, 0]), "Shared encoded profile")
    return n_groups, overlap


def _fold(t, j, panel, x, y, groups, parts, cats, reference, check):
    import numpy as np
    from research.carte258 import prepare as carte

    matrix = carte.transform(x, parts[0], [x.columns[k] for k in cats])
    counts, overlap = _audit(matrix, groups, parts, panel)
    width = matrix.shape[1]
    info = dict(panel=panel, fields=list(x), groups_x=list(range(width)), width=width,
                cats=cats, levels=[int(matrix[parts[0], k].max()) for k in cats],
                groups=counts, overlap32=overlap, n=list(map(len, parts)),
                positive=[int(y[u].sum()) for u in parts],
                row_hash=[sha256(u.astype("<i8").tobytes()).hexdigest() for u in parts])
    require(all(info[k] == reference[k] for k in ("cats", "n", "positive")), "Changed roles")
    if panel == "carte":
        require(all(info[k] == v for k, v in reference.items() if k != "sha256"), "Changed 258 split")
    info["sha256"] = []
    for z, rows in enumerate(parts):
        a, b = matrix[rows], y[rows]
        if panel == "carte":
            require(sha256(_pack(x=a, y=b)).hexdigest() == reference["sha256"][z], "Changed 258 role")
        blob = _pack(x=a, y=b, g=groups[rows].astype(np.int64))
        path = _file(t, j, z)
        if check:
            require(path.read_bytes() == blob, "Changed role " + path.name)
        else:
            save(path, blob)
        info["sha256"].append(sha256(blob).hexdigest())
    return info


def prepare(fetch=False, check=False):
    import numpy as np
    import pandas as pd
    from research.carte258 import prepare as carte
    from research.gate252 import arena
    from research.loom257 import data as loom

    require(not (check and fetch), "Check is offline")
    a = json.loads((ROOT / "results/257/protocol.json").read_bytes())["meta"]
    b = carte.SOURCES.read_bytes()
    require(sha256(encode(a)).hexdigest() == loom.META_SHA and sha256(b).hexdigest() == CARTE_SHA,
            "Changed parent experiment")
    b = json.loads(b)["meta"]
    require(set(a) == set(arena.SOURCES) and set(b) == set(carte.TABLES) and not set(a) & set(b),
            "Source list")
    if fetch:
        arena.fetch()
    arena.inventory()
    if not check:
        ARRAYS.mkdir(parents=True, exist_ok=True)
        SOURCES.parent.mkdir(parents=True, exist_ok=True)
    meta = {}
    for t, folds in sorted({**a, **b}.items()):
        if t in a:
            panel = "arena"
            s = arena.SOURCES[t]
            fields, y, _ = arena._source(s)
            header = arena._read(*arena._files(s)[0]).split(b"@DATA", 1)[0].decode("utf-8")
            names = [line.split(None, 2)[1].strip("'\"") for line in header.splitlines()
                     if line.upper().startswith("@ATTRIBUTE ")]
            names.remove(s.target)
            x = pd.DataFrame(dict(zip(names, fields, strict=True)))
            groups = arena._raw_keys(fields)
            cats = [k for k, v in enumerate(fields) if v.dtype.kind != "f"]
            outer = loom._fourth(arena._read(*arena._files(s)[1]), s.n)
        else:
            panel = "carte"
            x, y, groups, source = carte._source(t, fetch)
            cats = [k for k, name in enumerate(x) if name in source["categorical"]]
            rng = np.random.default_rng([carte.SEED, list(carte.TABLES).index(t), 0])
            outer = carte.stratify(groups, y, 3, rng)
        meta[t] = []
        for j, reference in enumerate(folds):
            parts = (_arena_parts(t, j, fields, y, groups, outer, reference) if panel == "arena"
                     else _carte_parts(t, j, y, groups, outer))
            meta[t].append(_fold(t, j, panel, x, y, groups, parts, cats, reference, check))
        print(t, [i["n"] for i in meta[t]], flush=True)
    blob = encode(dict(meta=meta, arena_meta_sha256=loom.META_SHA, carte_sources_sha256=CARTE_SHA))
    if check:
        require(SOURCES.read_bytes() == blob, "Changed design metadata")
    else:
        save(SOURCES, blob)
    print("Verified", len(meta), "sources,", sha256(blob).hexdigest())
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Regenerate all roles offline and compare bytes")
    mode.add_argument("--fetch", action="store_true", help="Fetch absent pinned source files first")
    prepare(**vars(parser.parse_args()))
