"""Reproduce the external panel, with natural units distinct from split groups."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

from research.capped246.ledger import ROOT, encode, require, save


SEED = 263011
REGISTRY = Path(__file__).with_name("registry.json")
REGISTRY_SHA = "8077e982060e51ef56c960de7e152158e16b4e85581424c95acddd602e1f77ee"
CACHE = ROOT / "outputs/external263"
RAW = CACHE / "raw"
ARRAYS = CACHE / "arrays"
SOURCES = ROOT / "results/263/sources.json"


def _file(task, j, z):
    require(isinstance(task, str) and task.isidentifier() and type(j) is int and j in range(3)
            and type(z) is int and z in range(3), "Expected task, fold and role")
    return ARRAYS / f"{task}-{j}-{z}.npz"


def part(task, j, z, info):
    """Authenticate and read one role. Neither g nor u belongs to the predictors."""
    import numpy as np
    blob = _file(task, j, z).read_bytes()
    require(sha256(blob).hexdigest() == info["sha256"][z], "Changed role SHA-256")
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        x, y, g, u = (data[key] for key in ("x", "y", "g", "u"))
    n = info["n"][z]
    require(x.shape == (n, info["width"]) and y.shape == g.shape == u.shape == (n,)
            and x.dtype == np.float64 and y.dtype == g.dtype == u.dtype == np.int64
            and all(a.flags.c_contiguous for a in (x, y, g, u))
            and np.isfinite(x).all() and np.isin(y, [0, 1]).all()
            and y.sum() == info["positive"][z] and len(np.unique(g)) == info["groups"][z]
            and len(np.unique(u)) == info["units"][z], "Role schema or counts")
    return x, y, g, u


def _inventory(fetch):
    blob = REGISTRY.read_bytes()
    require(sha256(blob).hexdigest() == REGISTRY_SHA, "Changed registry SHA-256")
    registry = json.loads(blob)
    for source in registry.values():
        for item in source["files"]:
            path = RAW / item["local"]
            if path.exists():
                raw = path.read_bytes()
            elif fetch:
                with urlopen(item["url"], timeout=180) as stream:
                    raw = stream.read(item["size"] + 1)
            else:
                raise FileNotFoundError(f"{path} missing. Run python -B -m research.external263.data --fetch")
            require(len(raw) == item["size"] and sha256(raw).hexdigest() == item["sha256"],
                    "Source SHA-256 mismatch " + path.name)
            if not path.exists():
                RAW.mkdir(parents=True, exist_ok=True)
                save(path, raw)
    return registry


def splits(task, g, y, chronology):
    import numpy as np
    from research.carte258.prepare import stratify, validation

    token = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    if chronology is not None:
        rng = np.random.default_rng([SEED, token, 1])
        yield [rng.permutation(np.flatnonzero(chronology == z)) for z in range(3)]
    else:
        outer = stratify(g, y, 3, np.random.default_rng([SEED, token, 0]))
        for j in range(3):
            rng = np.random.default_rng([SEED, token, j + 1])
            pool, test = np.flatnonzero(outer != j), np.flatnonzero(outer == j)
            val = validation(g[pool], y[pool], rng)
            yield [rng.permutation(rows) for rows in (pool[~val], pool[val], test)]


def _source(task, expected):
    import numpy as np
    import pandas as pd
    from research.carte258.prepare import components
    from .loaders import load

    x, y, cats, keys, chronology, units = load(task, RAW)
    width = expected["p"] + int(task in ("shelter", "ttc"))
    require(x.shape == (expected["n"], width) and y.sum() == expected["events"]
            and x.isna().sum().sum() == expected["missing"]
            and x.duplicated().sum() == expected["duplicate_profiles_extra"], "Source schema")
    x = x.copy()
    for name in x:
        if name in cats:
            x[name] = ("C" + x[name].astype("string")).fillna("M").astype(str)
        else:
            x[name] = x[name].astype(float)
    # Link complete raw profiles and each key independently, before encoding.
    codes = np.stack([pd.factorize(x[c], sort=False)[0] for c in x], axis=1)
    profile = np.unique(codes, axis=0, return_inverse=True)[1].ravel()
    g = components(pd.DataFrame(profile), [pd.DataFrame(k) for k in keys]).astype(np.int64)
    n_groups = expected.get("joint_components", expected["groups"])
    require(len(np.unique(g)) == (len(y) if task == "gas" else n_groups), "Linkage count")
    return x, y, cats, g, units, chronology


def _fold(task, j, x, y, cats, g, units, parts, check):
    import numpy as np
    from research.carte258.prepare import overlap, transform

    require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y))),
            "Role coverage")
    require(all(len(r) >= 32 and set(y[r]) == {0, 1} for r in parts), "Invalid binary role")
    counts = [[len(np.unique(a[r])) for r in parts] for a in (g, units)]
    require(all(sum(c) == len(np.unique(a)) for c, a in zip(counts, (g, units))),
            "Shared split group or natural unit")
    matrix = transform(x, parts[0], cats)
    match = overlap(matrix, parts)
    require(all(v == [0, 0] for v in match.values()), "Shared encoded profile")
    indices = [k for k, name in enumerate(x) if name in cats]
    hashes = []
    for z, rows in enumerate(parts):
        stream = BytesIO()
        np.savez(stream, x=matrix[rows], y=y[rows], g=g[rows], u=units[rows])
        blob = stream.getvalue()
        path = _file(task, j, z)
        if check:
            require(path.read_bytes() == blob, "Changed role file " + path.name)
        else:
            save(path, blob)
        hashes.append(sha256(blob).hexdigest())
    width = matrix.shape[1]
    return dict(width=width, fields=list(x), groups_x=list(range(width)), cats=indices,
                levels=[int(matrix[parts[0], k].max()) for k in indices],
                groups=counts[0], units=counts[1], n=list(map(len, parts)),
                positive=[int(y[r].sum()) for r in parts], sha256=hashes, overlap32=match,
                row_hash=[sha256(r.astype("<i8").tobytes()).hexdigest() for r in parts])


def prepare(fetch=False, check=False):
    require(not (check and fetch), "Check is offline")
    registry = _inventory(fetch)
    if not check:
        ARRAYS.mkdir(parents=True, exist_ok=True)
        SOURCES.parent.mkdir(parents=True, exist_ok=True)
    meta = {}
    for task, expected in registry.items():
        x, y, cats, g, units, chronology = _source(task, expected)
        meta[task] = [_fold(task, j, x, y, cats, g, units, parts, check)
                      for j, parts in enumerate(splits(task, g, y, chronology))]
        print(task, [info["n"] for info in meta[task]], flush=True)
    blob = encode(dict(meta=meta, seed=SEED, registry_sha256=REGISTRY_SHA))
    if check:
        require(SOURCES.read_bytes() == blob, "Changed design metadata")
    else:
        save(SOURCES, blob)
    print("Verified", len(meta), "sources,", sha256(blob).hexdigest())
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Regenerate offline and compare bytes")
    mode.add_argument("--fetch", action="store_true", help="Fetch absent pinned source files first")
    prepare(**vars(parser.parse_args()))
