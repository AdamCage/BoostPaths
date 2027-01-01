"""Prepare pinned CARTE tables, assigning whole entities before train-only coding."""
import argparse
from hashlib import sha256
from io import BytesIO
import unicodedata
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from research.capped246.ledger import ROOT, encode, require, save


REVISION = "8278e97aac2690ad7e780ff78f77e932e1c59cab"
BASE = "https://huggingface.co/datasets/inria-soda/carte-benchmark/resolve/" + REVISION
SEED = 258011
RAW = ROOT / "outputs/carte258/raw"
ARRAYS = ROOT / "outputs/carte258/arrays"
SOURCES = ROOT / "results/258/sources.json"
# Each schema lists numeric, categorical, entity keys and target. A tuple in
# the entity list is a composite identifier, distinct keys are linked by OR.
TABLES = {
    "michelin": (
        "727e78d91ac21aa9133b85d019910d095a4184bea2aef3d61ddd1933253d7833", 6832, 3445,
        "Award", ["Longitude", "Latitude"], ["Location", "Cuisine"], [("Name",), ("Address",)]),
    "roger_ebert": (
        "2c37e421649f8a321e39f71977ded8cb5c4a132484ca7e76138747a4c0b6b746", 2687, 1334,
        "critic_rating", ["year", "duration"], ["directors", "first_actor", "genre", "pg_rating"],
        [("movie_name", "year")]),
    "us_accidents_severity": (
        "6ea5e3a3deecba57bc442e411b92965482260ad98b0225376329d605a1d59d63", 21656, 11191,
        "Severity", ["Year"], ["Street", "Side", "City", "County", "Zipcode", "Sunrise_Sunset",
                               "State", "Nearby_Point_of_Interest"], [("Location",)]),
    "whisky": (
        "86f147c10c1d6e95b3bcb1cd182071235eb4798d2ec07a09ff92d87c156b382e", 1812, 918,
        "Meta_Critic", [], ["Cost", "Class", "Country", "Type"], [("Whisky",)]),
    "zomato": (
        "934c1296db62c1e881d13bd299f0d5c42bfd7463a9c3d0ca08be32de313213b6", 61441, 31290,
        "rating", ["cost"], ["city", "cuisine"], [("name", "city"), ("address",), ("lic_no",)]),
}


def _raw(t, fetch=False):
    path = RAW / f"{t}.parquet"
    url = f"{BASE}/data_carte/{t}/raw.parquet"
    if path.exists():
        blob = path.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(f"{path} missing. Run python -m research.carte258.prepare --fetch")
        with urlopen(url, timeout=120) as stream:
            blob = stream.read()
    require(sha256(blob).hexdigest() == TABLES[t][0], "Source SHA-256 mismatch: " + t)
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        save(path, blob)
    return pd.read_parquet(BytesIO(blob), engine="pyarrow"), url


def _text(v):
    return "" if pd.isna(v) else " ".join(unicodedata.normalize("NFKC", str(v)).casefold().split())


def _codes(frame):
    return frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy(np.int64)


def components(profile, keys):
    """Transitive closure of all input-profile and nonmissing entity matches."""
    n = len(profile)
    row = np.arange(n)
    edges = []
    for key in [profile, *keys]:
        codes = _codes(key)
        first = np.full(n, n)
        np.minimum.at(first, codes, row)
        linked = first[codes]
        if key is not profile:
            absent = (key.isna() | key.eq("")).any(axis=1).to_numpy()
            linked[absent] = row[absent]
        edges.append(linked)
    graph = coo_matrix((np.ones(n*len(edges)), (np.tile(row, len(edges)), np.concatenate(edges))),
                       shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _source(t, fetch=False):
    checksum, n, events, target, nums, cats, identities = TABLES[t]
    raw, url = _raw(t, fetch)
    y = raw[target].to_numpy()
    require(len(y) == n and np.isin(y, [0, 1]).all() and y.sum() == events, "Invalid binary target")
    y = y.astype(np.int64)
    duplicate = int(raw.duplicated().sum())
    if t == "roger_ebert":
        raw["first_actor"] = raw.actors.str.split(",", n=1).str[0]
    if t == "zomato":
        raw["lic_no"] = raw.lic_no.where(raw.lic_no.str.fullmatch("[0-9]{14}", na=False))
    fields = nums + cats
    require(len(set(fields)) == len(fields) and target not in fields, "Predictors")
    for c in set(cats).union(*identities):
        raw[c] = raw[c].map(_text)
    x = raw[fields].copy()
    for c in nums:
        # Five release years in the Roger Ebert snapshot use the literal string "nan".
        value = x[c].mask(x[c].eq("nan")) if (t, c) == ("roger_ebert", "year") else x[c]
        x[c] = pd.to_numeric(value, errors="raise").astype(np.float64)
        require(not np.isinf(x[c]).any(), "Infinite input")
    # Match profiles also at the precision seen by float32 implementations.
    profile = x.astype({c: np.float32 for c in nums})
    groups = components(profile, [raw[list(k)] for k in identities])
    ids = _codes(profile)
    pos = np.bincount(ids, weights=y)
    counts = np.bincount(ids)
    summary = dict(url=url, sha256=checksum, n=n, positive=events, target=target,
                   numeric=nums, categorical=cats, entities=identities,
                   excluded=sorted(set(raw.columns)-set(fields)-{target}),
                   duplicates=duplicate, profiles=len(counts),
                   conflicting_profiles=int(((pos > 0) & (pos < counts)).sum()),
                   groups=int(groups.max()+1), largest_group=int(np.bincount(groups).max()))
    return x, y, groups, summary


def stratify(groups, y, k, rng):
    """Largest groups first, greedy balance of squared class and total load fractions."""
    _, ids, n = np.unique(groups, return_inverse=True, return_counts=True)
    require(len(n) >= k and set(y) == {0, 1}, "Insufficient groups or classes")
    pos = np.bincount(ids, weights=y)
    sizes = np.column_stack((n-pos, pos, n))
    order = rng.permutation(len(n))
    order = order[np.argsort(-n[order], kind="stable")]
    load = np.zeros((k, 3))
    weights = sizes / sizes.sum(0)**2
    assign = np.empty(len(n), dtype=np.int64)
    for i in order:
        slot = (load @ weights[i]).argmin()
        assign[i] = slot
        load[slot] += sizes[i]
    require((load > 0).all(), "Single-class role")
    return assign[ids]


def validation(groups, y, rng):
    """Choose the closest stratified fifth, avoiding single-entity validation."""
    split = stratify(groups, y, 5, rng)
    counts = np.stack([np.bincount(split[y == c], minlength=5) for c in (0, 1)])
    loss = np.square(counts / counts.sum(1, keepdims=True) - 0.2).sum(0)
    for z in np.argsort(loss, kind="stable"):
        if len(np.unique(groups[split == z])) >= 2:
            return split == z
    raise ValueError("No validation fold with at least two groups")


def transform(x, train, cats):
    """The training partition alone determines category levels, ranks and medians."""
    matrix = np.empty(x.shape, dtype=np.float64)
    for j, field in enumerate(x):
        values = x[field].to_numpy()
        if field in cats:
            labels, counts = np.unique(values[train], return_counts=True)
            vocab = labels[np.argsort(-counts, kind="stable")]
            matrix[:, j] = pd.Index(vocab).get_indexer(values) + 1
        else:
            median = np.nanmedian(values[train])
            matrix[:, j] = np.where(np.isnan(values), median, values)
    require(np.isfinite(matrix).all(), "Invalid numeric train median")
    return matrix


def overlap(x, parts):
    """Count matching rows on both sides after train-only coding, without deleting rows."""
    a = np.array(x, order="C", dtype=np.float32, copy=True)
    require(np.isfinite(a).all(), "Nonfinite binary32 input")
    a[a == 0] = 0.
    _, ids = np.unique(a.view(f"V{a.strides[0]}").ravel(), return_inverse=True)
    return {name: [int(np.isin(ids[parts[u]], ids[parts[v]]).sum()) for u, v in ((i, j), (j, i))]
            for name, i, j in (("train_valid", 0, 1), ("train_test", 0, 2), ("valid_test", 1, 2))}


def _fold(t, j, x, y, groups, outer, check):
    rng = np.random.default_rng([SEED, list(TABLES).index(t), 1+j])
    pool, test = np.flatnonzero(outer != j), np.flatnonzero(outer == j)
    valid = validation(groups[pool], y[pool], rng)
    parts = [rng.permutation(u) for u in (pool[~valid], pool[valid], test)]
    require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y))) and
            sum(len(np.unique(groups[u])) for u in parts) == len(np.unique(groups)), "Role leakage")
    cats = TABLES[t][5]
    matrix = transform(x, parts[0], cats)
    hashes = []
    for z, rows in enumerate(parts):
        require(len(rows) >= 32 and set(y[rows]) == {0, 1}, "Invalid role")
        stream = BytesIO()
        np.savez(stream, x=np.ascontiguousarray(matrix[rows]), y=np.ascontiguousarray(y[rows]))
        blob = stream.getvalue()
        path = ARRAYS / f"{t}-{j}-{z}.npz"
        if check:
            require(path.read_bytes() == blob, "Changed role file " + path.name)
        else:
            save(path, blob)
        hashes.append(sha256(blob).hexdigest())
    p = matrix.shape[1]
    return dict(n=[len(u) for u in parts], positive=[int(y[u].sum()) for u in parts],
                groups=[len(np.unique(groups[u])) for u in parts], width=p, groups_x=list(range(p)),
                cats=[i for i, c in enumerate(x) if c in cats], fields=list(x), sha256=hashes,
                overlap32=overlap(matrix, parts),
                row_hash=[sha256(u.astype("<i8").tobytes()).hexdigest() for u in parts])


def prepare(fetch=False, check=False):
    if not check:
        ARRAYS.mkdir(parents=True, exist_ok=True)
        SOURCES.parent.mkdir(parents=True, exist_ok=True)
    meta, sources = {}, {}
    for i, t in enumerate(TABLES):
        x, y, groups, sources[t] = _source(t, fetch)
        outer = stratify(groups, y, 3, np.random.default_rng([SEED, i, 0]))
        meta[t] = [_fold(t, j, x, y, groups, outer, check) for j in range(3)]
        print(t, [v["n"] for v in meta[t]], flush=True)
    blob = encode(dict(meta=meta, sources=sources, revision=REVISION, seed=SEED))
    if check:
        require(SOURCES.read_bytes() == blob, "Changed design metadata")
    else:
        save(SOURCES, blob)
    print("Verified", len(meta), "sources,", sha256(blob).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Regenerate all roles offline and compare bytes")
    mode.add_argument("--fetch", action="store_true", help="Fetch absent pinned source files first")
    prepare(**vars(parser.parse_args()))
