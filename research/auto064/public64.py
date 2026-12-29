"""Reproduce the 064 open data panel from pinned public CSV files. No fitting."""

import argparse
import csv
import io
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "auto064" / "public"
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from public_sources import SOURCES

from boostpaths.development_registry import blocked_families, read

MISSING = {"", "NA", "NA_NA", "NaN", "?"}


def _bytes(spec):
    dest = CACHE / (spec.pointer.split("/")[1] + ".csv")
    if dest.exists():
        raw = dest.read_bytes()
        if sha256(raw).hexdigest() != spec.sha256:
            raise ValueError(f"{spec.name}: unexpected cache digest")
        return raw
    with urlopen(spec.url, timeout=60) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != spec.sha256:
        raise ValueError(f"{spec.name}: unexpected source digest")
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(dest)
    return raw


def _read(spec, raw):
    lines = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(lines)
    fields = [*spec.numeric.split(), *spec.categories, spec.label]
    if (
        len(set(header)) != len(header)
        or len(set(fields)) != len(fields)
        or {"rownames", "id"}.intersection(fields)
        or not set(fields).issubset(header)
    ):
        raise ValueError(f"{spec.name}: invalid column list")
    positions = [header.index(f) for f in fields]
    ids, clean, initial, eligible = set(), [], 0, 0
    for row in lines:
        initial += 1
        if len(row) != len(header):
            raise ValueError(f"{spec.name}: malformed record")
        if "id" in header:
            unit = row[header.index("id")]
            if unit in MISSING or unit in ids:
                raise ValueError(f"{spec.name}: missing or repeated subject")
            ids.add(unit)
        if spec.name == "k401ksubs" and row[header.index("e401k")] != "1":
            continue
        eligible += 1
        values = [row[i].strip() for i in positions]
        if not MISSING.intersection(values):
            clean.append(values)
    if initial != spec.rows or not clean:
        raise ValueError(f"{spec.name}: unexpected sample size")
    return np.asarray(clean, dtype=object), eligible


def _encode(spec, matrix):
    numeric = len(spec.numeric.split())
    blocks = [matrix[:, :numeric].astype(np.float64)]
    for j, levels in enumerate(spec.categories.values(), numeric):
        codes = matrix[:, j, None] == np.array(levels, dtype=object)
        if not np.all(codes.sum(axis=1) == 1):
            raise ValueError(f"{spec.name}: unknown category")
        blocks.append(codes[:, 1:] if len(levels) == 2 else codes)
    x = np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)
    if set(matrix[:, -1]) != set(spec.classes) or not np.isfinite(x).all():
        raise ValueError(f"{spec.name}: invalid target or predictor")
    y = (matrix[:, -1] == spec.classes[1]).astype(np.int64)
    # A perfect one-variable threshold, including a binary copy or its reverse.
    for pos in (0, 1):
        if (x[y == pos].max(axis=0) < x[y != pos].min(axis=0)).any():
            raise ValueError(f"{spec.name}: exact one-feature separation")
    return x, y


def _representatives(x, index):
    """One uniformly drawn representative per feature vector, blind to the label."""
    order = np.random.default_rng([640413, index, 0]).permutation(len(x))
    _, first, groups, sizes = np.unique(
        x[order], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    keep = np.sort(order[first])
    if len(keep) > 3000:
        rng = np.random.default_rng([640413, index, 1])
        keep = np.sort(rng.choice(keep, 3000, replace=False))
    membership = np.empty(len(x), np.int64)
    membership[order] = groups.ravel()
    return keep, membership, sizes


def _prepare(spec, raw):
    clean, eligible = _read(spec, raw)
    x, y = _encode(spec, clean)
    keep, groups, sizes = _representatives(x, spec.index)
    positives = np.bincount(groups, weights=y)
    conflicts = (positives > 0) & (positives < sizes)
    x, y = x[keep], y[keep]
    passed = (
        len(x) >= 328
        and 2 <= x.shape[1] <= 64
        and np.bincount(y, minlength=2).min() >= 10
    )
    digest = sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest()
    info = (
        eligible,
        len(clean),
        len(sizes),
        int(conflicts.sum()),
        len(y),
        x.shape[1],
        int(y.sum()),
        digest,
    )
    return (spec.name, x, y), info, bool(passed)


def _load(include_excluded):
    registry = read()
    existing = json.loads(
        (HERE.parent / "maxbias" / "novel_sources.json").read_text(encoding="utf-8")
    )
    seen = {
        v.casefold()
        for rec in existing
        for v in (
            rec["task"],
            rec["title"],
            rec["sha256"],
            rec["stats"]["prepared_sha256"],
        )
    }
    if set(EXPECTED) != {source.name for source in SOURCES}:
        raise ValueError("Incomplete source manifest")
    for spec in SOURCES:
        if not include_excluded and spec.name in EXCLUDED:
            continue
        triple, info, passed = _prepare(spec, _bytes(spec))
        if info != EXPECTED[spec.name] or passed == (spec.name in EXCLUDED):
            raise ValueError(f"{spec.name}: audit result or eligibility changed")
        keys = [spec.pointer, spec.name, spec.url, spec.sha256, info[-1]]
        if spec.name == "caravan":
            keys.append("uci-125")
        aliases = {key.casefold() for key in keys}
        if seen.intersection(aliases) or blocked_families(registry, *keys):
            raise ValueError(f"{spec.name}: public development overlap")
        seen.update(aliases)
        yield triple, info, passed


def panels():
    """Return a stable list of (name, float64 X, int64 y). No splits or models."""
    return [triple for triple, _, _ in _load(False)]


# Eligible, complete, unique profiles, conflicting profiles, n, p, positives, X+y.
EXCLUDED = {"helprct"}
EXPECTED = {
    "swisslabor": (
        872,
        872,
        872,
        0,
        872,
        6,
        401,
        "61a6e1bf42a96c8559016a01aa60b09effe5b2c236461fc5f9918f1e2830d578",
    ),
    "hmda": (
        2380,
        2380,
        2377,
        0,
        2377,
        20,
        282,
        "496b90aa205f0048bd739da1a2901ff0813981034fdb089a94fa1e64b94aafbd",
    ),
    "psid1976": (
        753,
        753,
        753,
        0,
        753,
        10,
        428,
        "8bdd31c368d526a16461de755ceba4acec1c7f38cac6c55ccb5b2f1a0588db1c",
    ),
    "healthinsurance": (
        8802,
        8802,
        7074,
        317,
        3000,
        21,
        2363,
        "e25f467b2e502b917e08bdd0dfe088fc093e7b1bb2c29ab39628da6ec4650497",
    ),
    "smokeban": (
        10000,
        10000,
        1947,
        806,
        1947,
        10,
        460,
        "022fa2ddeb3b8bb9a2e2f5dce272cd0570b6581b4a893b35d64959a2fbe6c623",
    ),
    "college": (
        777,
        777,
        777,
        0,
        777,
        17,
        565,
        "db5fa6b46e7b699b9bd164a6ad2891d1f25cf3b27ee16802938c2357dd1ad365",
    ),
    "smoking": (
        1691,
        1691,
        1663,
        7,
        1663,
        47,
        418,
        "db5357a7cda97df11e47fb010064ae8f44bfc1c8012a931d23236c5960daf676",
    ),
    "helprct": (
        453,
        205,
        205,
        0,
        205,
        24,
        65,
        "59ebf0c1b7dbe621c60d5624ec43bf2c8a8ddc1f438ab9f5366afedff57381c6",
    ),
    "indo_rct": (
        602,
        601,
        576,
        5,
        576,
        29,
        76,
        "2c637462d9abd70278a284f6ae20ed0d7b2c29e72788532154ec0d0fc283cc69",
    ),
    "k401ksubs": (
        3637,
        3637,
        3636,
        1,
        3000,
        5,
        2120,
        "59429f1747181a2c0c5d00700174a4f2dd90ffbc6e3ada33acf4fb37cad3fc69",
    ),
    "benefits": (
        4877,
        4877,
        4874,
        2,
        3000,
        16,
        2060,
        "8ad9e42797b15819e7928ab7521ced3996676a0e448b749f27a823c670c37455",
    ),
    "wells": (
        3020,
        3020,
        3020,
        0,
        3000,
        4,
        1727,
        "cdbe51549dc6b0d79fa378c27f3be4da561bb1befbdf307712a35ec5168f6f94",
    ),
    "caravan": (
        5822,
        5822,
        1683,
        249,
        1683,
        41,
        92,
        "3cdd6d76d9e473253b6185fe97b7c5f28d9ee406fa1ef3f4d664beb549d31d0b",
    ),
    "datacar": (
        67856,
        67856,
        45220,
        2128,
        3000,
        31,
        209,
        "96fa6b5fcfa7fa9442ebfef686c49bd6b094d605dca6d8e8f77ddab73b6b1c7d",
    ),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Include rejected CSVs")
    args = parser.parse_args()
    for (name, _, _), metadata, passed in _load(args.audit):
        print(name, "include" if passed else "exclude", *metadata)
