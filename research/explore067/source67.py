"""Audit reserve sources before any model comparison. Only ACS is downloadable here."""

import argparse
import csv
import io
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "outputs/explore067/source"
STATS = HERE / "source_stats.csv"
SOURCE = (
    "https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_hoh.zip"
)
TASKS = ("nbi24", "cfpb16", "rays", "nests", "laptop23")
BANNED = ("rights_unconfirmed", "protocol_exclusion", "auth_required", "auth_required")
STREAM = 670117
FIELDS = [
    "task",
    "raw",
    "eligible",
    "complete",
    "unique",
    "conflicts",
    "n",
    "p",
    "ones",
    "sensitive",
    "high",
    "separation_before",
    "separation_after",
    "status",
    "sha256",
]


def _previous():
    """Only public source registries, no model results."""
    directory = HERE.parent
    files = [
        directory / "development-registry.csv",
        directory / "maxbias/novel_sources.json",
        directory / "auto064/public_sources.py",
    ]
    for stem in (
        "auto064/further",
        "auto064/third",
        "decision065/panel",
        "signal066/panel",
    ):
        files.extend(
            directory / f"{stem}_{suffix}.csv" for suffix in ("sources", "stats")
        )
    values = set()
    for path in files:
        values.update(
            re.findall("[0-9a-f]{64}", path.read_text(encoding="utf-8").lower())
        )
    return values


def _fetch(row):
    if row["url"] != SOURCE or row["task"] != "laptop23" or row["status"] != "screen":
        raise ValueError("Unapproved data request")
    file = CACHE / "laptop23.zip"
    size = int(row["bytes"])
    if file.exists():
        archive = file.read_bytes()
    else:
        with urlopen(SOURCE, timeout=90) as src:
            archive = src.read(size + 1)
    if len(archive) != size or sha256(archive).hexdigest() != row["sha256"]:
        raise ValueError("ACS file differs from the frozen source")
    if not file.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(archive)
        Path(tmp.name).replace(file)
    return archive


def _acs(archive):
    numeric = ["NP", "RMSP", "BDSP", "HINCP", "VEH"]
    factors = ["BLD", "TEN"]
    cols = ["SERIALNO", "TYPEHUGQ", "FLAPTOPP", "LAPTOP", *numeric, *factors]
    with ZipFile(io.BytesIO(archive)) as zipped:
        if zipped.testzip() is not None or zipped.namelist().count("psam_h39.csv") != 1:
            raise ValueError("Incorrect ACS archive")
        with zipped.open("psam_h39.csv") as data:
            frame = pd.read_csv(data, usecols=cols, dtype="string")
    raw = len(frame)
    key = frame.pop("SERIALNO").str.strip()
    valid = key.notna() & key.ne("") & ~key.duplicated(keep=False)
    del key
    valid &= frame.pop("TYPEHUGQ").eq("1") & frame.pop("FLAPTOPP").eq("0")
    valid &= pd.to_numeric(frame["NP"]).gt(0)
    frame = frame.loc[valid]
    eligible = len(frame)
    frame = frame.dropna().copy()
    if not frame["LAPTOP"].isin(["1", "2"]).all():
        raise ValueError("Unexpected LAPTOP code")
    y = frame.pop("LAPTOP").eq("1").to_numpy(dtype=np.int64)
    arrays = [frame[numeric].to_numpy(dtype=np.float64)]
    for key in factors:
        for value in sorted(frame[key].unique()):
            arrays.append(frame[key].eq(value).to_numpy(dtype=np.float64))
    x = np.column_stack(arrays)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return raw, eligible, np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0]), y


def _separation(x, y):
    if np.unique(y).size < 2:
        return True
    a, b = x[y == 0], x[y == 1]
    return bool(np.any((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))))


def _digest(x, y):
    return sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest()


def _screen(i, x, y):
    n, p = x.shape
    if not n or not p:
        raise ValueError("No complete profiles")
    before = _separation(x, y)
    perm = np.random.default_rng([STREAM, i, 0]).permutation(n)
    x[x == 0] = 0.0
    _, first, groups, sizes = np.unique(
        x[perm], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ones = np.bincount(groups.ravel(), weights=y[perm])
    keep = np.sort(perm[first])
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([STREAM, i, 1]).choice(keep, 3000, replace=False)
        )
    x, y = x[keep], y[keep]
    after = _separation(x, y)
    minority = min(int(y.sum()), len(y) - int(y.sum()))
    exclusions = [
        name
        for name, flag in (
            ("separation", before or after),
            ("size", len(y) < 256),
            ("columns", not 2 <= p <= 600),
            ("compression", len(first) * 5 < n),
            ("minority", minority < 20 or 20 * minority < len(y)),
        )
        if flag
    ]
    row = {
        "complete": n,
        "unique": len(first),
        "conflicts": int(((ones > 0) & (ones < sizes)).sum()),
        "n": len(y),
        "p": p,
        "ones": int(y.sum()),
        "sensitive": int(5 * len(first) < 4 * n),
        "high": int(p > 64),
        "separation_before": int(before),
        "separation_after": int(after),
        "status": "+".join(exclusions) or "include",
        "sha256": _digest(x, y),
    }
    return row, x, y


def _audit():
    with (HERE / "source_links.csv").open("r", encoding="utf8", newline="") as stream:
        links = list(csv.DictReader(stream))
    if (
        tuple(r["task"] for r in links) != TASKS
        or tuple(r["status"] for r in links[:-1]) != BANNED
    ):
        raise ValueError("Panel order or exclusion changed")
    prior = _previous()
    tables = []
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for i, rec in enumerate(links, 1):
        name = rec["task"]
        if rec["status"] != "screen":
            writer.writerow({"task": name, "status": rec["status"]})
            continue
        raw, eligible, x, y = _acs(_fetch(rec))
        row, x, y = _screen(i, x, y)
        if rec["sha256"] in prior or row["sha256"] in prior:
            row["status"] = "duplicate"
        writer.writerow(dict(task=name, raw=raw, eligible=eligible, **row))
        if row["status"] == "include":
            tables.append((name, x, y))
    return tables, output.getvalue()


def panels():
    """Return checked reserve matrices only. Never fetch the four excluded sources."""
    tables, audit = _audit()
    if STATS.read_text(encoding="utf8") != audit:
        raise ValueError("Reserve manifest does not match reconstructed data")
    return tables


def verify():
    """Cross-check against csv, explicit category codes and profile dictionaries."""
    tables = panels()
    if [name for name, _, _ in tables] != ["laptop23"]:
        raise ValueError("Unexpected reserve panel")
    _, x, y = tables[0]
    assert x.dtype == np.float64 and x.flags.c_contiguous
    assert y.dtype == np.int64 and y.flags.c_contiguous
    with ZipFile(CACHE / "laptop23.zip") as src, src.open("psam_h39.csv") as data:
        reader = csv.reader(io.TextIOWrapper(data, encoding="utf-8-sig"))
        header = next(reader)
        use = [
            "SERIALNO",
            "TYPEHUGQ",
            "NP",
            "FLAPTOPP",
            "LAPTOP",
            "RMSP",
            "BDSP",
            "HINCP",
            "VEH",
            "BLD",
            "TEN",
        ]
        order = [header.index(c) for c in use]
        seen = set()
        records = []
        labels = []
        inactive = allocated = 0
        for line in reader:
            (
                serial,
                unit,
                n,
                fill,
                target,
                rooms,
                beds,
                income,
                cars,
                building,
                tenure,
            ) = (line[i].strip() for i in order)
            assert serial and serial not in seen
            seen.add(serial)
            if unit != "1" or int(n) == 0:
                inactive += 1
                continue
            if fill != "0":
                assert fill == "1"
                allocated += 1
                continue
            assert (
                target in {"1", "2"}
                and 1 <= int(building) <= 10
                and 1 <= int(tenure) <= 4
            )
            row = (
                int(n),
                int(rooms),
                int(beds),
                int(income),
                int(cars),
                *(int(building) == k for k in range(1, 11)),
                *(int(tenure) == k for k in range(1, 5)),
            )
            records.append(row)
            labels.append(2 - int(target))
    assert (len(seen), inactive, allocated, len(records)) == (58710, 8068, 816, 49826)
    choices = {}
    for j in np.random.default_rng([670117, 5, 0]).permutation(len(records)):
        choices.setdefault(records[j], j)
    assert len(choices) == 45346
    assert sum(labels[choices[v]] != labels[j] for j, v in enumerate(records)) >= 1062
    assert (
        len({v for j, v in enumerate(records) if labels[choices[v]] != labels[j]})
        == 1062
    )
    keep = np.sort(
        np.random.default_rng([670117, 5, 1]).choice(
            sorted(choices.values()), 3000, replace=False
        )
    )
    np.testing.assert_array_equal(x, [records[i] for i in keep])
    np.testing.assert_array_equal(y, [labels[i] for i in keep])
    for features, response in ((records, labels), (x, y)):
        subset = np.asarray(features)
        for col in subset.T:
            left = col[np.asarray(response) == 0]
            right = col[np.asarray(response) == 1]
            assert min(left) <= max(right) and min(right) <= max(left)
    assert len(set(map(tuple, x))) == 3000 and 0.05 <= y.mean() <= 0.95
    print("laptop23", x.shape, int(y.sum()), _digest(x, y))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser()
    cli.add_argument("--init", action="store_true", help="Create a new manifest once")
    if cli.parse_args().init:
        _, summary = _audit()
        with STATS.open("x", encoding="utf8", newline="") as target:
            target.write(summary)
    verify()
