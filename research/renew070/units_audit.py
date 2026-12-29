"""Audit 070 profiles in memory. Uses local caches only. No estimator is trained."""

import hashlib
import itertools
import os
import sys
from pathlib import Path
from unittest.mock import patch

import units_groups as config

sys.dont_write_bytecode = True
os.environ["NUMBA_DISABLE_JIT"] = "1"
for module in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[module + "_NUM_THREADS"] = "1"
HERE = config.HERE
NETWORK = {
    "socket.connect",
    "socket.sendto",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "urllib.Request",
    "http.client.connect",
}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC | os.O_CREAT


def offline(event, args):
    if event in NETWORK:
        raise RuntimeError("Network disabled. Provide the original local study caches.")
    if event == "open":
        path, _, flags = args
        if isinstance(path, (str, bytes, Path)):
            name = Path(os.fsdecode(path))
            if flags & WRITE_FLAGS and not (
                name.parent.resolve() == HERE
                and name.name.startswith("units")
                and name.suffix == ".csv"
            ):
                raise PermissionError("Cache writes disabled for the source audit.")
            if name.name.endswith(
                (
                    "_curve.csv.gz",
                    "_tasks.csv",
                    "_effects.csv",
                    "_selection.csv",
                    "_costs.csv",
                )
            ):
                raise PermissionError("Model estimates excluded from source audit.")
    if event in {"os.remove", "os.rename", "os.rmdir"}:
        raise PermissionError("No cache mutations allowed.")


sys.addaudithook(offline)
sys.path.insert(0, str(config.RESEARCH / "policy069"))
import data69
import numpy as np
from scipy.stats import rankdata

COORD = {
    "nyc": {"nycrane": [(1, 0)], "nyhousing": [(1, 0)], "squirrels": [(0, 1)]},
    "colorado": {"codam": [(2, 1)], "cosnap": [(0, 1)]},
    "edmonton": {"edgarage": [(3, 2)], "edwork": [(1, 0)], "edfruit": [(3, 2)]},
    "winnipeg": {
        "winnipeg": [(1, 2)],
        "winwalk": [(0, 1)],
        "wincycle": [(1, 2), (3, 4)],
    },
}


def signatures(x):
    """Row identity and a necessary rank signature under arbitrary row/column permutations."""
    clean = x.astype("<f8", order="C", copy=True)
    clean[clean == 0] = 0
    assert np.isfinite(clean).all()
    rows = [hashlib.sha256(row.tobytes()).digest() for row in clean]
    # Two times the midrank is integer even with ties. Sorting each row is
    # invariant under column relabeling, but is not a proof of equivalence.
    r = np.sort(2 * rankdata(clean, method="average", axis=0), axis=1).astype("<i4")
    ranks = [hashlib.sha256(row.tobytes()).digest() for row in r]

    def digest(values):
        return hashlib.sha256(
            np.array(x.shape, dtype="<i8").tobytes() + b"".join(sorted(values))
        ).hexdigest()

    return set(rows), {
        "unique_x": len(set(rows)),
        "x_sha256": hashlib.sha256(clean.tobytes()).hexdigest(),
        "rows_sha256": digest(rows),
        "rank_sha256": digest(ranks),
    }


def test_signatures():
    x = np.array([[0, 1, 1], [0.0, 2, 1], [1, 1, 2], [0, 2, 1], [0, 0, 0]], dtype=float)
    y = x[::-1].copy()
    y[0, 0] = -0.0
    a, b = signatures(x), signatures(y)
    assert a[0] == b[0] and len(a[0]) == 4
    assert a[1]["rows_sha256"] == b[1]["rows_sha256"]
    assert a[1]["x_sha256"] != b[1]["x_sha256"]
    assert a[1]["rank_sha256"] == signatures(np.exp(y[:, ::-1]))[1]["rank_sha256"]
    y[0, 0] = 10
    assert len(a[0] & signatures(y)[0]) == 3


def locations(task, x):
    for slots in COORD.values():
        if task in slots:
            points = []
            for lon, lat in slots[task]:
                view = x[:, [lon, lat]]
                assert (
                    (-135 < view[:, 0])
                    & (view[:, 0] < -65)
                    & (25 < view[:, 1])
                    & (view[:, 1] < 65)
                ).all()
                points.extend(tuple(r) for r in view)
            return set(points)
    return set()


def workbook(blob):
    """Extract one known member from a checksum-verified archive entirely in memory."""
    import ctypes as c
    import ctypes.util

    library = (
        str(Path(os.environ["SystemRoot"]) / "System32" / "archiveint.dll")
        if os.name == "nt"
        else ctypes.util.find_library("archive")
    )
    if not library:
        raise OSError("libarchive with RAR support required")
    lib = c.CDLL(library)
    ptr = c.c_void_p

    def function(name, result, *args):
        f = getattr(lib, "archive_" + name)
        f.argtypes = args
        f.restype = result
        return f

    reader = function("read_new", ptr)()
    if not reader:
        raise MemoryError("Cannot create archive reader")
    try:
        enable = function("read_support_format_all", c.c_int, ptr)
        start = function("read_open_memory", c.c_int, ptr, c.c_char_p, c.c_size_t)
        advance = function("read_next_header", c.c_int, ptr, c.POINTER(ptr))
        filename = function("entry_pathname", c.c_char_p, ptr)
        read = function("read_data", c.c_ssize_t, ptr, ptr, c.c_size_t)
        if enable(reader) < 0 or start(reader, blob, len(blob)) < 0:
            raise ValueError("Invalid archive")
        entry = ptr()
        while advance(reader, c.byref(entry)) == 0:
            if filename(entry) != b"Dresses_Attribute_Sales/Attribute DataSet.xlsx":
                continue
            result = bytearray()
            block = c.create_string_buffer(65536)
            while len(result) < 32 * 1024 * 1024:
                size = read(reader, block, len(block))
                if size < 0:
                    raise ValueError("Invalid workbook")
                if size == 0:
                    return result
                result.extend(block.raw[:size])
            raise ValueError("Unexpected workbook size")
        raise ValueError("Missing workbook")
    finally:
        function("read_free", c.c_int, ptr)(reader)


def dresses(archive):
    """Same workbook and fields as in bench68, with no writes to the cache."""
    import io
    import xml.etree.ElementTree as ET
    from zipfile import ZipFile

    import pandas as pd

    data = workbook(archive.read("Dresses_Attribute_Sales.rar"))
    with ZipFile(io.BytesIO(data)) as book:
        strings = [
            "".join(row.itertext())
            for row in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        values = []
        for row in sheet.findall(".//{*}row"):
            record = [None] * 14
            for cell in row.findall("{*}c"):
                v = cell.findtext("{*}v")
                if v is not None:
                    record[ord(cell.attrib["r"][0]) - ord("A")] = (
                        strings[int(v)] if cell.get("t") == "s" else v
                    )
            if any(record):
                values.append(record)
    return pd.DataFrame(values[1:], columns=values[0])


def build():
    # academic68 needs only the list of pre-065 task names. Supply it from
    # the inventories to avoid opening the older table of performance estimates.
    import academic68
    import bench68

    original = academic68._csv
    outer, pilot = config.inventory()
    before = [
        {"task": r["task"]}
        for r in pilot + outer
        if r.get("panel", "pilot") in ("pilot", "late64")
    ]
    assert len(before) == 93

    def metadata_only(file):
        return before if file.name == "known_tasks.csv" else original(file)

    with (
        patch.object(academic68, "_csv", metadata_only),
        patch.object(bench68, "dresses", dresses),
    ):
        return _build()


def _build():
    test_signatures()
    outer, pilot = config.inventory()
    index = {r["task"]: r for r in outer + pilot}
    groups = config.assignments()
    meta = {}
    profiles = {}
    coordinates = {}
    loaders = (data69.tables(), data69.data66.tables("pilot"))
    for pos, source in enumerate(loaders):
        for panel, task, x, y in source:
            r = index[task]
            digest = hashlib.sha256(
                x.astype("<f8").tobytes() + y.astype("i1").tobytes()
            ).hexdigest()
            assert digest == r["sha256"] and x.shape == (int(r["n"]), int(r["p"])), task
            assert task not in meta and (
                (pos == 0 and panel == r["panel"]) or (pos == 1 and "panel" not in r)
            )
            points = locations(task, x)
            if points:
                coordinates[task] = points
            profiles[task], values = signatures(x)
            meta[task] = dict(
                task=task,
                panel=r.get("panel", "pilot"),
                group=groups[task][0],
                n=len(x),
                p=x.shape[1],
                sha256=digest,
                **values,
            )
        print("Verified", len(meta), "matrices", flush=True)
    assert len(meta) == len(index) == 165 and set(meta) == set(index)
    pairs = []
    for a, b in itertools.combinations(index, 2):
        l, r = meta[a], meta[b]
        if l["p"] != r["p"]:
            continue
        overlap = len(profiles[a] & profiles[b])
        scope = (
            "pilot"
            if l["panel"] == "pilot"
            else ("cross" if r["panel"] == "pilot" else "transfer")
        )
        pairs.append(
            {
                "task_a": a,
                "task_b": b,
                "scope": scope,
                "p": l["p"],
                "shared_x": overlap,
                "same_set": int(profiles[a] == profiles[b]),
                "same_rows": int(l["rows_sha256"] == r["rows_sha256"]),
                "same_ranks": int(l["rank_sha256"] == r["rank_sha256"]),
            }
        )
    sites = []
    for area, slots in COORD.items():
        for a, b in itertools.combinations(slots, 2):
            left, right = coordinates[a], coordinates[b]
            sites.append(
                {
                    "area": area,
                    "task_a": a,
                    "task_b": b,
                    "sites_a": len(left),
                    "sites_b": len(right),
                    "shared": len(left & right),
                }
            )
    return {
        "units_matrices.csv": [meta[k] for k in index],
        "units_pairs.csv": pairs,
        "units_sites.csv": sites,
    }


if __name__ == "__main__":
    for name, rows in build().items():
        config.write(name, rows)
        print(name, len(rows))
