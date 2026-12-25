"""Reproduce the local SBA 7(a) panel for 041. See research/temporal-sba.md."""

from array import array
from calendar import monthrange
import csv
from datetime import date
import hashlib
import math
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from urllib.request import urlopen

import numpy as np


_CACHE = Path("outputs/temporal-sba")
_BASE = "https://data.sba.gov/sites/default/files/uploaded_resources/"
_SOURCES = {
    "FOIA_7a_FY1991_FY1999_asof_260930.csv":
        "d28df8e5d78a7aedcfb03693c5d42f0f0a38557470b5c8201cafce326e5c567d",
    "FOIA_7a_FY2000_FY2009_asof_260930.csv":
        "e0122bce7e468fc1c4bb6f0a24100bfa0ead8c6065332a2b28cb01671ba5273e",
    "FOIA_7a_FY2010_FY2019_asof_260930.csv":
        "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2",
    "FOIA_7a_FY2020_Present_asof_260930.csv":
        "b56194df6da2c22c318fcfc9f8f087152bc54e2be391c4cc70316514c37ef8e6",
}
AS_OF = date(2026, 9, 30)
HORIZON = 24
PANEL_SHA256 = "6745455933805465a85816d32af32c7942ecdfd4be32de65815e12f12daa3a44"
_ARRAYS = ("X.npy", "y.npy", "month.npy", "group.npy")
_METHODS = (
    "SBA Express Program", "Preferred Lenders Program", "7a General",
    "Community Express", "Low Documentation Program", "Small Loan Advantage Initiative",
    "Certified Lenders Program", "Patriot Express Loans", "Community Advantage Initiative",
)
_SECTORS = "11 21 22 23 31 42 44 48 51 52 53 54 55 56 61 62 71 72 81 92".split()
_REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IN IL MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID NM MT UT NV WY AK CA HI OR WA",
}
_METHOD = {name: i for i, name in enumerate(_METHODS)}
_SECTOR = {name: i for i, name in enumerate(_SECTORS)}
_SECTOR.update({"32": _SECTOR["31"], "33": _SECTOR["31"],
                "45": _SECTOR["44"], "49": _SECTOR["48"]})
_REGION = {state: i for i, states in enumerate(_REGIONS.values()) for state in states.split()}
FEATURES = (
    "JobsSupported",
    *(f"method_{name}" for name in (*_METHODS, "other")),
    *(f"sector_{name}" for name in (*_SECTORS, "other")),
    *(f"region_{name}" for name in (*_REGIONS, "other")),
)


def _check_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SBA snapshot SHA-256 mismatch for {path.name}")


def _rows():
    for name, expected in _SOURCES.items():
        path = _CACHE / name
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
                part = Path(tmp) / name
                with urlopen(_BASE + name, timeout=300) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
                _check_file(part, expected)
                part.replace(path)
        else:
            _check_file(path, expected)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def _outcome(row):
    """Return (month, y) or exclude missing, contradictory or immature observations."""
    first = row["FirstDisbursementDate"]
    if not "2000-01-01" <= first <= "2022-12-31":
        return None
    start = date.fromisoformat(first)
    if not row["ApprovalDate"] or date.fromisoformat(row["ApprovalDate"]) > start:
        return None
    month = start.year * 12 + start.month - 1
    year, m = divmod(month + HORIZON, 12)
    end = date(year, m + 1, min(start.day, monthrange(year, m + 1)[1]))
    if end > AS_OF or row["LoanStatus"] in {"CANCLD", "COMMIT"}:
        return None
    charge = row["ChargeOffDate"]
    if not charge and row["LoanStatus"] == "CHGOFF":
        return None
    event = date.fromisoformat(charge) if charge else None
    if event and not start <= event <= AS_OF:
        return None
    return month, int(event is not None and event <= end)


_NONWORD = re.compile("[^A-Z0-9]+")
_ALIAS = re.compile(" (?:DBA|D B A) ")
_SUFFIX = re.compile(
    " (?:INCORPORATED|CORPORATION|LIMITED|LLC|L L C|LLP|L L P|PLLC|P L L C|INC|CORP|LTD)$"
)
_UNKNOWN = {
    "UNKNOWN", "NOTAVAILABLE", "NONE", "REDACTED", "NAMEWITHHELD", "PRIVATE",
    "EXEMPT", "UNDISCLOSED", "NOTDISCLOSED", "UNAVAILABLE", "NOTPROVIDED",
    "WITHHELD", "INFORMATIONNOTAVAILABLE",
}


def _borrower(row):
    """Approximate group key used only in memory to separate windows."""
    state = row["BorrState"].strip().upper()
    name = unicodedata.normalize("NFKD", row["BorrName"]).encode("ascii", "ignore").decode()
    name = _NONWORD.sub(" ", name.upper().replace("&", " AND ")).strip()
    name = _ALIAS.split(name, maxsplit=1)[0]
    key = _SUFFIX.sub("", name).replace(" ", "")
    if len(state) != 2 or len(key) < 3 or key in _UNKNOWN:
        return None
    return state, key


def _features(row):
    """Only these four source fields enter X. Category maps never use cohort statistics."""
    jobs = float(row["JobsSupported"])
    if not math.isfinite(jobs) or jobs < 0:
        raise ValueError("Invalid reported jobs")
    method = _METHOD.get(row["ProcessingMethod"].strip(), len(_METHODS))
    sector = _SECTOR.get(row["NaicsCode"].strip()[:2], len(_SECTORS))
    region = _REGION.get(row["ProjectState"].strip(), len(_REGIONS))
    return jobs, method, sector, region


def _build(rows):
    groups = {}
    data = array("d")
    for row in rows:
        if row["AsOfDate"] != AS_OF.isoformat() or row["Program"].strip() != "7A":
            raise ValueError("Unexpected SBA snapshot")
        outcome = _outcome(row)
        if outcome is None:
            continue
        key = _borrower(row)
        if key is None:
            continue
        group = groups.setdefault(key, len(groups) + 1)
        data.extend((*_features(row), *outcome, group))
    del groups
    packed = np.frombuffer(data, dtype=np.float64).reshape(-1, 7)
    packed = packed[np.argsort(packed[:, 4], kind="stable")]
    del data
    X = np.zeros((len(packed), len(FEATURES)), dtype="<f8")
    X[:, 0] = packed[:, 0]
    idx = np.arange(len(X))
    offset = 1
    for j, categories in enumerate((_METHODS, _SECTORS, _REGIONS), 1):
        X[idx, offset + packed[:, j].astype(int)] = 1.0
        offset += len(categories) + 1
    return X, packed[:, 5].astype("i1"), packed[:, 4].astype("<i4"), packed[:, 6].astype("<i4")


def _digest(panel):
    h = hashlib.sha256()
    for a in panel:
        h.update(f"{a.dtype.str} {a.shape}\n".encode("ascii"))
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _save(panel):
    if _digest(panel) != PANEL_SHA256:
        raise ValueError("Unexpected SBA panel SHA-256 after preprocessing")
    with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
        for name, a in zip(_ARRAYS, panel, strict=True):
            part = Path(tmp) / name
            np.save(part, a, allow_pickle=False)
            part.replace(_CACHE / name)


def load():
    """Return read-only (X, y, month, group) ordered by month of first disbursement."""
    if not all((_CACHE / name).is_file() for name in _ARRAYS):
        _CACHE.mkdir(parents=True, exist_ok=True)
        _save(_build(_rows()))
    panel = tuple(np.load(_CACHE / name, mmap_mode="r", allow_pickle=False) for name in _ARRAYS)
    if _digest(panel) != PANEL_SHA256:
        raise ValueError(f"SBA cache SHA-256 mismatch, remove the .npy files in {_CACHE}")
    return panel


if __name__ == "__main__":
    X, y, month, group = load()
    print("SBA", AS_OF, PANEL_SHA256)
    print("shape", X.shape, "events", y.sum(), "groups", group.max())
    print("year loans events")
    for year in range(2000, 2023):
        start, stop = np.searchsorted(month, [12 * year, 12 * (year + 1)])
        print(year, stop - start, y[start:stop].sum())
