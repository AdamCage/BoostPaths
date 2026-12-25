"""Reproduce the 046 SBA 504 panel and calendar. See research/early-portfolio.md."""

from calendar import monthrange
from collections import Counter
import csv
from datetime import date
import math
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np

from . import temporal_sba as sba


_CACHE = Path("outputs/early-portfolio")
_SOURCES = {
    "FOIA_504_FY1991_FY2009_asof_260930.csv":
        "8a1665d2282bc691c3eeb442f89c9ca7657e1fa8622a3efeaf49535dc3a72a08",
    "FOIA_504_FY2010_Present_asof_260930.csv":
        "1cceda0eae5398576ccd45773d0f8f77d8ea528e69db0783fcee2e7697ca548e",
}
AS_OF = date(2026, 9, 30)
HORIZON = 60
LAG = 6
PANEL_SHA256 = "1a1065baecf52d4138f0a9a1b5392ccfcb5e70ffc27948bce461f8df7faa9848"
_METHODS = (
    "504 Basic", "504 Commercial Real Estate Refinance Program", "504 Refinancing Program",
    "Accredited Lenders Program", "ALP Express", "ALP Express Debt Refi",
    "PCLP Debt Refinance", "Premier Certified Lenders Program",
)
_METHOD = {name: i for i, name in enumerate(_METHODS)}
FEATURES = (
    "JobsSupported", "DaysFromApproval",
    *(f"method_{name}" for name in (*_METHODS, "other")),
    *(f"region_{name}" for name in (*sba._REGIONS, "other")),
)
# Inclusive calendar years, interleaved by issuance across the two series.
_CALENDAR = (
    (1991, 1995, "A", "train"), (1996, 2000, "B", "train"),
    (2002, 2005, "A", "validation"), (2006, 2009, "B", "validation"),
    (2012, 2013, "A", "test"), (2014, 2014, "A", "near"), (2015, 2015, "A", "far"),
    (2016, 2017, "B", "test"), (2018, 2018, "B", "near"), (2019, 2020, "B", "far"),
)


def _rows():
    for name, expected in _SOURCES.items():
        path = _CACHE / name
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
                part = Path(tmp) / name
                with urlopen(sba._BASE + name, timeout=300) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
                sba._check_file(part, expected)
                part.replace(path)
        else:
            sba._check_file(path, expected)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def _outcome(row):
    """Five-year charge-off, including both endpoints. Maturity never depends on y."""
    first = row["FirstDisbursementDate"]
    if not "1991-01-01" <= first <= "2020-12-31":
        return None
    start = date.fromisoformat(first)
    if not row["ApprovalDate"] or date.fromisoformat(row["ApprovalDate"]) > start:
        return None
    month = 12 * start.year + start.month - 1
    if month + HORIZON + LAG >= 12 * AS_OF.year + AS_OF.month:
        return None  # Check at the start of the month after the end-of-month snapshot.
    status = row["LoanStatus"].replace(" ", "")
    charge = row["ChargeOffDate"]
    if status not in {"CHGOFF", "PIF", "EXEMPT"} or (status == "CHGOFF" and not charge):
        return None
    event = date.fromisoformat(charge) if charge else None
    if event and not start <= event <= AS_OF:
        return None
    year, m = divmod(month + HORIZON, 12)
    end = date(year, m + 1, min(start.day, monthrange(year, m + 1)[1]))
    return month, int(event is not None and event <= end)


def _features(row):
    jobs = float(row["JobsSupported"])
    if not math.isfinite(jobs) or jobs < 0:
        raise ValueError("Invalid reported jobs")
    days = (date.fromisoformat(row["FirstDisbursementDate"])
            - date.fromisoformat(row["ApprovalDate"])).days
    method = _METHOD.get(row["ProcessingMethod"].strip(), len(_METHODS))
    region = sba._REGION.get(row["ProjectState"].strip(), len(sba._REGIONS))
    return jobs, days, method, region


def _build(rows, prior_rows, counts=None):
    """Keep 504 keys in memory and exclude every matching 7(a) issuance, even before 041 filters."""
    if counts is None:
        counts = Counter()
    keys = set()
    records = []
    for row in rows:
        if row["AsOfDate"] != AS_OF.isoformat() or row["Program"].strip() != "504":
            raise ValueError("Unexpected SBA 504 snapshot")
        counts["rows"] += 1
        outcome = _outcome(row)
        if outcome is None:
            continue
        counts["eligible"] += 1
        key = sba._borrower(row)
        if key is not None:
            keys.add(key)
            records.append((key, *_features(row), *outcome))
    counts["keyed"] = len(records)
    counts["keys"] = len(keys)
    for row in prior_rows:
        if row["AsOfDate"] != AS_OF.isoformat() or row["Program"].strip() != "7A":
            raise ValueError("Unexpected SBA 7(a) snapshot")
        if "2000-01-01" <= row["FirstDisbursementDate"] <= "2022-12-31":
            keys.discard(sba._borrower(row))
    groups = {}
    data = [(*fields, groups.setdefault(key, len(groups) + 1))
            for key, *fields in records if key in keys]
    counts["excluded_rows"] = len(records) - len(data)
    counts["excluded_keys"] = counts["keys"] - len(keys)
    packed = np.asarray(data, dtype=np.float64).reshape(-1, 7)
    packed = packed[np.argsort(packed[:, 4], kind="stable")]
    X = np.zeros((len(packed), len(FEATURES)), dtype="<f8")
    X[:, :2] = packed[:, :2]
    idx = np.arange(len(X))
    X[idx, 2 + packed[:, 2].astype(int)] = 1.0
    X[idx, 3 + len(_METHODS) + packed[:, 3].astype(int)] = 1.0
    return X, packed[:, 5].astype("i1"), packed[:, 4].astype("<i4"), packed[:, 6].astype("<i4")


def load():
    """Return read-only (X, y, month, group) ordered stably by month of disbursement."""
    if not all((_CACHE / name).is_file() for name in sba._ARRAYS):
        _CACHE.mkdir(parents=True, exist_ok=True)
        sba._CACHE.mkdir(parents=True, exist_ok=True)
        panel = _build(_rows(), sba._rows())
        if sba._digest(panel) != PANEL_SHA256:
            raise ValueError("Unexpected SBA 504 panel SHA-256 after preprocessing")
        with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
            for name, a in zip(sba._ARRAYS, panel, strict=True):
                part = Path(tmp) / name
                np.save(part, a, allow_pickle=False)
                part.replace(_CACHE / name)
    panel = tuple(np.load(_CACHE / name, mmap_mode="r", allow_pickle=False) for name in sba._ARRAYS)
    if sba._digest(panel) != PANEL_SHA256:
        raise ValueError(f"SBA 504 cache SHA-256 mismatch, remove the .npy files in {_CACHE}")
    return panel


def _split(month, group):
    """Use only the first scheduled block per borrower across both series."""
    blocks = {"A": {}, "B": {}}
    seen = np.zeros(group.max(initial=0) + 1, dtype=bool)
    starts = {(series, role): first * 12 for first, _, series, role in _CALENDAR}
    next_role = {"train": "validation", "validation": "test"}
    for first, last, series, role in _CALENDAR:
        # Apply the registered maturity requirement before assigning keys. This
        # drops Jul-Dec 2000 from B training ahead of validation in Jan 2006.
        deadline = (starts[series, next_role[role]] if role in next_role
                    else 12 * AS_OF.year + AS_OF.month)
        stop = min(12 * (last + 1), deadline - HORIZON - LAG)
        idx = np.flatnonzero((month >= 12 * first) & (month < stop))
        idx = idx[~seen[group[idx]]]
        seen[group[idx]] = True
        blocks[series][role] = idx
    splits = {}
    for series, seed in (("A", 4601), ("B", 4602)):
        rng = np.random.Generator(np.random.PCG64(seed))
        window = blocks[series]
        train = window["train"]
        keys = rng.permutation(np.unique(group[train]))
        held = np.isin(group[train], keys[:len(keys) // 5])
        parts = {"train": train[~held], "within": train[held]}
        val = window["validation"]
        keys = rng.permutation(np.unique(group[val]))
        for role, chunk in zip(("tune", "cal", "validation"), np.array_split(keys, 3), strict=True):
            parts[role] = val[np.isin(group[val], chunk)]
        for role in ("test", "near", "far"):
            parts[role] = window[role]
        splits[series] = parts
    return splits


def indices():
    """Row indices in load(), keyed by series A/B and eight disjoint roles."""
    _, _, month, group = load()
    return _split(month, group)


if __name__ == "__main__":
    X, y, month, group = load()
    print("SBA 504", AS_OF, PANEL_SHA256)
    print("shape", X.shape, "events", y.sum(), "groups", group.max())
    print("series role loans groups events minimum")
    for name, window in indices().items():
        for role, idx in window.items():
            print(name, role, len(idx), len(np.unique(group[idx])), y[idx].sum(),
                  50 if role == "train" else 20)
