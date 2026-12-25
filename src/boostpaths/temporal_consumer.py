"""Dated Prosper loans for 041. Only local, checksum-verified caches store row data."""
import csv
from calendar import monthrange
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np


URL = "https://s3.amazonaws.com/udacity-hosted-downloads/ud651/prosperLoanData.csv"
SHA256 = "71c1c1931f65bc4d2e3a8f3603d865e074e327b2271590f3a06829197b9cce0f"
PANEL_SHA256 = "0c4da3caef3427e4fe3ba098b248f8c743de8ac55e055882840412469366fb38"
_CACHE = Path("outputs/consumer")
_FILE = "prosperLoanData.csv"
_SIZE = 86_471_101
_SNAPSHOT = 2014*12 + 2  # March 2014, partial month
HORIZON = 12

# These are the only fields that can enter X. "Current" refers to the credit
# bureau snapshot taken before origination, never the performance of this loan.
_NUMERIC = (
    "LoanOriginalAmount", "BorrowerRate", "CreditScoreRangeLower", "StatedMonthlyIncome",
    "CurrentCreditLines", "OpenCreditLines", "TotalCreditLinespast7years",
    "OpenRevolvingAccounts", "OpenRevolvingMonthlyPayment", "InquiriesLast6Months",
    "TotalInquiries", "CurrentDelinquencies", "AmountDelinquent", "DelinquenciesLast7Years",
    "PublicRecordsLast10Years", "RevolvingCreditBalance", "BankcardUtilization",
    "AvailableBankcardCredit",
)
_FLAGS = ("IsBorrowerHomeowner", "IncomeVerifiable")
FEATURES = _NUMERIC + _FLAGS
_METADATA = (
    "LoanKey", "MemberKey", "LoanOriginationDate", "Term", "ListingCreationDate",
    "DateCreditPulled", "LoanMonthsSinceOrigination", "LoanStatus", "ClosedDate",
)
_ADVERSE = {"Chargedoff", "Defaulted"}
_OPEN = {
    "Current", "FinalPaymentInProgress", "Past Due (1-15 days)", "Past Due (16-30 days)",
    "Past Due (31-60 days)", "Past Due (61-90 days)", "Past Due (91-120 days)",
    "Past Due (>120 days)",
}


def _month(d):
    return 12*d.year + d.month - 1


def _features(row):
    values = []
    for key in _NUMERIC:
        value = row[key]
        if not value:
            values.append(-1.)
        else:
            x = float(value)
            if x < 0 or not np.isfinite(x):
                raise ValueError(f"Bad Prosper measurement: {key}")
            values.append(x)
    for key in _FLAGS:
        if row[key] not in ("True", "False"):
            raise ValueError(f"Bad Prosper flag: {key}")
        values.append(float(row[key] == "True"))
    return values


def _label(row, issued):
    """Adverse closure through the first anniversary, inclusive."""
    origin = _month(issued)
    if origin + HORIZON >= _SNAPSHOT:
        raise ValueError("Incomplete follow-up")
    if origin + int(row["LoanMonthsSinceOrigination"]) != _SNAPSHOT:
        raise ValueError("Unexpected snapshot month")
    status, closed = row["LoanStatus"], row["ClosedDate"]
    if status in _OPEN:
        if closed:
            raise ValueError("Open loan with a closing date")
        return 0
    if status not in _ADVERSE | {"Completed"} or not closed:
        raise ValueError("Unknown status or missing closing date")
    end = date.fromisoformat(closed[:10])
    if end < issued or _month(end) > _SNAPSHOT:
        raise ValueError("Closing date outside observation window")
    last_day = monthrange(issued.year+1, issued.month)[1]
    anniversary = issued.replace(year=issued.year+1, day=min(issued.day, last_day))
    return int(status in _ADVERSE and end <= anniversary)


def _prepare(stream):
    reader = csv.DictReader(stream)
    keys = _METADATA + FEATURES
    if not reader.fieldnames or any(reader.fieldnames.count(k) != 1 for k in keys):
        raise ValueError("Bad Prosper schema")
    seen, loans = {}, []
    for row in reader:
        if None in row or not row["LoanKey"] or not row["MemberKey"]:
            raise ValueError("Bad Prosper row or missing key")
        signature = tuple(row[k] for k in keys)
        if None in signature:
            raise ValueError("Truncated Prosper row")
        if row["LoanKey"] in seen:
            if signature != seen[row["LoanKey"]]:
                raise ValueError("Conflicting records for a Prosper loan")
            continue
        seen[row["LoanKey"]] = signature
        issued = date.fromisoformat(row["LoanOriginationDate"][:10])
        if (not date(2007, 4, 1) <= issued < date(2013, 1, 1)
                or row["Term"] != "36" or row["LoanStatus"] == "Cancelled"):
            continue
        if any(not 1 <= (issued - date.fromisoformat(row[k][:10])).days <= 90
               for k in ("ListingCreationDate", "DateCreditPulled")):
            continue
        loans.append((issued, row["MemberKey"], _features(row), _label(row, issued)))
    if not loans:
        raise ValueError("Empty Prosper cohort")
    # Stable ties preserve input order. Assign group codes at first appearance.
    loans.sort(key=lambda t: t[0])
    ids = {}
    X = np.asarray([t[2] for t in loans], dtype="<f8")
    y = np.asarray([t[3] for t in loans], dtype=np.int8)
    month = np.asarray([_month(t[0]) for t in loans], dtype="<i4")
    group = np.asarray([ids.setdefault(t[1], len(ids)) for t in loans], dtype="<i4")
    return X, y, month, group


def _raw_file():
    path = _CACHE / _FILE
    if not path.is_file():
        _CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=_CACHE) as tmp:
            pending = Path(tmp) / _FILE
            with urlopen(URL, timeout=180) as response:
                data = response.read(_SIZE + 1)
            if len(data) != _SIZE or sha256(data).hexdigest() != SHA256:
                raise ValueError("Unexpected Prosper download")
            pending.write_bytes(data)
            if not path.exists():
                pending.replace(path)
    if path.stat().st_size != _SIZE or sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Prosper CSV checksum mismatch")
    return path


def _digest(arrays):
    digest = sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def _checked(arrays):
    X, y, month, group = arrays
    if (X.shape != (49_072, len(FEATURES)) or X.dtype != "<f8" or y.dtype != np.int8
            or month.dtype != "<i4" or group.dtype != "<i4"
            or any(v.shape != (len(X),) for v in (y, month, group))
            or _digest(arrays) != PANEL_SHA256):
        raise ValueError("Unexpected prepared Prosper panel")
    return arrays


def load():
    """Return X, adverse closure indicator, calendar month, and local borrower code.

    The label for month m can enter training from month m + 13. Remove earlier
    borrowers from later evaluation windows using group, never as a feature.
    """
    path = _raw_file()
    cache = _CACHE / f"prosper-{PANEL_SHA256[:16]}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return _checked(tuple(data[k] for k in ("X", "y", "month", "group")))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        arrays = _checked(_prepare(stream))
    with TemporaryDirectory(dir=_CACHE) as tmp:
        pending = Path(tmp) / cache.name
        np.savez(pending, **dict(zip(("X", "y", "month", "group"), arrays, strict=True)))
        if not cache.exists():
            pending.replace(cache)
    return arrays


if __name__ == "__main__":
    X, y, month, group = load()
    print("Prosper", X.shape, "borrowers", len(np.unique(group)), "events", int(y.sum()))
    print("SHA-256", PANEL_SHA256)
    for year in range(2007, 2013):
        for half in (1, 2):
            use = month//6 == 2*year + half - 1
            print(f"{year}H{half}", int(use.sum()), int(y[use].sum()))
