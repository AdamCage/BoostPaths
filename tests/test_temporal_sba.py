"""Synthetic cases plus an optional offline audit of the cached 041 panel."""

import csv
from datetime import date
import hashlib
import io

import numpy as np
import pytest

from boostpaths import temporal_sba as sba


def loan(**changes):
    row = {
        "AsOfDate": "2026-09-30", "Program": " 7A",
        "ApprovalDate": "2019-12-01", "FirstDisbursementDate": "2020-02-29",
        "ChargeOffDate": "", "LoanStatus": "EXEMPT",
        "BorrName": "Example & Co., LLC", "BorrState": "NY",
        "JobsSupported": "3.0", "NaicsCode": "331111",
        "ProcessingMethod": "7a General", "ProjectState": "CA",
    }
    return row | changes


@pytest.mark.parametrize(("first", "event", "expected"), [
    ("2020-02-29", "2020-02-29", 1),
    ("2020-02-29", "2022-02-28", 1),
    ("2020-02-29", "2022-03-01", 0),
    ("2021-08-31", "2023-08-31", 1),
    ("2021-08-31", "2023-09-01", 0),
    ("2022-12-31", "2024-12-31", 1),
])
def test_closed_horizon(first, event, expected):
    row = loan(FirstDisbursementDate=first, ChargeOffDate=event, LoanStatus="CHGOFF")
    start = date.fromisoformat(first)
    assert sba._outcome(row) == (start.year * 12 + start.month - 1, expected)


@pytest.mark.parametrize("changes", [
    {"FirstDisbursementDate": ""},
    {"FirstDisbursementDate": "1999-12-31", "ApprovalDate": "1999-10-01"},
    {"FirstDisbursementDate": "2023-01-01"},
    {"ApprovalDate": ""},
    {"ApprovalDate": "2020-03-01"},
    {"ChargeOffDate": "2020-02-28"},
    {"ChargeOffDate": "2026-10-01"},
    {"LoanStatus": "CHGOFF"},
    {"LoanStatus": "CANCLD"},
    {"LoanStatus": "COMMIT"},
])
def test_unusable_records(changes):
    assert sba._outcome(loan(**changes)) is None


def test_need_complete_follow_up_even_when_event_known(monkeypatch):
    monkeypatch.setattr(sba, "AS_OF", date(2022, 2, 27))
    assert sba._outcome(loan()) is None
    assert sba._outcome(loan(ChargeOffDate="2020-03-01", LoanStatus="CHGOFF")) is None
    monkeypatch.setattr(sba, "AS_OF", date(2022, 2, 28))
    assert sba._outcome(loan()) == (2020 * 12 + 1, 0)
    assert sba._outcome(loan(LoanStatus="P I F")) == (2020 * 12 + 1, 0)


def test_only_four_available_fields_enter_features():
    # Exact allowlist catches any read of a later field, date, loan or borrower identifier.
    subset = {k: loan()[k] for k in ("ProcessingMethod", "ProjectState", "NaicsCode", "JobsSupported")}
    assert sba._features(subset) == sba._features(loan())
    later = loan(ChargeOffDate="2021-06-01", LoanStatus="CHGOFF", GrossChargeOffAmount="411",
                 BorrName="Second Example", BorrState="FL", TermInMonths="0", BankName="New")
    X, y, month, group = sba._build([loan(), later])
    assert X.shape == (2, 37)
    assert X.dtype == np.float64 and y.dtype == np.int8
    assert month.dtype == group.dtype == np.int32
    np.testing.assert_array_equal(y, [0, 1])
    np.testing.assert_array_equal(X[0], X[1])
    assert X[0, 0] == 3 and group[0] != group[1]
    assert [sba.FEATURES[i] for i in np.flatnonzero(X[0])] == [
        "JobsSupported", "method_7a General", "sector_31", "region_West"
    ]


def test_chronological_order_grouping_and_unknown_levels():
    first = loan(BorrName="EXÁMPLE and CO L.L.C. d/b/a Sample", BorrState="ny",
                 FirstDisbursementDate="2020-01-01", NaicsCode="", ProjectState="PR",
                 ProcessingMethod="Other program", JobsSupported="0")
    rows = [loan(), first, loan(BorrState="TX"), loan(BorrName="UNKNOWN"),
            loan(BorrState=""), loan(BorrName="A.B.")]
    X, _, month, group = sba._build(rows)
    np.testing.assert_array_equal(month, [24240, 24241, 24241])
    np.testing.assert_array_equal(group, [1, 1, 2])
    assert [sba.FEATURES[i] for i in np.flatnonzero(X[0])] == [
        "method_other", "sector_other", "region_other"
    ]
    for block in (X[:, 1:11], X[:, 11:32], X[:, 32:]):
        assert np.all(block.sum(axis=1) == 1)


def test_invalid_snapshot_and_jobs():
    for changes in ({"AsOfDate": "2024-06-30"}, {"Program": "504"},
                    {"JobsSupported": "nan"}, {"JobsSupported": "-1"}):
        with pytest.raises(ValueError):
            sba._build([loan(**changes)])


def test_offline_integrity_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(sba, "_CACHE", tmp_path)
    monkeypatch.setattr(sba, "urlopen", lambda *a, **kw: pytest.fail("unexpected network call"))
    row = loan()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)
    data = buf.getvalue().encode()
    src = tmp_path / "synthetic.csv"
    src.write_bytes(data)
    monkeypatch.setattr(sba, "_SOURCES", {src.name: hashlib.sha256(data).hexdigest()})
    assert list(sba._rows()) == [row]
    src.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        list(sba._rows())
    src.write_bytes(data)
    panel = sba._build([row])
    monkeypatch.setattr(sba, "PANEL_SHA256", sba._digest(panel))
    for got, expected in zip(sba.load(), panel, strict=True):
        np.testing.assert_array_equal(got, expected)
        assert not got.flags.writeable
    np.save(tmp_path / "y.npy", np.ones(1, dtype="i1"))
    with pytest.raises(ValueError, match="SHA-256"):
        sba.load()


@pytest.mark.skipif(
    not all((sba._CACHE / name).is_file() for name in sba._ARRAYS),
    reason="Local SBA arrays unavailable",
)
def test_local_panel_aggregates(monkeypatch):
    monkeypatch.setattr(sba, "urlopen", lambda *a, **kw: pytest.fail("unexpected network call"))
    X, y, month, group = sba.load()
    assert X.shape == (1_218_869, 37) and len(y) == len(month) == len(group) == len(X)
    assert np.all(month[1:] >= month[:-1])
    np.testing.assert_array_equal(np.unique(month), np.arange(2000 * 12, 2023 * 12))
    np.testing.assert_array_equal(np.unique(y), [0, 1])
    assert y.sum() == 22_785
    _, counts = np.unique(group, return_counts=True)
    assert len(counts) == 996_200 and np.sum(counts > 1) == 159_003
    assert np.sum(X[:, 0] == 0) == 210_353
    assert X[:, sba.FEATURES.index("sector_other")].sum() == 18_065
    assert X[:, sba.FEATURES.index("region_other")].sum() == 12_854
    for start in range(0, len(y), 65536):
        x = X[start:start + 65536]
        assert np.isfinite(x).all()
        assert np.all(x[:, 1:].sum(axis=1) == 3)
