"""Synthetic 046 contracts and an optional audit of the frozen local SBA 504 panel."""

from collections import Counter
import csv
from datetime import date
import hashlib
import io

import numpy as np
import pytest

from boostpaths import early_portfolio as p


def loan(**updates):
    return {
        "AsOfDate": "2026-09-30", "Program": "504", "BorrName": "Example & Co., LLC",
        "BorrState": "NY", "ApprovalDate": "2016-01-30", "FirstDisbursementDate": "2016-02-29",
        "LoanStatus": "EXEMPT", "ChargeOffDate": "", "ProjectState": "CA",
        "ProcessingMethod": "504 Basic", "JobsSupported": "3.0",
    } | updates


@pytest.mark.parametrize(("first", "event", "expected"), [
    ("2016-02-29", "2016-02-29", 1),
    ("2016-02-29", "2021-02-28", 1),
    ("2016-02-29", "2021-03-01", 0),
    ("2019-08-31", "2024-08-31", 1),
    ("2019-08-31", "2024-09-01", 0),
    ("2020-12-31", "2025-12-31", 1),
    ("2020-12-31", "2026-01-01", 0),
])
def test_five_calendar_years(first, event, expected):
    row = loan(LoanStatus="CHGOFF", FirstDisbursementDate=first, ChargeOffDate=event)
    start = date.fromisoformat(first)
    assert p._outcome(row) == (12 * start.year + start.month - 1, expected)


@pytest.mark.parametrize("changes", [
    {"FirstDisbursementDate": ""},
    {"FirstDisbursementDate": "1990-12-31", "ApprovalDate": "1990-12-01"},
    {"FirstDisbursementDate": "2021-01-01"},
    {"ApprovalDate": ""},
    {"ApprovalDate": "2016-03-01"},
    {"LoanStatus": "CHGOFF"},
    {"ChargeOffDate": "2016-02-28"},
    {"ChargeOffDate": "2026-10-01"},
    {"LoanStatus": "CANCLD"},
    {"LoanStatus": "NOT FUNDED"},
    {"LoanStatus": "CLOSED"},
])
def test_unusable_records(changes):
    assert p._outcome(loan(**changes)) is None


def test_wait_six_full_months_even_after_an_early_charge_off(monkeypatch):
    early = loan(LoanStatus="CHGOFF", ChargeOffDate="2016-03-01")
    monkeypatch.setattr(p, "AS_OF", date(2021, 7, 31))
    assert p._outcome(early) is None and p._outcome(loan()) is None
    monkeypatch.setattr(p, "AS_OF", date(2021, 8, 31))
    assert p._outcome(early) == (12 * 2016 + 1, 1)
    assert p._outcome(loan(LoanStatus="PIF")) == (12 * 2016 + 1, 0)
    assert p._outcome(loan()) == (12 * 2016 + 1, 0)


def test_features_allowlist_order_and_group_key():
    fields = ("FirstDisbursementDate", "ApprovalDate", "JobsSupported",
              "ProcessingMethod", "ProjectState")
    assert p._features({f: loan()[f] for f in fields}) == p._features(loan())
    later = loan(BorrState="TX", NaicsCode="511111", LoanStatus="CHGOFF",
                 ChargeOffDate="2019-01-02", GrossApproval="400", BusinessAge="1")
    earlier = loan(BorrName="EXÁMPLE and CO L.L.C. d/b/a Example", BorrState="ny",
                   FirstDisbursementDate="2016-01-30", JobsSupported="0",
                   ProjectState="PR", ProcessingMethod="Unknown")
    X, y, month, group = p._build([loan(), earlier, later, loan(BorrName="UNKNOWN")], [])
    assert X.shape == (3, 16) and X.dtype == np.float64 and y.dtype == np.int8
    assert month.dtype == group.dtype == np.int32
    np.testing.assert_array_equal(month, [24192, 24193, 24193])
    np.testing.assert_array_equal(group, [1, 1, 2])
    np.testing.assert_array_equal(y, [0, 0, 1])
    np.testing.assert_array_equal(X[1], X[2])
    np.testing.assert_array_equal(X[1, :2], [3, 30])
    assert [p.FEATURES[i] for i in np.flatnonzero(X[1, :] > 0)] == [
        "JobsSupported", "DaysFromApproval", "method_504 Basic", "region_West"
    ]
    assert [p.FEATURES[i] for i in np.flatnonzero(X[0])] == ["method_other", "region_other"]


def test_prior_panel_filter_is_retrospective_and_does_not_read_prior_labels():
    prior = dict(AsOfDate="2026-09-30", Program=" 7A", BorrState="ny",
                 BorrName="Example and CO", FirstDisbursementDate="2022-12-31")
    other = loan(BorrState="TX")
    counts = Counter()
    _, y, _, group = p._build([loan(), loan(), other, other], [prior, prior], counts)
    assert counts["excluded_rows"] == 2 and counts["excluded_keys"] == 1
    np.testing.assert_array_equal(group, [1, 1])
    assert len(y) == 2
    for outside in ("", "1999-12-31", "2023-01-01"):
        assert len(p._build([loan()], [prior | {"FirstDisbursementDate": outside}])[1]) == 1


def test_reject_different_snapshots_and_bad_jobs():
    for changes in ({"Program": "7A"}, {"AsOfDate": "2025-06-30"},
                    {"JobsSupported": "nan"}, {"JobsSupported": "-1"}):
        with pytest.raises(ValueError):
            p._build([loan(**changes)], [])
    with pytest.raises(ValueError):
        p._build([loan()], [loan()])


def test_global_calendar_excludes_later_blocks_only():
    years = np.array([1991, 1991, 1996, 1997, 2001, 2002, 2004, 2012, 2012, 2013,
                      2014, 2015, 2016, 2017, 2018, 2020])
    groups = np.array([1, 1, 1, 2, 3, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7])
    result = p._split(12 * years, groups)
    a, b = result["A"], result["B"]
    np.testing.assert_array_equal(a["train"], [0, 1])
    np.testing.assert_array_equal(b["train"], [3])
    np.testing.assert_array_equal(a["tune"], [6])  # 2001 was outside the calendar.
    np.testing.assert_array_equal(a["test"], [8, 9])
    assert len(a["near"]) == len(b["near"]) == 0
    np.testing.assert_array_equal(a["far"], [11])
    np.testing.assert_array_equal(b["test"], [13])
    np.testing.assert_array_equal(b["far"], [15])


def test_calendar_boundaries_and_maturity_before_group_assignment():
    # Every month, including the gaps, with no repeat borrowers.
    months = np.arange(1991 * 12, 2021 * 12)
    split = p._split(months, np.arange(1, len(months) + 1))
    for series, ranges in {
        "A": [(1991, 1996), (2002, 2006), (2012, 2014), (2014, 2015), (2015, 2016)],
        "B": [(1996, 2000.5), (2006, 2010), (2016, 2018), (2018, 2019), (2019, 2021)],
    }.items():
        window = split[series]
        blocks = (("train", "within"), ("tune", "cal", "validation"), ("test",), ("near",), ("far",))
        for roles, (start, stop) in zip(blocks, ranges, strict=True):
            idx = np.concatenate([window[r] for r in roles])
            np.testing.assert_array_equal(np.sort(months[idx]), np.arange(12 * start, int(12 * stop)))
        for role in ("train", "within"):
            assert months[window[role]].max() + 66 < 12 * ranges[1][0]
        for role in ("tune", "cal", "validation"):
            assert months[window[role]].max() + 66 < 12 * ranges[2][0]
        assert months[window["far"]].max() + 66 < 12 * 2026 + 9
    pair = p._split(np.array([12 * 2000 + 6, 12 * 2002]), np.array([1, 1]))
    assert not len(pair["B"]["train"])
    np.testing.assert_array_equal(pair["A"]["tune"], [1])


def test_offline_snapshot_and_cache_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_CACHE", tmp_path)
    monkeypatch.setattr(p.sba, "_CACHE", tmp_path / "other")
    monkeypatch.setattr(p.sba, "_rows", lambda: iter(()))
    monkeypatch.setattr(p, "urlopen", lambda *a, **kw: pytest.fail("unexpected network call"))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=loan().keys())
    writer.writeheader()
    writer.writerow(loan())
    data = buf.getvalue().encode()
    src = tmp_path / "synthetic.csv"
    monkeypatch.setattr(p, "_SOURCES", {src.name: hashlib.sha256(data).hexdigest()})
    src.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        p.load()
    src.write_bytes(data)
    panel = p._build([loan()], [])
    monkeypatch.setattr(p, "PANEL_SHA256", p.sba._digest(panel))
    for got, expected in zip(p.load(), panel, strict=True):
        np.testing.assert_array_equal(got, expected)
        assert not got.flags.writeable
    np.save(tmp_path / "y.npy", np.ones(1, dtype="i1"))
    with pytest.raises(ValueError, match="SHA-256"):
        p.load()


@pytest.mark.skipif(
    not all((p._CACHE / name).is_file() for name in p.sba._ARRAYS),
    reason="Local SBA 504 arrays unavailable",
)
def test_local_panel_and_registered_blocks():
    X, y, month, group = p.load()
    assert X.shape == (131_703, 16) and y.sum() == 4_339 and len(np.unique(group)) == 124_400
    assert np.all(month[1:] >= month[:-1]) and np.isfinite(X).all()
    np.testing.assert_array_equal(np.unique(month), np.arange(1991 * 12, 2021 * 12))
    assert np.all(X[:, 2:11].sum(axis=1) == 1) and np.all(X[:, 11:].sum(axis=1) == 1)
    parts = p.indices()
    seen = set()
    below_minimum = []
    for series, window in parts.items():
        assert tuple(window) == ("train", "within", "tune", "cal", "validation", "test", "near", "far")
        for role, idx in window.items():
            assert np.all(np.diff(idx) > 0)
            keys = set(group[idx])
            assert not seen.intersection(keys)
            seen.update(keys)
            if y[idx].sum() < (50 if role == "train" else 20):
                below_minimum.append((series, role, int(y[idx].sum())))
        for left, right in ((("train", "within"), ("tune", "cal", "validation")),
                            (("tune", "cal", "validation"), ("test",))):
            last = max(month[window[r]].max() for r in left)
            assert last + p.HORIZON + p.LAG < min(month[window[r]].min() for r in right)
    indices = [idx.astype("<i8") for window in parts.values() for idx in window.values()]
    assert p.sba._digest(indices) == "80fc261cc360b13f55bd6eecf99df07f4c8e7f28775446f0c8abd6275f01e289"
    used = np.concatenate(indices)
    assert len(used) == 111_661 and len(seen) == 109_571 and y[used].sum() == 3_873
    assert below_minimum == [("B", "near", 16), ("B", "far", 16)]
