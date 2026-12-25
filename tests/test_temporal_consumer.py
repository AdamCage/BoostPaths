"""Prosper parser and time-boundary checks. No external requests or model fits."""
from collections import Counter
import csv
from datetime import date, timedelta
from hashlib import sha256
import io

import numpy as np
import pytest

from boostpaths import temporal_consumer as tc


def loan(issued=date(2012, 2, 29), **changes):
    row = {k: "3.5" for k in tc.FEATURES}
    row.update(LoanKey="loan-a", MemberKey="member-a", Term="36",
               LoanOriginationDate=issued.isoformat(),
               DateCreditPulled=(issued - timedelta(days=4)).isoformat(),
               ListingCreationDate=(issued - timedelta(days=6)).isoformat(),
               LoanMonthsSinceOrigination=str((2014-issued.year)*12 + 3-issued.month),
               LoanStatus="Current", ClosedDate="", IncomeVerifiable="False",
               IsBorrowerHomeowner="True", LoanFirstDefaultedCycleNumber="",
               LoanCurrentDaysDelinquent="0", LP_NetPrincipalLoss="0")
    return {**row, **changes}


def encode(*rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    buf.seek(0)
    return tc._prepare(buf)


@pytest.mark.parametrize("status,closed,expected", [
    ("Completed", "2012-08-12", 0), ("Current", "", 0), ("Past Due (>120 days)", "", 0),
    ("Defaulted", "2013-02-28", 1), ("Chargedoff", "2013-02-28", 1),
    ("Defaulted", "2013-03-01", 0), ("Chargedoff", "2014-03-01", 0),
])
def test_first_anniversary_with_leap_day(status, closed, expected):
    row = loan(LoanStatus=status, ClosedDate=closed)
    assert encode(row)[1].tolist() == [expected]


def test_no_outcome_dates_or_keys_in_features():
    X, y, month, group = encode(
        loan(),
        loan(date(2012, 4, 17), LoanKey="loan-b", MemberKey="member-b", LoanStatus="Defaulted",
             ClosedDate="2012-10-17", LoanFirstDefaultedCycleNumber="4",
             LoanCurrentDaysDelinquent="123", LP_NetPrincipalLoss="1000"),
    )
    np.testing.assert_array_equal(X[0], X[1])
    assert y.tolist() == [0, 1]
    assert month.tolist() == [2012*12+1, 2012*12+3]
    assert group.tolist() == [0, 1]
    assert set(tc.FEATURES).isdisjoint(tc._METADATA)
    assert len(set(tc.FEATURES)) == 20


def test_chronological_codes_duplicates_and_lag_filter():
    current = loan(CurrentCreditLines="")
    earlier = loan(date(2007, 4, 1), LoanKey="earlier")
    other = loan(date(2008, 1, 1), LoanKey="other", MemberKey="other")
    rows = (current, other, earlier, dict(current),
            loan(LoanKey="stale", ListingCreationDate="2011-11-30"),
            loan(LoanKey="future", DateCreditPulled="2012-03-01"),
            loan(LoanKey="same-day", DateCreditPulled="2012-02-29"),
            loan(LoanKey="cancelled", LoanStatus="Cancelled"),
            loan(LoanKey="wrong-term", Term="60"),
            loan(date(2007, 3, 31), LoanKey="too-early"),
            loan(date(2013, 1, 1), LoanKey="too-late"))
    X, y, month, group = encode(*rows)
    assert group.tolist() == [0, 1, 0]
    assert month.tolist() == [2007*12+3, 2008*12, 2012*12+1]
    assert X[:, tc.FEATURES.index("CurrentCreditLines")].tolist() == [3.5, 3.5, -1.]
    assert y.dtype == np.int8 and y.tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="Conflicting"):
        encode(current, {**current, "Term": "60"})


def test_bad_event_timing_missing_data_and_snapshot():
    for row in (loan(ClosedDate="2013-04-01"), loan(LoanStatus="Defaulted"),
                loan(LoanStatus="Completed", ClosedDate="2011-01-01"),
                loan(LoanStatus="Chargedoff", ClosedDate="2014-04-01"),
                loan(LoanStatus="Unknown"), loan(LoanMonthsSinceOrigination="9"),
                loan(CurrentCreditLines="nan"), loan(BorrowerRate="-1"), loan(MemberKey="")):
        with pytest.raises(ValueError):
            encode(row)
    with pytest.raises(ValueError, match="follow-up"):
        tc._label(loan(date(2013, 3, 1)), date(2013, 3, 1))


def test_cached_prosper_source_and_labels(monkeypatch):
    """Reconstruct events and group alignment independently of the prepared cache."""
    monkeypatch.setattr(tc, "urlopen", lambda *a, **k: pytest.fail("No network in tests"))
    path = tc._CACHE / "prosperLoanData.csv"
    if not path.is_file():
        pytest.skip("Optional verification needs the local Prosper snapshot")
    assert sha256(path.read_bytes()).hexdigest() == tc.SHA256
    X, y, month, group = tc.load()
    assert X.shape == (49_072, 20) and np.isfinite(X).all()
    assert (X == -1).sum() == 119
    assert len(np.unique(group)) == 39_839 and y.sum() == 4111
    assert np.unique(y).tolist() == [0, 1]
    assert np.all(month[1:] >= month[:-1]) and len(np.unique(month)) == 62
    assert (month.min(), month.max()) == (2007*12+3, 2012*12+11)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        keys = next(reader)
        fields = ["LoanKey", "MemberKey", "Term", "LoanOriginationDate", "ListingCreationDate",
                  "DateCreditPulled", "LoanStatus", "ClosedDate", "LoanMonthsSinceOrigination"]
        indices = [keys.index(k) for k in fields]
        seen, entries, counts = set(), [], Counter()
        for i, record in enumerate(reader, 1):
            key, member, term, issued, listed, pulled, status, closed, age = (
                record[j] for j in indices)
            if key in seen:
                continue
            seen.add(key)
            if not ("2007-04" <= issued[:7] <= "2012-12" and term == "36" and status != "Cancelled"):
                continue
            start = date.fromisoformat(issued[:10])
            if any(not start-timedelta(days=90) <= date.fromisoformat(x[:10]) < start
                   for x in (listed, pulled)):
                continue
            assert int(age) >= 15
            next_year = str(start.year+1) + ("-02-28" if issued[4:10] == "-02-29" else issued[4:10])
            if status in ("Defaulted", "Chargedoff"):
                assert issued[:10] <= closed[:10] <= "2014-03-31"
                event = closed[:10] <= next_year
                counts[status] += event
            else:
                assert (status == "Completed") == bool(closed)
                event = False
            entries.append((start, member, int(event)))
    assert i == 113_937 and len(seen) == 113_066
    assert counts == {"Chargedoff": 3066, "Defaulted": 1045}
    entries.sort(key=lambda t: t[0])
    assert len(entries) == len(y)
    borrowers = {}
    for index, (issued, member, event) in enumerate(entries):
        assert month[index] == issued.year*12 + issued.month - 1
        assert y[index] == event
        assert group[index] == borrowers.setdefault(member, len(borrowers))
