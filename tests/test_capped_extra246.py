"""Offline checks for the five extra tasks. Run the loader with --fetch first."""
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from hashlib import sha256

import numpy as np
import pytest

from research.capped246 import extra


EXPECTED = {
    "ijcnn1": (22, (39982, 9988, 91701), (3873, 980, 8712),
               "7cb55f292a8d16a80b84244826a5239f78aa391c743c551e7e07a1e9e3dee3dd"),
    "svmguide1": (4, (2472, 617, 4000), (1597, 403, 2000),
                  "0f007211a49c1311d73ea21e5e720d633c0591ce219df16241c0a596895c10eb"),
    "nba": (13, (22673, 7919, 9006), (14417, 4787, 5405),
            "bfb2e5a24da0d5db35ed8cd461cc8d63b7fcff44e9b352d0253b41c785dbbf4d"),
    "txhousing": (12, (2447, 1482, 1407), (1611, 612, 993),
                  "de151de6a7b472ff611a49a35b67ea7df639263bc465e924b2e7c5baa6f16e96"),
    "clarklake": (24, (3631, 1082, 957), (1850, 549, 499),
                  "a89a50d843d800a508f315b244d47247d49ec79cf26b075f64c302ba9afc98b7"),
}
cached = pytest.mark.skipif(any(not (extra.CACHE / f).is_file() for f in extra.SOURCES),
                            reason="Requires python -m research.capped246.extra --fetch")


def test_missing_or_damaged_input_fails_offline(tmp_path, monkeypatch):
    assert tuple(EXPECTED) == extra.TASKS
    monkeypatch.setattr(extra, "CACHE", tmp_path)
    monkeypatch.setattr(extra, "urlopen", lambda *a, **k: pytest.fail("unexpected network call"))
    with pytest.raises(ValueError, match="Unknown"):
        extra.load("missing")
    with pytest.raises(FileNotFoundError, match="fetch"):
        extra.load("ijcnn1")
    bad = tmp_path / "ijcnn1.bz2"
    bad.write_bytes(b"damaged")
    for action in (lambda: extra.load("ijcnn1"), extra.fetch):
        with pytest.raises(ValueError, match="SHA-256"):
            action()
    assert bad.read_bytes() == b"damaged"


def test_duplicate_checks_cover_signed_zero_and_float32(monkeypatch):
    x = np.arange(24, dtype=np.float64).reshape(6, 4)
    y = np.tile([0, 1], 3)
    phase = np.repeat([0, 1, 2], 2)
    monkeypatch.setitem(extra._BUILDERS, "svmguide1", lambda: (x, y, phase))
    x[4] = x[0]
    x[4, 0] = -0.
    with pytest.raises(ValueError, match="Profile"):
        extra.load("svmguide1")
    x[4, 1] += 1.e-10
    with pytest.raises(ValueError, match="Profile"):
        extra.load("svmguide1")


@cached
@pytest.mark.parametrize("name", extra.TASKS)
def test_contract_and_pinned_design(name):
    width, sizes, positives, digest = EXPECTED[name]
    x, y, *parts = extra.load(name)
    assert x.dtype == np.float64 and x.shape == (sum(sizes), width)
    assert np.isfinite(x).all() and len(set(extra.FIELDS[name])) == width
    assert 4 <= width <= 100 and 3000 <= len(x) <= 150000 and x.size <= 6000000
    assert len(parts) == 3 and set(y) == {0, 1}
    assert all(v.dtype == np.int64 and v.ndim == 1 for v in [y, *parts])
    assert tuple(len(i) for i in parts) == sizes
    assert tuple(y[i].sum() for i in parts) == positives
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
    keys = np.unique(x, axis=0, return_inverse=True)[1].ravel()
    counts = [len(set(keys[i])) for i in parts]
    assert sum(counts) == len(set(keys))
    assert counts == ([2420, 605, 3885] if name == "svmguide1" else list(sizes))
    h = sha256()
    for v in [x, y, *parts]:
        h.update(v.astype(v.dtype.newbyteorder("<"), copy=False).tobytes())
    assert h.hexdigest() == digest


@cached
def test_no_shared_signal_triples_across_ijcnn_windows():
    x, _, *parts = extra.load("ijcnn1")
    seen = set()
    for rows in parts:
        window = np.lib.stride_tricks.sliding_window_view(x[rows, 12:], 3, axis=1)
        triples = set(np.ascontiguousarray(window).view("S24").ravel())
        assert seen.isdisjoint(triples)
        seen.update(triples)


@cached
def test_basketball_checked_against_prior_matches_only():
    with (extra.CACHE / "nbaallelo.csv").open(encoding="latin-1", newline="") as stream:
        games = [r for r in csv.DictReader(stream) if r["lg_id"] == "NBA" and int(r["year_id"]) >= 1977]
    times = Counter((r["date_game"], r["team_id"]) for r in games)
    bad = set()
    for r in games:
        month, day, season_year = map(int, r["date_game"].split("/"))
        r["date"] = date(season_year, month, day)
        if times[r["date_game"], r["team_id"]] > 1 or r["date"].strftime("%Y%m%d") != r["game_id"][:8]:
            bad.add(r["game_id"])
    assert len(bad) == 8
    prior = defaultdict(list)
    seen = set()
    expected = []
    for r in sorted(games, key=lambda a: (a["date"], a["game_id"])):
        if r["game_id"] in bad or r["game_id"] in seen or r["game_location"] == "A":
            continue
        seen.add(r["game_id"])  # Two neutral rows give a single history update.
        year, today = int(r["year_id"]), r["date"]
        left, right = (prior[year, r[side]] for side in ("team_id", "opp_id"))
        a, b = int(r["pts"]), int(r["opp_pts"])
        if r["game_location"] == "H" and min(len(left), len(right)) >= 10:
            row = [year, today.month, int(r["is_playoffs"])]
            for history in (left, right):
                last = history[-10:]
                row.extend([len(history), (today - last[-1][0]).days - 1, sum(g for _, g, _ in last),
                            sum(h for _, _, h in last), sum(g > h for _, g, h in last)])
            expected.append([*row, int(a > b)])
        left.append((today, a, b))
        right.append((today, b, a))
    x, y, train, valid, test = extra.load("nba")
    np.testing.assert_array_equal(np.column_stack((x, y)), expected)
    assert x[train, 0].max() == 2000 and x[valid, 0].min() == 2001
    assert x[valid, 0].max() == 2007 and x[test, 0].min() == 2008


@cached
def test_housing_uses_past_snapshots_from_same_area_and_era():
    with (extra.CACHE / "txhousing.csv").open(newline="") as stream:
        data = {(r["city"], 12*int(r["year"]) + int(r["month"])-1): r for r in csv.DictReader(stream)}
    x, y, *parts = extra.load("txhousing")
    for group, (start, end) in zip(parts, [(2000, 2008), (2008, 2012), (2012, 2016)], strict=True):
        expected = []
        for area, t in sorted(data, key=lambda k: (k[1], k[0])):
            if not start*12 <= t - 12 < t < end*12:
                continue
            prior = [data[area, s][f] for s in (t-3, t-12)
                     for f in ("sales", "volume", "median", "listings", "inventory")]
            if all(prior) and (sales := data[area, t]["sales"]):
                expected.append([t//12, t%12+1, *map(float, prior), int(float(sales) > float(prior[5]))])
        np.testing.assert_allclose(np.column_stack((x[group], y[group])), expected, rtol=1.e-14)


@cached
def test_clark_lake_compares_exactly_fourteen_days():
    with (extra.CACHE / "Chicago.csv").open(newline="") as stream:
        history = {date.fromisoformat(r["date"]): float(r["ridership"]) for r in csv.DictReader(stream)}
    x, y, *parts = extra.load("clarklake")
    station = extra.FIELDS["clarklake"].index("Clark_Lake_lag14")
    for rows, start, end in zip(parts, (2001, 2011, 2014), (2011, 2014, 2017), strict=True):
        for i in rows:
            today = date(*map(int, x[i, :3]))
            before = today - timedelta(days=14)
            assert start <= before.year <= today.year < end
            if before in history:
                assert x[i, station] == history[before]
                assert y[i] == (history[today] > history[before])
