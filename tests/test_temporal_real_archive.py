"""Rebuild 041 from published period aggregates and optional offline panel caches."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path("results/041")
PROFILES = ("free", "bounded", "conservative")
TUNED = ("lgb_standard", "lgb_history", "lgb_zero")
BUILDER = ("standard", "expected", "one", "avg64", "gaussian")
STARTS = {**dict.fromkeys(PROFILES, 8), **dict.fromkeys(TUNED, 1),
          "standard": 1, "expected": 1, "one": 4, "avg64": 4, "gaussian": 4}
EARLY = ("train", "validation", "test")
LATE = ("near", "far")
PERIODS = EARLY + LATE
SOURCES = {"sba": 14, "prosper": 2}
PANELS_SHA = {
    "sba": "6745455933805465a85816d32af32c7942ecdfd4be32de65815e12f12daa3a44",
    "prosper": "0c4da3caef3427e4fe3ba098b248f8c743de8ac55e055882840412469366fb38",
}
PANELS = [(source, str(i)) for source, count in SOURCES.items() for i in range(count)]
PATH = ("C", "A", "Cpi", "energy", "relative", "trees", "leaves")


@pytest.fixture(scope="module")
def drift():
    if not (ROOT/"manifest.json").exists() and not Path("research/041.md").exists():
        pytest.skip("041 has not been released yet")
    return _table("drift.csv", "source", "window", "period")


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13, equal_nan=False)


def _table(name, *keys):
    rows = {}
    with (ROOT/name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(k) for k in keys)
            assert key not in rows
            rows[key] = {k: float(v) for k, v in row.items()}
            assert np.isfinite(list(rows[key].values())).all()
    return rows


def _local_panel(source):
    """Read prepared arrays directly. No project loaders or network access."""
    digest = sha256()
    names = ("X", "y", "month", "group")
    if source == "sba":
        paths = [Path("outputs/temporal-sba") / f"{k}.npy" for k in names]
        if not all(path.exists() for path in paths):
            pytest.skip("Optional SBA panel unavailable")
        arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
        for a in arrays:
            digest.update(f"{a.dtype.str} {a.shape}\n".encode())
            digest.update(memoryview(a).cast("B"))
    else:
        path = Path("outputs/consumer/prosper-0c4da3caef3427e4.npz")
        if not path.exists():
            pytest.skip("Optional Prosper panel unavailable")
        with np.load(path, allow_pickle=False) as data:
            arrays = [data[k] for k in names]
        for a in arrays:
            digest.update(memoryview(a).cast("B"))
    assert digest.hexdigest() == PANELS_SHA[source]
    return arrays


def _drift(train, period):
    """Independent discrete CDF and PSI calculations retaining all ties."""
    psi, ks = [], []
    for a, b in zip(train.T, period.T, strict=True):
        x, na = np.unique(a, return_counts=True)
        y, nb = np.unique(b, return_counts=True)
        support = np.union1d(x, y)

        def cdf(vals, freq):
            return np.r_[0, freq.cumsum()][vals.searchsorted(support, side="right")]/freq.sum()

        ks.append(np.abs(cdf(x, na) - cdf(y, nb)).max())
        indices = np.arange(len(x)-1)
        if len(x) > 10:
            sizes = 10*na.cumsum()[:-1]
            indices = np.unique([np.abs(sizes - j*len(a)).argmin() for j in range(1, 10)])
        upper = np.r_[x[indices], x[-1]]

        def bins(vals, freq):
            labels = upper.searchsorted(vals) + (vals >= x[0])
            counts = np.bincount(labels, weights=freq, minlength=len(upper)+2)
            shares = np.maximum(1e-6, counts/freq.sum())
            return shares/shares.sum()

        p, q = bins(x, na), bins(y, nb)
        psi.append(((p - q) * np.log(p/q)).sum())
    return dict(psi_mean=np.mean(psi), psi_max=max(psi), ks_mean=np.mean(ks), ks_max=max(ks))


def _four_periods(rows):
    a, b, c, d = losses = [r["loss"] for r in rows]
    center = sum(losses)/4
    test, future = rows[2:]
    return dict(fit=b-a, optimism=c-a, future=d-c, absolute=abs(d-c), total=d-a,
                spread=np.sqrt(sum((x-center)**2 for x in losses)/4),
                span=max(losses)-min(losses), worst=max(losses),
                auc_drop=test["auc"]-future["auc"], gini_drop=test["gini"]-future["gini"],
                brier_change=future["brier"]-test["brier"],
                bias_change=abs(future["calibration"])-abs(test["calibration"]))


def _check_metrics(rows, frequencies):
    for row, rate in zip(rows, frequencies, strict=True):
        assert row["loss"] > 0 and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
        assert 0 < row["predicted"] < 1 and 0 < row["rate"] == rate < 1
        _close(row["gini"], 2 * row["auc"]-1)
        _close(row["calibration"], row["predicted"]-rate)
        reference = -rate*np.log(rate) - (1-rate)*np.log1p(-rate)
        _close(row["constant"], reference)
        _close(row["relative_loss"], row["loss"]-reference)
        assert row["brier"] >= row["calibration"]**2
        assert 0 <= row["relative"] <= 1
        for field in PATH:
            assert row[field] == rows[0][field] >= 0


def _calendar(source, window):
    stride = 12 if source == "sba" else 6
    test = 12*(2007 if source == "sba" else 2011) + stride*int(window)
    return [(test+i*stride, test+j*stride) for i, j in
            ((-7, -5), (-3, -2), (0, 1), (1, 2), (2, 3))]


def test_real_calendar_and_manifest(drift):
    training = json.loads((ROOT/"training.json").read_bytes())
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    assert training["stage"] == 41 and training["windows"] == SOURCES
    assert training["fits"] == (24+18+14)*len(PANELS)
    raw = {"metrics.csv", "gaps.csv", "drift.csv", "validation.csv", "monthly.csv"}
    assert set(training["files"]) == raw
    assert set(manifest["files"]) == raw | {
        "training.json", "summary.json", "windows.csv", "means.csv", "contrasts.csv"}
    for data in (training, manifest):
        assert data["panels"] == PANELS_SHA
        for name, digest in data["files"].items():
            assert sha256((ROOT/name).read_bytes()).hexdigest() == digest
    assert len(drift) == len(PANELS)*5
    for source, window in PANELS:
        intervals = _calendar(source, window)
        horizon = 24 if source == "sba" else 12
        for j in (0, 1):
            assert intervals[j][1]-1+horizon < intervals[j+1][0]
        for period, (start, stop) in zip(PERIODS, intervals, strict=True):
            row = drift[source, window, period]
            assert (row["begin"], row["end"]) == (start, stop)
            assert row["raw"] >= row["n"] >= row["groups"] > 0
            assert 0 < row["events"] < row["n"]
            assert 0 < row["sub_events"] <= row["events"]
            assert 0 <= row["psi_mean"] <= row["psi_max"]
            assert 0 <= row["ks_mean"] <= row["ks_max"] <= 1
            if period == "train":
                assert row["raw"] == row["n"] and row["psi_max"] == row["ks_max"] == 0
                assert row["sub_n"] == min(row["n"], 16000)
            else:
                assert row["sub_n"] == row["n"] and row["sub_events"] == row["events"]


@pytest.mark.parametrize("source", SOURCES)
def test_real_groups_maturity_and_drift(source, drift):
    X, y, month, group = _local_panel(source)
    monthly = _table("monthly.csv", "source", "window", "method", "period", "month")
    for w in range(SOURCES[source]):
        window = str(w)
        used = set()
        for period, (first, stop) in zip(PERIODS, _calendar(source, window), strict=True):
            raw = np.flatnonzero((month >= first) & (month < stop))
            # Keep all contracts of a new borrower in this period, even repeats.
            ids = raw[~np.isin(group[raw], list(used))]
            new = set(group[ids].tolist())
            assert new.isdisjoint(used)
            used.update(new)
            stored = drift[source, window, period]
            assert len(ids) == stored["n"] and len(raw) == stored["raw"]
            assert len(new) == stored["groups"] and y[ids].sum() == stored["events"]
            # Prosper has no loans in November–December 2008 (second train).
            assert first <= month[ids].min() <= month[ids].max() < stop
            if period == "train":
                train = X[ids]
                sub = ids
                if len(ids) > 16000:
                    rng = np.random.default_rng(41000000 + 10000*(source == "prosper") + 100*w)
                    sub = np.sort(rng.choice(ids, size=16000, replace=False))
                assert (stored["sub_n"], stored["sub_events"]) == (len(sub), y[sub].sum())
            else:
                for field, value in _drift(train, X[ids]).items():
                    _close(stored[field], value)
                if period != "validation":
                    for m in range(first, stop):
                        outcomes = y[ids[month[ids] == m]]
                        for method in PROFILES:
                            row = monthly[source, window, method, period, str(m)]
                            assert (row["n"], row["events"]) == (len(outcomes), outcomes.sum())


def _check_choice(grid, key, scores):
    choices = [(length, grid[(*key, str(profile), str(length))])
               for profile in range(6) for length in (20, 40, 60, 80, 120)]
    best = np.argmin([r["loss"] for _, r in choices])
    assert [r["selected"] for _, r in choices] == [int(i == best) for i in range(30)]
    length, row = choices[best]
    _close(row["loss"], scores[1]["loss"])
    assert 0 < scores[0]["trees"] <= length
    assert scores[0]["leaves"] <= scores[0]["trees"] * (7, 15, 31)[(best//5) % 3]


def _monthly(data, panel, period, scores, bounds):
    months = [data[(*panel, period, str(m))] for m in range(*bounds)]
    weights = [r["n"] for r in months]
    for row in months:
        # Both outcomes are present in every month of this particular archive.
        assert 0 < row["events"] < row["n"] and row["events"]/row["n"] == row["rate"]
        _close(row["gini"], 2*row["auc"]-1)
        _close(row["calibration"], row["predicted"]-row["rate"])
    for k in ("loss", "brier", "predicted", "rate", "calibration"):
        _close(np.average([r[k] for r in months], weights=weights), scores[k])
    return sum(weights), sum(r["events"] for r in months)


def _record(rows, stored):
    gaps = _four_periods(rows)
    _close([stored[k] for k in gaps], list(gaps.values()))
    record = {k: rows[0][k] for k in PATH}
    for period, row in zip((*EARLY, "holdout"), rows, strict=True):
        record[period] = row["loss"]
        for field in ("auc", "gini", "brier", "calibration", "slope", "predicted", "rate",
                      "constant", "relative_loss"):
            record[f"{period}_{field}"] = row[field]
    return {**record, **gaps}


def _profiles(candidates, fields, feature):
    # One ordered pair per distinct value, oriented high minus low.
    by_profile = []
    count = 0
    for method in PROFILES:
        matrix = candidates[method]
        diff = matrix[:, None, :] - matrix[None, :, :]
        eligible = ((diff[:, :, fields.index(feature)] > 0) &
                    (np.abs(diff[:, :, fields.index("train")]) <= .006) &
                    (np.abs(diff[:, :, fields.index("validation")]) <= .010))
        if eligible.any():
            by_profile.append(diff[eligible].mean(axis=0))
            count += eligible.sum()
    if by_profile:
        return count, len(by_profile), np.mean(by_profile, axis=0)


def _contrasts(key, psi, candidates, chosen, contrasts):
    fields = list(candidates["free"][0])
    matrices = {method: np.array([[r[k] for k in fields] for r in rows])
                for method, rows in candidates.items()}
    picks = {}
    for method, matrix in matrices.items():
        pick = matrix[:, fields.index("validation")].argmin() if method in PROFILES else -1
        output = chosen[(*key, method)]
        assert output["selected"] == pick
        picks[method] = matrix[pick] if pick >= 0 else matrix.mean(axis=0)
        _close([output[k] for k in fields], picks[method])
    for feature in ("C", "A"):
        expected = _profiles(matrices, fields, feature)
        if expected is None:
            assert (*key, feature) not in contrasts
            continue
        pairs, profiles, delta = expected
        actual = contrasts.pop((*key, feature))
        assert actual["pairs"] == pairs and actual["profiles"] == profiles and actual["psi"] == psi
        _close([actual[k] for k in fields], delta)
    for a, b in (("conservative", "free"), ("lgb_history", "lgb_standard"),
                 ("one", "avg64"), ("gaussian", "expected"), ("lgb_history", "lgb_zero")):
        actual = contrasts.pop((*key, f"{a}_minus_{b}"))
        assert actual["psi"] == psi and actual["pairs"] == actual["profiles"] == 0
        _close([actual[k] for k in fields], picks[a]-picks[b])


def test_real_validation_gaps_and_controls(drift):
    keys = ("source", "window", "method", "start")
    metrics = _table("metrics.csv", *keys, "period")
    gaps = _table("gaps.csv", *keys, "horizon")
    grid = _table("validation.csv", *keys, "profile", "trees")
    chosen = _table("windows.csv", "source", "window", "horizon", "method")
    contrasts = _table("contrasts.csv", "source", "window", "horizon", "contrast")
    monthly = _table("monthly.csv", "source", "window", "method", "period", "month")
    assert len(monthly) == (14*12+2*6)*3*3
    assert len(chosen) == len(PANELS)*len(STARTS)*2
    assert len(metrics) == len(PANELS)*sum(STARTS.values())*5
    assert len(gaps) == len(PANELS)*sum(STARTS.values())*2
    assert len(grid) == len(PANELS)*len(TUNED)*30
    for panel in PANELS:
        counts = [drift[(*panel, p)] for p in PERIODS]
        bounds = _calendar(*panel)
        candidates = {h: {m: [] for m in STARTS} for h in LATE}
        for method, starts in STARTS.items():
            prefix = "sub_" if method in BUILDER else ""
            rates = [r[prefix+"events"]/r[prefix+"n"] for r in counts]
            trials = []
            for start in range(starts):
                key = (*panel, method, str(start))
                rows = [metrics[(*key, p)] for p in PERIODS]
                _check_metrics(rows, rates)
                if method in TUNED:
                    _check_choice(grid, key, rows)
                elif method in PROFILES:
                    assert 1 <= rows[0]["trees"] <= 80
                    assert rows[0]["leaves"] <= rows[0]["trees"]*(8 if method == "conservative" else 16)
                else:
                    assert rows[0]["trees"] == 64
                    assert rows[0]["leaves"] <= 64*8
                for j, horizon in enumerate(LATE, 3):
                    one = _record(rows[:3]+[rows[j]], gaps[(*key, horizon)])
                    candidates[horizon][method].append(one)
                trials.append(rows)
            if method in PROFILES:
                winner = min(trials, key=lambda x: x[1]["loss"])
                for j in (2, 3, 4):
                    actual = _monthly(monthly, (*panel, method), PERIODS[j], winner[j], bounds[j])
                    assert actual == (counts[j]["n"], counts[j]["events"])
        for j, horizon in enumerate(LATE, 3):
            _contrasts((*panel, horizon), counts[j]["psi_mean"], candidates[horizon], chosen, contrasts)
    assert not contrasts


def _check_summary(result, windows):
    rows = [r for i, r in sorted(windows, key=lambda x: (x[1]["psi"], x[0]))]
    n = len(rows)
    assert result["n"] == n
    for k in ("pairs", "profiles"):
        assert result[k] == sum(r[k] for r in rows)
    assert {"spread", "absolute", "test", "holdout"} <= result["stats"].keys()
    for field, summary in result["stats"].items():
        series = np.array([r[field] for r in rows])
        _close(summary["mean"], series.mean())
        assert summary["positive"] == np.count_nonzero(series > 0)
        if n == 1:
            assert all(summary[k] is None for k in ("lo", "hi", "low_psi", "high_psi"))
            continue
        removed = [np.delete(series, j).mean() for j in range(n)]
        _close([summary[k] for k in ("lo", "hi", "low_psi", "high_psi")],
               [min(removed), max(removed), series[:n//2].mean(), series[::-1][:n//2].mean()])


def test_real_equal_weights_and_leave_one_out(drift):
    chosen = _table("windows.csv", "source", "window", "horizon", "method")
    means = _table("means.csv", "source", "horizon", "method")
    contrasts = _table("contrasts.csv", "source", "window", "horizon", "contrast")
    report = json.loads((ROOT/"summary.json").read_bytes())
    assert set(report) == set(SOURCES)
    assert len(means) == len(SOURCES)*len(LATE)*len(STARTS)
    for source, count in SOURCES.items():
        assert set(report[source]) == set(LATE)
        for h in LATE:
            for method in STARTS:
                row = means[source, h, method]
                series = [chosen[source, str(i), h, method] for i in range(count)]
                assert set(row) == series[0].keys() - {"selected"}
                _close(list(row.values()), np.mean([[r[k] for k in row] for r in series], axis=0))
            groups = {}
            for (s, w, horizon, label), values in contrasts.items():
                if (s, horizon) == (source, h):
                    groups.setdefault(label, []).append((int(w), values))
            assert groups.keys() == report[source][h].keys()
            for label, rows in groups.items():
                _check_summary(report[source][h][label], rows)
