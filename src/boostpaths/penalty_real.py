"""Small training samples on the chronological SBA and Prosper calendars of 041."""
from functools import lru_cache

import numpy as np

from . import temporal_core as c, temporal_real as real

WINDOWS = {"sba": 14, "prosper": 2}
SIZES = (1000, 3000, 5000, 10000)
REPEATS = 4
LIMIT = 5000
PERIODS = ("train", "validation", "test", "holdout")
_ORIGINAL = dict(zip(PERIODS, ("train", "validation", "test", "far"), strict=True))


@lru_cache(maxsize=1)
def _window(source, window):
    """Keep row indices for one calendar per worker. Sampling uses no outcomes."""
    if source not in WINDOWS or window not in range(WINDOWS[source]):
        raise ValueError("Invalid source or window")
    _, _, months, groups = real.source_data(source)
    calendar = real.schedule(source, window)
    # Keep the 041 borrower exclusions, including near (not scored here).
    eligible = real.partition(months, groups, calendar, real.SOURCES[source].HORIZON)
    if len(eligible["train"]) < max(SIZES):
        raise ValueError("Insufficient training history")
    orders = {}
    counts = {}
    for role, period in enumerate(PERIODS):
        key = _ORIGINAL[period]
        rows = eligible[key]
        start, stop = calendar[key]
        a, b = np.searchsorted(months, [start, stop])
        counts[period] = dict(begin=start, end=stop, raw=int(b-a), available=len(rows))
        for r in range(REPEATS if period == "train" else 1):
            seed = [53, int(source == "prosper"), window, role, r]
            cap = max(SIZES) if period == "train" else LIMIT
            orders[period, r] = np.random.default_rng(seed).permutation(rows)[:cap].copy()
    return orders, counts


def _indices(source, window, n, repeat):
    if n not in SIZES or repeat not in range(REPEATS):
        raise ValueError("Invalid training size or repeat")
    orders, _ = _window(source, window)
    return {period: np.sort(orders[period, repeat][:n] if period == "train"
                            else orders[period, 0]) for period in PERIODS}


def blocks(source, window, n, repeat=0):
    """Return all four cohorts, even for single-class draws. Never resample."""
    index = _indices(source, window, n, repeat)
    X, y, _, _ = real.source_data(source)
    data = {k: c.Cohort(X[j], y[j]) for k, j in index.items()}
    if not all(np.isfinite(b.X).all() for b in data.values()):
        raise ValueError("Non-finite measurement in verified panel")
    return data


def _counts(y, groups, j):
    events = int(y[j].sum())
    return dict(n=len(j), groups=len(np.unique(groups[j])), events=events, rate=events/len(j))


def sampling_rows():
    """All train draws, including the draw for which AUC is undefined."""
    out = []
    for source, windows in WINDOWS.items():
        _, y, _, groups = real.source_data(source)
        for window in range(windows):
            orders, _ = _window(source, window)
            for n in SIZES:
                for repeat in range(REPEATS):
                    v = _counts(y, groups, orders["train", repeat][:n])
                    out.append(dict(source=source, window=window, n=n, repeat=repeat,
                                    groups=v["groups"], events=v["events"], rate=v["rate"],
                                    eligible=int(0 < v["events"] < n)))
    return out


def drift_rows():
    """Actual evaluation samples vs. the same 10k training reference in each window."""
    out = []
    for source, windows in WINDOWS.items():
        X, y, _, groups = real.source_data(source)
        for window in range(windows):
            index = _indices(source, window, max(SIZES), 0)
            _, counts = _window(source, window)
            ref = X[index["train"]]
            rate = float(y[index["train"]].mean())
            for period, j in index.items():
                v = _counts(y, groups, j)
                out.append(dict(source=source, window=window, period=period,
                                **counts[period], **v, rate_change=v["rate"] - rate,
                                **c.tm.drift(ref, X[j])))
    return out


if __name__ == "__main__":
    print(c.csv_bytes(sampling_rows()).decode("ascii"))
    print(c.csv_bytes(drift_rows()).decode("ascii"))
