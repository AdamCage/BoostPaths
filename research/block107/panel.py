"""107. Spatial transfer on the six geographic tables from 106, without model fits."""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.preprocessing import OneHotEncoder

from research.holdout100 import panel as small
from research.hybrid071.data import _profile_keys
from research.large102 import panel as large


SEED = 107011
_AXES = {
    "waterpoint": ("lat_deg", "lon_deg"),
    "firebrigade": ("easting_rounded", "northing_rounded"),
    "tornado": ("slat", "slon"),
    "junction": ("lat", "long"),
    "altfuel": ("LATITUDE", "LONGITUDE"),
    "sftrees": ("latitude", "longitude"),
}


def tasks() -> list[str]:
    return list(_AXES)


def _schema(task):
    if task not in _AXES:
        raise ValueError(f"Unknown spatial task: {task}")
    if task in small.tasks():
        s = small._SOURCES[task]
        return tuple(k for k in s.features if k not in s.categorical), s.categorical, ()
    s = large._SOURCES[task]
    return s.numeric, s.nominal, s.keys


def spatial_columns(task: str) -> tuple[int, int]:
    """Latitude then longitude, except London where these are easting then northing."""
    numeric, _, _ = _schema(task)
    a, b = _AXES[task]
    return numeric.index(a), numeric.index(b)


def _prepare(task):
    if task in small.tasks():
        frame, y = small._prepare(task)
        if len(frame) != small._SOURCES[task].rows:
            raise ValueError(f"{task}: changed sample size")
        return frame, y
    s = large._SOURCES[task]
    frame = large._sample(large._prepare(task, large._read(s)))
    # Both selected sources in 102 use string equality for the positive class.
    y = (frame[s.outcome] == s.positive).to_numpy(dtype=np.int8)
    return frame, y


def _cells(xy):
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or not len(xy):
        raise ValueError("Invalid spatial coordinates")
    cuts = np.quantile(xy, [.2, .4, .6, .8], axis=0, method="linear")
    i, j = (np.searchsorted(edge, x, side="right") for edge, x in zip(cuts.T, xy.T))
    return 5*i + j


def _partition(cells, groups, seed):
    """Keep the test cells intact and purge any linked observations outside them."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(cells))
    if len(order) < 2:
        raise ValueError("Need at least two occupied cells")
    cumulative = np.cumsum(np.bincount(cells)[order])[:-1]
    count = 1 + np.argmin(np.abs(cumulative - len(cells)/4))
    test = np.isin(cells, order[:count])
    linked = np.isin(groups, groups[test])
    train = ~test & ~linked
    if not train.any():
        raise ValueError("Empty training set after spatial exclusion")
    return rng.permutation(np.flatnonzero(train)), rng.permutation(np.flatnonzero(test))


def _design(task, frame, y, seed):
    numeric, nominal, keys = _schema(task)
    x = frame[list(numeric)].to_numpy(dtype=np.float64)
    cells = _cells(x[:, spatial_columns(task)])
    groups = large._components(frame, (numeric + nominal, *keys))
    tr, te = _partition(cells, groups, seed)
    if nominal:
        fields = frame[list(nominal)]
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(fields.iloc[tr])
        x = np.column_stack((x, encoder.transform(fields)))
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    if any(np.isin(a[te], a[tr]).any() for a in (cells, groups, _profile_keys(x))):
        raise ValueError("Overlapping cell, source component or encoded profile")
    if any(not np.array_equal(np.unique(y[i]), [0, 1]) for i in (tr, te)):
        raise ValueError("Missing class in fixed split")
    return x, tr, te, cells


def load_split(task: str, seed: int = SEED):
    if task not in _AXES:
        raise ValueError(f"Unknown spatial task: {task}")
    frame, y = _prepare(task)
    x, train, test, _ = _design(task, frame, y, seed)
    return x[train], y[train], x[test], y[test]


def _positions(task, xy):
    if task == "firebrigade":
        return xy / 1000.0  # metres to kilometres
    lat, lon = np.deg2rad(xy.T)
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def _km(task, distances):
    if task == "firebrigade":
        return distances
    return 2 * 6371.0 * np.arcsin(np.clip(distances/2, 0, 1))


def nearest_km(task, train_xy, test_xy):
    """Distance from each test site to its nearest training site in physical space."""
    distances, _ = cKDTree(_positions(task, train_xy)).query(_positions(task, test_xy))
    return _km(task, distances)


def diagnostics(task):
    """Compare outer splits only. The common radius is descriptive and never a feature."""
    original, seed = (small, 100011) if task in small.tasks() else (large, 102011)
    train, _, test, _ = original.load_split(task, seed)
    cols = spatial_columns(task)
    before = nearest_km(task, train[:, cols], test[:, cols])
    frame, y = _prepare(task)
    x, tr, te, cells = _design(task, frame, y, SEED)
    xy = x[:, cols]
    after = nearest_km(task, xy[tr], xy[te])
    radius = np.median(nearest_km(task, np.median(xy, axis=0, keepdims=True), xy))
    return dict(task=task, rows=len(x), train=len(tr), test=len(te),
                purged=len(x)-len(tr)-len(te), features=x.shape[1],
                occupied=len(np.unique(cells)), held=np.unique(cells[te]).tolist(),
                radius_km=float(radius), before_km=np.quantile(before, [.1, .5]).tolist(),
                after_km=np.quantile(after, [.1, .5]).tolist(),
                relative_before=float(np.median(before) / radius),
                relative_after=float(np.median(after) / radius),
                ratio=float(np.median(after) / np.median(before)))


if __name__ == "__main__":
    import json

    for name in tasks():
        print(json.dumps(diagnostics(name)))
