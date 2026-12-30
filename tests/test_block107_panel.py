"""Verify spatial separation, group exclusion and covariate-only cell selection."""

from hashlib import sha256
import os

import numpy as np
import pandas as pd
import pytest

from research.block107 import panel as p


_FROZEN = {
    "waterpoint": (15082, 4918, 59,
                   "35354d60f49f354ce88d976303aa191b8d711726c02d60ef935badeac9101761"),
    "firebrigade": (5073, 1667, 19,
                    "bb986a61b28ce615d4ea7406fcb7bd121a77129431308899e88375b49cf16a52"),
    "tornado": (9532, 2926, 7,
                "f9e60c9db9f2d939baf635dfef8203a3fb99919e6ab21638d36b6856c2559cd3"),
    "junction": (7559, 2999, 8,
                 "a14c0912d5a6de741a2fdc0f356b067c36a8789c4dfbc908366cba80343fade2"),
    "altfuel": (44108, 15313, 10,
                "e7680cad4cec41a015aee0c71de5acdbef9c28278440a34372c1d1e2e07916dd"),
    "sftrees": (88315, 31281, 29,
                "4158160eb43512f9882f0cf44ddfd0f8158e4077b98ec8376a1e7f031b3b1840"),
}


def test_registered_axes_and_unknown_task():
    assert p.tasks() == list(_FROZEN)
    assert [p.spatial_columns(t) for t in p.tasks()] == [
        (0, 1), (3, 4), (3, 4), (0, 1), (0, 1), (0, 1)
    ]
    for task in ("jfk", "museum", "unknown"):
        with pytest.raises(ValueError, match="Unknown spatial"):
            p.load_split(task, p.SEED)
        with pytest.raises(ValueError, match="Unknown spatial"):
            p.spatial_columns(task)


def test_quantile_boundaries_and_empty_training():
    values = np.arange(6)
    xy = np.column_stack((values, values))
    np.testing.assert_array_equal(p._cells(xy), [0, 6, 12, 18, 24, 24])
    with pytest.raises(ValueError, match="coordinates"):
        p._cells(np.array([[np.inf, 1]]))
    with pytest.raises(ValueError, match="occupied"):
        p._partition(np.zeros(6, dtype=int), values, p.SEED)
    with pytest.raises(ValueError, match="Empty training"):
        p._partition(values, np.zeros(6, dtype=int), p.SEED)


def test_connected_sites_across_cells_purge_training_side_only():
    # 6 points form one chain across three cells via equal coordinates or addresses.
    frame = pd.DataFrame(dict(lat=[0, 0, 1, 1, 2, 2, 3, 4], lon=0,
                              site=["a", "b", "b", "c", "c", "d", "e", "f"]))
    groups = p.large._components(frame, (("lat", "lon"), ("site",)))
    cells = frame.lat.to_numpy()
    # Make the linked cells the held cell and two others regardless of the seed.
    order = np.random.default_rng(p.SEED).permutation(5)
    tr, te = p._partition(order[cells], groups, p.SEED)
    assert sorted(te) == [0, 1]
    assert sorted(tr) == [6, 7]
    assert not set(groups[tr]).intersection(groups[te])


def test_labels_unseen_categories_and_repeated_coordinates():
    lat, lon = np.indices((10, 10)).reshape(2, -1)
    frame = pd.DataFrame(dict(lat=lat.repeat(2), long=lon.repeat(2), year_completed=2020,
                              approaches=3, driveways=2, functional_class="seen"))
    y = np.tile([0, 1], 100).astype(np.int8)
    x, tr, te, cells = p._design("junction", frame, y, p.SEED)
    assert x.shape == (200, 6)
    assert set(tr).isdisjoint(te) and len(tr)+len(te) == 200
    assert sorted(set(cells[te])) == [0, 1, 2, 6, 11, 16]
    assert not set(cells[tr]).intersection(cells[te])
    frame.loc[te, "functional_class"] = "new"
    z, tr2, te2, _ = p._design("junction", frame, 1-y, p.SEED)
    np.testing.assert_array_equal(tr2, tr)
    np.testing.assert_array_equal(te2, te)
    np.testing.assert_array_equal(z[tr], x[tr])
    assert z.shape == x.shape and np.all(z[te, -1] == 0)
    with pytest.raises(ValueError, match="Missing class"):
        p._design("junction", frame, 0*y, p.SEED)


def test_distances_in_km_including_the_date_line():
    train = np.array([[0., 0.], [0., -179.]])
    test = np.array([[0., 179.], [1., 0.], [0., 0.]])
    distances = p.nearest_km("junction", train, test)
    np.testing.assert_allclose(distances, np.deg2rad([2., 1., 0.])*6371)
    distances = p.nearest_km("firebrigade", train[:1], np.array([[300., 400.]]))
    np.testing.assert_allclose(distances, [.5])


def _digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_107_AUDIT") != "1", reason="needs six public files")
@pytest.mark.parametrize("task", _FROZEN)
def test_real_splits_and_source_keys(task):
    frame, y = p._prepare(task)
    x, tr, te, cells = p._design(task, frame, y, p.SEED)
    n, m, d, checksum = _FROZEN[task]
    assert (len(tr), len(te), x.shape[1]) == (n, m, d)
    assert _digest(x[tr], y[tr], x[te], y[te]) == checksum
    assert _digest(*p.load_split(task, p.SEED)) == checksum
    assert x.dtype == np.float64 and y.dtype == np.int8
    assert set(y[tr]) == set(y[te]) == {0, 1}
    assert np.isfinite(x).all()
    assert not np.isin(p._profile_keys(x[tr]), p._profile_keys(x[te])).any()
    assert not np.isin(cells[tr], cells[te]).any()
    np.testing.assert_array_equal(np.flatnonzero(np.isin(cells, cells[te])), np.sort(te))
    np.testing.assert_array_equal(x[:, p.spatial_columns(task)], frame[list(p._AXES[task])])
    for key in (p._AXES[task], *p._schema(task)[2]):
        index = pd.MultiIndex.from_frame(frame[list(key)])
        assert not index[tr].isin(index[te]).any()
    assert len(frame)-n-m == {"sftrees": 404, "altfuel": 9}.get(task, 0)
