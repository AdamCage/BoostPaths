"""Independent data checks. Integration tests require the four cached archives."""
from hashlib import sha256
import zipfile

import numpy as np
import pytest
from scipy.spatial import cKDTree

from research.external161 import second as panel


def require(*files):
    if not all((panel.CACHE / f).is_file() for f in files):
        pytest.skip("Prepare the 161 second panel first")


def test_reject_unknown_and_changed_file(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Unknown task"):
        panel.load("missing")
    monkeypatch.setattr(panel, "CACHE", tmp_path)
    (tmp_path / "nfdb.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        panel.load("nfdb")


def test_medians_exclude_both_validation_and_test():
    raw = np.ones((5, 7))
    raw[:, 3] = [2, 4, 100, -1, 200]
    raw[:, 6] = [4, 8, 0, 100, 200]
    raw[4, 4] = 999
    filled = panel._median_fill(raw, np.array([0, 0, 1, 2, 2]))
    np.testing.assert_array_equal(filled[:, 3], [2, 4, 100, 3, 200])
    np.testing.assert_array_equal(filled[:, 6], [4, 8, 6, 100, 200])
    np.testing.assert_array_equal(filled[:, 7:], [[0, 0], [0, 0], [0, 1], [1, 0], [0, 0]])
    assert filled[4, 4] == 999


def _check(name, counts, expected, groups):
    arrays = panel.load(name)
    x, y, test, yt, tr, val, fields = arrays
    assert all(v.dtype == np.float64 and v.ndim == 2 and np.isfinite(v).all() for v in (x, test))
    assert all(v.dtype == np.int64 and v.ndim == 1 for v in (y, yt, tr, val, fields))
    assert x.shape[1] == test.shape[1] == len(groups)
    assert len(x) == len(y) and len(test) == len(yt) and len(x)+len(test) <= 300000
    np.testing.assert_array_equal(fields, groups)
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    assert [(len(v), int(v.sum())) for v in (y[tr], y[val], yt)] == counts
    for v in (y[tr], y[val], yt):
        np.testing.assert_array_equal(np.unique(v), [0, 1])
    assert sha256(b"".join(v.tobytes() for v in arrays)).hexdigest() == expected
    return (x[tr], x[val], test), yt


def _disjoint(matrices):
    seen = set()
    for chunk in matrices:
        keys = set(map(tuple, chunk))
        assert not seen.intersection(keys)
        seen.update(keys)


def test_published_shuttle_test_and_no_overlapping_profiles():
    require("shuttle.zip")
    parts, yt = _check("shuttle", [(34148, 26851), (8537, 6625), (14500, 11478)],
                       "10bc032a357dc80101d4f9aadcd790a259108e1f4441353d3bdef8f16a5dcda0", range(8))
    with zipfile.ZipFile(panel.CACHE / "shuttle.zip") as z:
        # Digest of the independent gzip -dc output.
        assert sha256(panel._uncompress(z.read("shuttle.trn.Z"))).hexdigest() == (
            "87b24ee9fb5137e1d417659cf905d84d0e15342bbaa60770f1ae83da1a38200a")
        with z.open("shuttle.tst") as stream:
            official = np.loadtxt(stream)
    np.testing.assert_array_equal(parts[2], official[:, 1:9])
    np.testing.assert_array_equal(yt, official[:, 9] == 1)
    _disjoint(parts)


def test_fire_coordinates_and_blocks():
    require("nfdb.zip")
    parts, _ = _check("nfdb", [(136192, 64286), (33811, 17144), (42439, 22586)],
                      "2a2a5b06a453ff78fbeb79bbbfb9fbf28d7bea32925d03b21a1be88c65deb995", range(4))
    x = np.vstack(parts)
    assert np.all(x >= [1992, 1, 40, -142]) and np.all(x <= [2024, 366, 84, -50])
    assert len(np.unique(x, axis=0)) == len(x)
    _disjoint([np.floor(part[:, 2:]) for part in parts])


def test_hubble_sky_cells_pairs_and_profiles():
    require("gzh.csv.gz", "photometry.csv")
    parts, _ = _check("gzh", [(64575, 10496), (16609, 2740), (20236, 3201)],
                      "1f7f3a5eeb0c6e1ea3dd5ce144e1cf0f56c56f6009c0b1ed4aa42768ae782795",
                      [0, 1, 2, 3, 4, 5, 6, 3, 6])
    _disjoint(parts)
    raw, _, folds, sky, surveys = panel._galaxies()
    assert len(np.unique(sky, axis=0)) == len(sky)
    _disjoint([np.floor(sky[folds == k]*10) for k in range(3)])
    for k in range(3):
        assert set(surveys[folds == k]) == {"COSMOS", "AEGIS", "GEMS"}
        np.testing.assert_array_equal(parts[k][:, 7:], raw[folds == k][:, [3, 6]] <= 0)
    # Independent angular-distance check on the unit sphere.
    ra, dec = np.deg2rad(sky.T)
    xyz = np.column_stack((np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)))
    pairs = cKDTree(xyz).query_pairs(2*np.sin(np.deg2rad(1/3600)/2), output_type="ndarray")
    assert len(pairs) == 4558
    np.testing.assert_array_equal(folds[pairs[:, 0]], folds[pairs[:, 1]])
