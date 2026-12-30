"""Independent data and partition checks for 250. No model fits."""

from hashlib import sha256
from io import BytesIO
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.common250 import uci


# Shape, SHA-256 of concatenated ASCII hex digests in replication order.
EXPECTED = {
    "bayclass": ((7407, 24), "e1026393e8e4c4df6756cd2ea8f23b412f20990ca7d8ffd99728980a514c67b5"),
    "harstairs": ((2950, 24), "53ebb4ea0729c8aeb6b2f9ec1991d113df288a6b3e3af1cdb8312f383d6a70b0"),
    "roommove": ((3178, 16), "aa40cf82b9cc2c8ce7892d4cc106ec1dae4efe85efef33908dd4abaa7ccb2793"),
    "rfclutter": ((5600, 21), "f992d5213c079ea6f6cee6a8bf673990dcfd68d0fc498d1dccfd87ec3eef5d55"),
    "vestibule": ((2143, 10), "c2e4856d4e8680d3da32d4c9ef380489636ddcae6de4a6eb17db4d8318c88e19"),
    "vaflow": ((37008, 10), "f4c4e650cf43f223b5314933c01e4b3f5b6742a2e2ad34e4eb0944b385fa22ae"),
    "latencyup": ((3919, 9), "1cea545e09ce43cb2f9268b22186a8fb014562b5bc20cdd0beb6b544d0bd4c16"),
    "piractive": ((7491, 28), "cbcd38d8e9bcd471a58bd1a8be3efcaba0cf9058e616bcb68090e2cb858c1c3a"),
}


class Protocol(unittest.TestCase):
    def test_registered_source_and_field_ids(self):
        self.assertEqual(uci.TASKS, tuple(EXPECTED))
        self.assertEqual(len(set(v[0] for v in uci.SOURCES.values())), len(EXPECTED))
        for t, ((_, width), _) in EXPECTED.items():
            groups = uci.FIELD_GROUPS.get(t, range(width))
            self.assertEqual(len(groups), width)
            self.assertEqual(set(groups), set(range(max(groups)+1)))
            self.assertTrue(4 <= len(set(groups)) <= 50)
            self.assertLessEqual(width, 64)
        with self.assertRaises(ValueError):
            uci.load("not-in-panel")
        for r in (-1, 3, 0.0, False, "1"):
            with self.assertRaises(ValueError):
                uci.load("vaflow", r)

    def test_hash_failure_never_downloads_over_existing_file(self):
        with patch.object(uci, "_path") as path, patch.object(uci, "urlopen") as url:
            path.return_value.exists.return_value = True
            path.return_value.open.return_value = BytesIO(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                uci.fetch("vaflow")
            url.assert_not_called()

    def test_profile_collision_in_binary32(self):
        x = np.zeros((5, 6))
        x[:, 0] = [1., 1.+2.**-30, 2., 2., 3.]
        x[0, 1] = -0.
        p = np.array([[1, 0, 0], [2, 2, 2], [1, 0, 0], [0, 1, 0], [-1, -1, -1]])
        x, y, role = uci._finish("vaflow", x, [0, 1, 1, 0, 0], p)
        self.assertEqual(x.shape, (2, 6))
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(role[np.argsort(x[:, 0])], [[2, 2, 2], [1, 0, 0]])


@unittest.skipUnless(os.environ.get("BOOSTPATHS_250_AUDIT") == "1"
                     or all(uci._path(t).is_file() for t in uci.TASKS),
                     "Requires python -m research.common250.uci --fetch")
class SourceChecks(unittest.TestCase):
    def test_complete_plan(self):
        for task, (shape, expected) in EXPECTED.items():
            with self.subTest(task=task):
                runs = [uci.load(task)] + [uci.load(task, j) for j in (1, 2)]
                self.assertEqual(len({run[3].tobytes() for run in runs}), 3)
                check = sha256()
                for run in runs:
                    x, y, *parts = run
                    self.assertEqual(x.shape, shape)
                    self.assertTrue(x.flags.c_contiguous and np.isfinite(x).all())
                    self.assertEqual(x.dtype, np.float64)
                    for i in (0, 1, 4):
                        np.testing.assert_array_equal(run[i], runs[0][i])
                    for v in [y, *parts]:
                        self.assertEqual(v.dtype, np.int64)
                        self.assertEqual(v.ndim, 1)
                    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
                    for dt in (np.float32, np.float64):
                        z = x.astype(dt)
                        z[z == 0] = 0.
                        seen = set()
                        for idx in parts:
                            self.assertGreaterEqual(len(idx), 100)
                            self.assertEqual(set(y[idx]), {0, 1})
                            keys = set(map(bytes, z[idx]))
                            self.assertFalse(seen.intersection(keys))
                            seen.update(keys)
                    check.update(uci.digest(*run).encode("ascii"))
                self.assertEqual(check.hexdigest(), expected)

    def _no_crossing(self, phase, keys):
        stated = {}
        for role, key in zip(phase, keys, strict=True):
            self.assertEqual(stated.setdefault(key, tuple(role)), tuple(role))

    def test_pems_original_test_repeats_days(self):
        with ZipFile(uci._path("bayclass")) as z:
            hashes = [[sha256(row).digest() for row in z.open(f)] for f in ("PEMS_train", "PEMS_test")]
            self.assertEqual(len(set(hashes[0]) & set(hashes[1])), 79)
            day = np.fromstring(z.read("randperm").strip().strip(b"[]"), sep=" ", dtype=int)
            chronological = np.asarray(hashes[0] + hashes[1])[np.argsort(day)]
            np.testing.assert_array_equal(chronological[267:], chronological[:173])
            self.assertEqual(len(set(chronological[:267])), 267)
            x, y, phase = uci._bayclass(z)
        self.assertEqual(len(x), 267 * 31)
        self.assertTrue((y.reshape(-1, 31) == y[::31, None]).all())
        self._no_crossing(phase, np.repeat(np.arange(267), 31))
        for role in phase[::31].T:
            np.testing.assert_array_equal(np.flatnonzero(role == 2), np.arange(213, 267))
            for k in (0, 1):
                self.assertGreater(np.flatnonzero(role == k+1).min() - np.flatnonzero(role == k).max(), 7)

    def test_volunteer_partitions(self):
        with ZipFile(uci._path("harstairs")) as z:
            with ZipFile(BytesIO(z.read("UCI HAR Dataset.zip"))) as d:
                def concat(prefix):
                    return np.concatenate([np.loadtxt(d.open(f"UCI HAR Dataset/{k}/{prefix}_{k}.txt"))
                                           for k in ("train", "test")])
                subjects, activity = concat("subject"), concat("y")
                n = len(np.loadtxt(d.open("UCI HAR Dataset/train/y_train.txt")))
            _, y, phase = uci._harstairs(z)
        keep = np.isin(activity, [2, 3])
        self._no_crossing(phase, subjects[keep])
        np.testing.assert_array_equal(phase[:, 0] == 2, np.flatnonzero(keep) >= n)
        np.testing.assert_array_equal(y, activity[keep] == 2)

    def test_rss_windows_and_held_out_office(self):
        with ZipFile(uci._path("roommove")) as z:
            x, y, phase = uci._roommove(z)
            site = pd.read_csv(z.open("groups/MovementAAL_DatasetGroup.csv")).iloc[:, 1]
            labels = pd.read_csv(z.open("dataset/MovementAAL_target.csv")).iloc[:, 1]
            sizes = [len(pd.read_csv(z.open(f"dataset/MovementAAL_RSS_{i}.csv"))) // 4
                     for i in range(1, 315)]
        self.assertEqual(len(x), sum(sizes))
        self._no_crossing(phase, np.repeat(np.arange(314), sizes))
        np.testing.assert_array_equal(phase[:, 0] == 2, np.repeat(site.to_numpy() == 3, sizes))
        np.testing.assert_array_equal(y, np.repeat(labels.to_numpy() == 1, sizes))

    def test_spatial_strips(self):
        with ZipFile(uci._path("rfclutter")) as z:
            x, y, phase = uci._rfclutter(z)
            paths = [k.split("/") for k in sorted(z.namelist()) if k.endswith(".csv")]
        rows = [(k[2], k[3]) for k in paths if int(k[3][4:6]) not in (2, 5, 8, 11)]
        self.assertEqual(len(rows), len(x))
        self._no_crossing(phase, rows)
        self.assertEqual(len(set(rows)), 560)
        coords = np.array([int(grid[4:6]) for site, grid in rows])
        for r in phase.T:
            for a in range(3):
                self.assertEqual(set(np.asarray(y)[r == a]), {0, 1})
                for b in range(a):
                    self.assertGreater(min(abs(i - j) for i in set(coords[r == a])
                                           for j in set(coords[r == b])), 1)

    def test_non_overlapping_beacons(self):
        with ZipFile(uci._path("vestibule")) as z:
            x, y, phase = uci._vestibule(z)
            rows = pd.read_csv(z.open("raw_rssi.csv"))
        transition = {}
        for tag, block in rows.groupby("name"):
            loc, = block.locationStatus.unique()
            values = block.groupby("timestamp")[["rssiOne", "rssiTwo"]].mean().to_numpy()
            for a in values[:5*(len(values)//5)].reshape(-1, 10):
                transition[tuple(a)] = (tag, loc)
        self.assertEqual(len(transition), len(x))
        tags, labels = zip(*(transition[tuple(row)] for row in x))
        self._no_crossing(phase, tags)
        np.testing.assert_array_equal(y, np.asarray(labels) == "IN_VESTIBULE")
        for r in phase.T:
            self.assertEqual([len(set(np.asarray(tags)[r == i])) for i in range(3)], [6, 3, 3])

    def test_two_step_alignment_and_author_test_boundary(self):
        from scipy.io import loadmat

        with ZipFile(uci._path("vaflow")) as z:
            m = loadmat(BytesIO(z.read("traffic_dataset.mat")))
            x, y, phase = uci._vaflow(z)
        stream = np.vstack([v[:, 9].toarray().ravel() for a in ("tra_X_tr", "tra_X_te") for v in m[a][0]])
        truth = np.hstack((m["tra_Y_tr"], m["tra_Y_te"])).T
        np.testing.assert_array_equal(truth[:-2], stream[2:])
        self.assertFalse(np.array_equal(truth[:-1], stream[1:]))
        np.testing.assert_array_equal(y, (truth[::2] > stream[::2]).ravel())
        self.assertTrue((x >= 0).all() and (x <= 1).all())
        idx = np.repeat(np.arange(0, len(stream), 2), 36)
        for r in phase.T:
            self.assertTrue((idx[r == 2] - 11 >= 1261).all())
            self.assertTrue((idx[(r == 0) | (r == 1)] < 1261).all())
            for k in (0, 1):
                self.assertGreater(idx[r == k + 1].min() - 11, idx[r == k].max())

    def test_historical_median_and_final_machine(self):
        with ZipFile(uci._path("latencyup")) as z:
            x, y, phase = uci._latencyup(z)
            with ZipFile(BytesIO(z.read("TATDescriptionDataset.zip"))) as data:
                filename = "TATDescriptionDataset/RasberryPi.csv"
                latency = pd.read_csv(data.open(filename))["Execution Time"].to_numpy()
        past = np.lib.stride_tricks.sliding_window_view(latency[:-4], 9)
        np.testing.assert_array_equal(x[-988:], past[:, ::-1])
        np.testing.assert_array_equal(y[-988:], latency[12:] > np.sort(past, axis=1)[:, 4])
        self.assertTrue(np.all(phase[-988:] == 2))
        self.assertFalse(np.any(phase[:-988] == 2))

    def test_duplicated_archive_counts_once(self):
        with ZipFile(uci._path("piractive")) as z:
            a = pd.read_csv(z.open("pirvision_office_dataset1.csv"))
            pd.testing.assert_frame_equal(a, pd.read_csv(z.open("pirvision_office_dataset2.csv")))
            x, y, phase = uci._piractive(z)
        np.testing.assert_array_equal(x, a.iloc[:, 4::2])
        np.testing.assert_array_equal(y, a.Label.isin((1, 3)))
        dates = pd.to_datetime(a.Date + " " + a.Time)
        for r in phase.T:
            for k in (0, 1):
                self.assertGreater(dates[r == k + 1].min() - dates[r == k].max(),
                                   pd.Timedelta(seconds=604))


if __name__ == "__main__":
    unittest.main()
