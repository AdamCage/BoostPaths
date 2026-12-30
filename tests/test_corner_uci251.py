"""Independent source and split checks for the external component of study 251."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from research.corner251 import uci


EXPECTED = {
    "moving": ((5823, 12), "c4c5d203583dfe76a567cb5daa62430fd8c7bc08add3dea1549a4b1229ea401d"),
    "calevent": ((3994, 9), "313badcc28b18a07e4768af90e64f846e3786534eba6aa6ca84dcaa9214845e9"),
    "tagmotion": ((3697, 12), "d8ddb77b2d8f5e6f9fca22989cc7efc19b3c3968258c6f7f293f144d765a5704"),
    "kitchen": ((33916, 9), "9fe284d19bd4abd55f9f4f8374ac42da8f4bdba21e35d2afd51db17595704bd0"),
    "cycling": ((2400, 60), "bd645518d61b498839c2eb1bf8aa853458ccc69e4c68afc1ef8ef3a6822a42e8"),
    "zonedemand": ((14701, 12), "484f8f7b07a87734bb65754507c7f3789f1bd316aec35c40eadff7a673d64666"),
    "oiltemp": ((14154, 15), "56be678c972c1c8a0e28f34fe38495459165108fe070e33e7b05b6128fa219e4"),
    "nyctoll": ((5579, 13), "aeef1ec8b98ed0b8467439bff4d5d25a9262d63c13b034206bfaf267e5634345"),
    "bothscore": ((2639, 16), "5b7644cd5faaba39b30fed47192391ce26c46d72796183c152ade4b359a65627"),
}


class Design(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(list(EXPECTED), list(uci.TASKS))
        self.assertCountEqual([p for v in uci.FILES.values() for p in v], list(uci.SOURCES))
        for t, ((n, p), _) in EXPECTED.items():
            groups = uci.FIELD_GROUPS.get(t, range(p))
            self.assertEqual(p, len(groups))
            self.assertEqual(set(groups), set(range(max(groups)+1)))
            self.assertGreaterEqual(len(set(groups)), 4)
            self.assertGreaterEqual(n, 900)

    def test_invalid_queries(self):
        with self.assertRaises(ValueError):
            uci.load("not-an-id")
        for rep in (-1, 3, 0., True, "2", None):
            with self.assertRaises(ValueError):
                uci.load("kitchen", rep)

    def test_bad_cache_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as dest, patch.object(uci, "CACHE", Path(dest)):
            p, = uci._paths("moving")
            p.write_bytes(b"corrupt")
            with patch.object(uci, "urlopen") as download:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    uci.fetch("moving")
                download.assert_not_called()
            self.assertEqual(p.read_bytes(), b"corrupt")

    def test_collision_at_single_precision(self):
        x = np.zeros((5, 6))
        x[:, 0] = [1., 1.+2.**-30, 2., 2., 3.]
        x[0, 1] = -0.
        p = np.array([[1, 0, 0], [2, 2, 2], [1, 0, 0], [0, 1, 0], [-1, -1, -1]])
        x, y, role = uci._finish("moving", x, [0, 1, 1, 0, 0], p)
        self.assertEqual(x.shape, (2, 6))
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(role[np.argsort(x[:, 0])], [[2, 2, 2], [1, 0, 0]])


@unittest.skipUnless(os.getenv("BOOSTPATHS_251_AUDIT") == "1"
                     or all((uci.CACHE / f).is_file() for f in uci.SOURCES),
                     "Requires python -m research.corner251.uci --fetch")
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

    def test_groups_by_robot_design(self):
        import gzip

        with ZipFile(uci._paths("moving")[0]) as z:
            x, y, phase = uci._moving(z)
            d = pd.read_csv(gzip.open(z.open("move.data.gz")), header=None)
        ix = np.flatnonzero(d.groupby(0).cumcount() >= 3)
        np.testing.assert_array_equal(y, d[18].iloc[ix] == 3)
        np.testing.assert_array_equal(x.iloc[:, 6:], d.iloc[ix-3, 5:11])
        self.assertTrue(pd.DataFrame(phase).groupby(d[1].to_numpy()[ix]).nunique().eq(1).all().all())

    def test_calit2_is_only_building_counts(self):
        class Filter:
            def open(self, name):
                self_check.assertIn(name, {"CalIt2.data", "CalIt2.events"})
                return z.open(name)
        self_check = self
        with ZipFile(uci._paths("calevent")[0]) as z:
            x, y, phase = uci._events(Filter())
        self.assertEqual(len(y), 5040-2)
        self.assertEqual(y.sum(), 177)
        for p in phase.T:
            for a in range(2):
                self.assertGreater(np.flatnonzero(p == a+1).min()-np.flatnonzero(p == a).max(), 48+2)

    def test_tag_users(self):
        with ZipFile(uci._paths("tagmotion")[0]) as z:
            x, _, phase = uci._tagmotion(z)
        people = x.index.get_level_values(0).str[0]
        self.assertTrue(np.all(phase[people == "E"] == 2))
        for p in phase.T:
            self.assertEqual([len(set(people[p == k])) for k in range(3)], [3, 1, 1])

    def test_sport_subjects(self):
        _, y, a, b, c = uci.load("cycling")
        self.assertEqual([len(a), len(b), len(c)], [1200, 600, 600])
        self.assertEqual([y[k].sum() for k in (a, b, c)], [480, 240, 240])

    def test_future_measurement_alignment(self):
        with ZipFile(uci._paths("kitchen")[0]) as z:
            first = pd.read_csv(z.open("household_power_consumption.txt"), sep=";", nrows=156)
            x, y, _ = uci._kitchen(z)
        self.assertEqual(first.Time.iat[36], "18:00:00")
        np.testing.assert_allclose(x[0, 2:], first.iloc[36:96, 2:].mean())
        self.assertEqual(y[0], first.Sub_metering_1.iloc[96:156].sum() > 0)

    def test_ett_forecast_boundary(self):
        path, = uci._paths("oiltemp")
        temp = pd.read_csv(path).OT.to_numpy()
        x, y, phase = uci._oiltemp(path)
        np.testing.assert_array_equal(x[:, 13], temp[:len(x)])
        np.testing.assert_array_equal(y, temp[30:30+len(x)] > x[:, 6])
        for p in phase.T:
            self.assertEqual(np.flatnonzero(p == 2).min(), 16*720)
            for a in (0, 1):
                self.assertGreater(np.flatnonzero(p == a+1).min()-np.flatnonzero(p == a).max(), 54)

    def test_premier_earlier_games_only(self):
        x, y, phase = uci._bothscore(uci._paths("bothscore"))
        self.assertTrue(np.all(np.asarray(x)[:, [7, 15]] >= 5))
        self.assertTrue(np.all(np.asarray(x)[:, [7, 15]] < 38))
        self.assertTrue(np.all(np.diff(phase, axis=0) >= 0))
        self.assertEqual(len(y), 2639)


if __name__ == "__main__":
    unittest.main()
