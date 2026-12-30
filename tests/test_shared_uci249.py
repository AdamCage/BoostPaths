"""Independent data and partition checks for 249. No model fits."""

from hashlib import sha256
from io import BytesIO
import os
import re
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.shared249 import uci


# Shape, SHA-256 of concatenated ASCII hex digests in replication order.
EXPECTED = {
    "gasstim": ((177749, 10), "8a341c4f034b05e26e454dc346011429e737973abdf78566e206155dfe314932"),
    "stadium": ((23612, 9), "de18bdc4407d60daaec4873c613cfaab73eaceface2bfe2e2cb8eff0d61b8aa2"),
    "penupper": ((6240, 12), "f60a2c3dbf9c805299907a19082485a13cbaec4d6ea82f6b14253abf366fbb16"),
    "scitos": ((5051, 24), "9702604b6cf712549c9b557782be1e168ec3d2aa4ac032d37d555d384b61094c"),
    "arabiczero": ((8693, 39), "8621e6d95d8da7607c5035945680a47a17ba99c929dd3bb917788531dfc69beb"),
    "gestrest": ((9901, 18), "ff0ebaecdac03829e7529ec319d7e02a25e81e25897c74cad9771bc704dfd495"),
    "cargodelay": ((3942, 11), "714392d7166b87bb2523f95d76d9ecf501f4bdc952704fb71c3de371fc60a143"),
    "weeksale": ((17842, 7), "3e6f7a2392e03044f2632cc3c545f07f41413bac7252bad1c243c9ea3e41b9cf"),
    "valve": ((2205, 14), "384fa3cf7f5dab682d5d6839e2ce4252a3a6cead04f38f7f8d3965bf843c7282"),
}


class Protocol(unittest.TestCase):
    def test_registered_source_and_field_ids(self):
        self.assertEqual(uci.TASKS, tuple(EXPECTED))
        self.assertEqual(len(set(v[0] for v in uci.SOURCES.values())), len(EXPECTED))
        for t, ((_, width), _) in EXPECTED.items():
            groups = uci.FIELD_GROUPS.get(t, range(width))
            self.assertEqual(len(groups), width)
            self.assertEqual(set(groups), set(range(max(groups)+1)))
            self.assertGreaterEqual(len(set(groups)), 5)
        with self.assertRaises(ValueError):
            uci.load("not-in-panel")
        for r in (-1, 3, 0.0, False, "1"):
            with self.assertRaises(ValueError):
                uci.load("weeksale", r)

    def test_hash_failure_never_downloads_over_existing_file(self):
        with patch.object(uci, "_path") as path, patch.object(uci, "urlopen") as url:
            path.return_value.exists.return_value = True
            path.return_value.open.return_value = BytesIO(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                uci.fetch("weeksale")
            url.assert_not_called()

    def test_profile_collision_in_binary32(self):
        x = np.zeros((5, 6))
        x[:, 0] = [1., 1.+2.**-30, 2., 2., 3.]
        x[0, 1] = -0.
        p = np.array([[1, 0, 0], [2, 2, 2], [1, 0, 0], [0, 1, 0], [-1, -1, -1]])
        x, y, role = uci._finish("weeksale", x, [0, 1, 1, 0, 0], p)
        self.assertEqual(x.shape, (2, 6))
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(role[np.argsort(x[:, 0])], [[2, 2, 2], [1, 0, 0]])


@unittest.skipUnless(os.environ.get("BOOSTPATHS_249_AUDIT") == "1"
                     or all(uci._path(t).is_file() for t in uci.TASKS),
                     "Requires python -m research.shared249.uci --fetch")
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

    def _whole(self, phase, keys):
        observed = {}
        for role, key in zip(phase, keys, strict=True):
            self.assertEqual(observed.setdefault(key, tuple(role)), tuple(role))

    def test_only_active_intervals_and_whole_dates(self):
        with ZipFile(uci._path("gasstim")) as z:
            meta = pd.read_csv(z.open("HT_Sensor_metadata.dat"), sep=r"\s+").set_index("id")
            with ZipFile(BytesIO(z.read("HT_Sensor_dataset.zip"))) as nested:
                a = pd.read_csv(nested.open("HT_Sensor_dataset.dat"), sep=r"\s+")
            x, y, phase = uci._gasstim(z)
        a = a.join(meta, on="id")
        ok = (a["class"] != "background") & (a.time * 60 >= 1) & ((a.dt - a.time) * 60 > 1)
        a = a.loc[ok & ~a.duplicated(["id", "time"], keep=False)]
        self.assertEqual(a.id.nunique(), 69)
        np.testing.assert_array_equal(x, a.iloc[:, 2:12])
        np.testing.assert_array_equal(y, a["class"] == "wine")
        self._whole(phase, a.date)
        t = pd.to_datetime(a.date, format="%m-%d-%y") + pd.to_timedelta(a.t0 + a.time, unit="h")
        for role in phase.T:
            self.assertEqual(a.id[role == 2].nunique(), 24)
            for k in (0, 1):
                self.assertGreater(t[role == k+1].min() - t[role == k].max(), pd.Timedelta("3h"))

    def test_vehicle_counts_and_game_ends(self):
        with ZipFile(uci._path("stadium")) as z:
            x, y, phase = uci._stadium(z)
            d = pd.read_csv(z.open("Dodgers.data"), header=None)
            events = pd.read_csv(z.open("Dodgers.events"), encoding="latin-1", header=None)
        t = pd.to_datetime(d[0], format="%m/%d/%Y %H:%M")
        windows = np.lib.stride_tricks.sliding_window_view(d[1].to_numpy(), 7)[::2]
        ok = (windows >= 0).all(axis=1)
        np.testing.assert_array_equal(x[:, :7], windows[ok, ::-1])
        now = t[6::2].iloc[ok]
        ends = pd.to_datetime(events[0] + " " + events[2], format="%m/%d/%y %H:%M:%S")
        expected = np.zeros(len(now), bool)
        for end in ends:
            expected |= ((now >= end) & (now < end + pd.Timedelta("1h"))).to_numpy()
        np.testing.assert_array_equal(y, expected)
        for role in phase.T:
            for k in (0, 1):
                self.assertGreater(now[role == k+1].min() - now[role == k].max(), pd.Timedelta("1h"))

    def test_gesture_clips_and_writers(self):
        with ZipFile(uci._path("penupper")) as z:
            _, _, phase = uci._penupper(z)
            tokens = [line.split() for line in z.read("ujipenchars2.txt").decode().splitlines()
                      if line.startswith("WORD ")]
        writers = [w.split("-")[0] for _, char, w in tokens if char.isascii() and char.isalpha()]
        self._whole(phase, writers)
        self.assertEqual(len(set(writers)), 60)
        np.testing.assert_array_equal(phase[:, 0] == 2, [w.startswith("tst_") for w in writers])
        with ZipFile(uci._path("gestrest")) as z:
            _, _, phase = uci._gestrest(z)
            videos = [vid for vid in ("a1", "a2", "a3", "b1", "b3", "c1", "c3")
                      for _ in range(len(pd.read_csv(z.open(vid + "_raw.csv"), encoding="latin-1")))]
        self._whole(phase, videos)
        np.testing.assert_array_equal(phase[:, 0] == 2, [v.startswith("c") for v in videos])

    def test_no_repeated_utterances(self):
        with ZipFile(uci._path("arabiczero")) as z:
            _, y, phase = uci._arabiczero(z)
            for file, test, stride in (("Train", False, 660), ("Test", True, 220)):
                blocks = re.split(rb"\n\s*\n", z.read(file + "_Arabic_Digit.txt").strip())
                observed = y[(phase[:, 0] == 2) == test]
                self.assertEqual(len(observed), len(set(blocks)))
                self.assertEqual(observed.sum(), len(set(blocks[:stride])))

    def test_planned_only_and_grouped(self):
        with ZipFile(uci._path("cargodelay")) as z:
            x, y, phase = uci._cargodelay(z)
            d = pd.read_csv(z.open("c2k_data_comma.csv"), na_values="?").dropna(subset=["nr"])
        self.assertTrue(all(c.endswith(("_p", "_hops")) or c == "legs" for c in x.columns))
        np.testing.assert_array_equal(y, d.o_dlv_e > d.o_dlv_p)
        self._whole(phase, d.o_dep_1_place)
        with ZipFile(uci._path("valve")) as z:
            _, y, phase = uci._valve(z)
            d = pd.read_csv(z.open("profile.txt"), header=None, sep=r"\s+")
        np.testing.assert_array_equal(y, d[1] != 100)
        self._whole(phase, map(tuple, d[[0, 2, 3]].to_numpy()))

    def test_lag_and_forecast_do_not_straddle_phases(self):
        with ZipFile(uci._path("scitos")) as z:
            x, y, phase = uci._scitos(z)
            d = pd.read_csv(z.open("sensor_readings_24.data"), header=None)
        np.testing.assert_array_equal(x, d.iloc[:-9, :-1])
        np.testing.assert_array_equal(y, d.iloc[9:, -1] == "Move-Forward")
        for role in phase.T:
            for k in (0, 1):
                self.assertGreater(np.flatnonzero(role == k+1).min(),
                                   np.flatnonzero(role == k).max() + 9 + 90)
        with ZipFile(uci._path("weeksale")) as z:
            x, y, phase = uci._weeksale(z)
            d = pd.read_csv(z.open("Sales_Transactions_Dataset_Weekly.csv"))
        for week in range(6, 52):
            idx = x[:, -1] == week
            cols = [f"W{week - i}" for i in range(1, 7)]
            np.testing.assert_array_equal(x[idx, :-1], d[cols])
            np.testing.assert_array_equal(y[idx], d[f"W{week}"] > 0)
        for role in phase.T:
            for k in (0, 1):
                self.assertGreater(x[role == k+1, -1].min() - x[role == k, -1].max(), 6)


if __name__ == "__main__":
    unittest.main()
