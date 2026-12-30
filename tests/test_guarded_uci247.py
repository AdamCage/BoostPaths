"""Independent partition and target checks for the UCI panel. No model fits."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.guarded247 import uci


# SHA256 of three concatenated ASCII hex digests, in replication order.
EXPECTED = {
    "anuran": ((7195, 22), "63fe489090132c829bb6ab37f1198a57ff196e12b92ec984eec31c4602476b40"),
    "avila": ((20867, 5), "95ff92139e3faa2a30dbfdd7d055ce333aac55b10c1f327cf16b4d5fd9ce0c90"),
    "seoulbias": ((7538, 20), "901317191a15370a245252482a2cc186419f0a1d84503e18af44687b4162485e"),
    "brumpark": ((29176, 7), "fb6b4280e4be93652d58d750f8d88ba8782fe96b390a174e11b4f76dde107f8e"),
    "tetouan": ((51696, 12), "8022a14e866de957c28bf250f0d46e241e2a248bbafc94902dd62c75dd19c289"),
    "cobot": ((7251, 18), "5e5b998deab554d93ec67804e1d921098c147fb5a9d5edf4161dbc62b2fde7a9"),
    "roomcount": ((9912, 15), "7a22fe2fa257714bcfaf466cdfc23b3f85d866e8d71ff51c3172ac22580ff24a"),
    "wifiloc": ((1800, 7), "d613869ef8c4f02106700ae50fda658993b73e217a85753ff4e007ceb6114b58"),
    "glove": ((77224, 13), "2329c1099f9076be1e3120b7efff28f56cfed3f7bfd557860a95249bdadc6be6"),
}


class Protocol(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(uci.TASKS, tuple(EXPECTED))
        self.assertEqual(len({v[0] for v in uci.SOURCES.values()}), len(uci.TASKS))
        with self.assertRaises(ValueError):
            uci.load("not-in-panel")
        for r in (-1, 3, 0.0, False, "1"):
            with self.assertRaises(ValueError):
                uci.load("anuran", r)

    def test_no_overwrite(self):
        with TemporaryDirectory() as folder, patch.object(uci, "CACHE", Path(folder)), \
                patch.object(uci, "urlopen") as url:
            file = Path(folder) / "406.zip"
            file.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                uci.fetch("anuran")
            url.assert_not_called()
            self.assertEqual(file.read_bytes(), b"broken")

    def test_embargo_all_boundaries(self):
        start = pd.date_range("2020-01-01", periods=12)
        cuts = ["2020-01-03", "2020-01-05", "2020-01-07"]
        p = uci._time(start, start + pd.Timedelta(days=1), cuts, "2020-01-09")
        np.testing.assert_array_equal(np.flatnonzero((p == -1).all(1)), [1, 3, 5, 7])
        np.testing.assert_array_equal(p[4], [1, 1, 0])
        self.assertTrue((p[8:] == 2).all())

    def test_cross_replication_profile_collision(self):
        a = np.array([[1., 0., 0., 0.], [1. + 2.**-30, -0., 0., 0.],
                      [2., 0., 0., 0.], [2., 0., 0., 0.]])
        roles = np.array([[1, 0, 0], [2, 2, 2], [1, 0, 0], [0, 1, 0]])
        x, y, p = uci._finish("anuran", a, [0, 1, 1, 0], roles)
        self.assertEqual(x.shape, (2, 4))
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(p[np.argsort(x[:, 0])], [[2, 2, 2], [1, 0, 0]])


@unittest.skipUnless(all(uci._path(t).is_file() for t in uci.TASKS),
                     "Requires python -m research.guarded247.uci --fetch")
class SourceChecks(unittest.TestCase):
    def test_arrays(self):
        for task, (shape, expected) in EXPECTED.items():
            runs = [uci.load(task)] + [uci.load(task, replication=j) for j in (1, 2)]
            self.assertEqual(len({v[3].tobytes() for v in runs}), 3)
            check = sha256()
            for run in runs:
                x, y, *parts = run
                self.assertEqual(x.shape, shape)
                self.assertEqual(x.dtype, np.float64)
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue(x.flags.c_contiguous)
                for i in (0, 1, 4):
                    np.testing.assert_array_equal(run[i], runs[0][i])
                for a in (y, *parts):
                    self.assertEqual(a.ndim, 1)
                    self.assertEqual(a.dtype, np.int64)
                np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
                for dt in (np.float32, np.float64):
                    z = x.astype(dt)
                    z[z == 0] = 0.
                    seen = set()
                    for p in parts:
                        self.assertGreaterEqual(len(p), 100)
                        self.assertEqual(set(y[p]), {0, 1})
                        keys = {row.tobytes() for row in z[p]}
                        self.assertFalse(seen & keys, task)
                        seen.update(keys)
                check.update(uci.digest(*run).encode("ascii"))
            self.assertEqual(check.hexdigest(), expected, task)

    def _no_shared_group(self, task, groups, response):
        with ZipFile(uci._path(task)) as z:
            _, target, phase = uci._READ[task](z)
        np.testing.assert_array_equal(target, response)
        for column in phase.T:
            previous = set()
            for j in range(3):
                here = set(groups[column == j])
                self.assertTrue(here and not here & previous)
                previous.update(here)

    def test_grouped_sources(self):
        with ZipFile(uci._path("anuran")) as z:
            d = pd.read_csv(z.open("Frogs_MFCCs.csv"))
        self._no_shared_group("anuran", d.RecordID, d.Family == "Leptodactylidae")
        with ZipFile(uci._path("avila")) as z:
            docs = [pd.read_csv(z.open(f"avila/avila-{k}.txt"), header=None) for k in ("tr", "ts")]
        def page(q):
            return pd.MultiIndex.from_frame(q.iloc[:, :3])
        self.assertEqual(page(docs[0]).isin(page(docs[1])).sum(), 10424)
        d = pd.concat(docs, ignore_index=True)
        self._no_shared_group("avila", page(d), d[10] == "A")

    def _chronology(self, phase, start, stop):
        for col in phase.T:
            for j in (0, 1):
                self.assertLess(stop[col == j].max(), start[col == j + 1].min())

    def test_weather_and_energy_horizons(self):
        with ZipFile(uci._path("tetouan")) as z:
            p = pd.read_csv(z.open(z.namelist()[0]))
            x, y, phase = uci._tetouan(z)
        stamp = pd.to_datetime(p.DateTime)
        series = pd.Series(p.iloc[:, 6].to_numpy(), index=stamp)
        expected = series.shift(freq="-24h").reindex(series.index)
        np.testing.assert_array_equal(y, (expected > series).iloc[:-144])
        np.testing.assert_array_equal(x[:, :8], p.iloc[:-144, 1:])
        self._chronology(phase, stamp.iloc[:-144], stamp.iloc[144:])
        with ZipFile(uci._path("seoulbias")) as z:
            p = pd.read_csv(z.open(z.namelist()[0]))
            x, y, phase = uci._seoul(z)
        q = p.drop(columns=["Solar radiation", "Next_Tmin"]).dropna()
        d = pd.to_datetime(q.Date)
        self._chronology(phase, d, d + pd.Timedelta(days=1))
        np.testing.assert_array_equal(y, q.Next_Tmax > q.LDAPS_Tmax_lapse)
        np.testing.assert_array_equal(x, q.drop(columns=["Next_Tmax", "station", "Date"]))
        self.assertTrue((d[phase[:, 0] == 2].dt.year == 2017).all())

    def test_parking_same_carpark_at_next_hour(self):
        with ZipFile(uci._path("brumpark")) as z:
            p = pd.read_csv(z.open("dataset.csv"))
            x, y, phase = uci._parking(z)
        # Capacity uniquely locates each car park within this release.
        self.assertEqual(len(p[["Capacity", "SystemCodeNumber"]].drop_duplicates()), p.Capacity.nunique())
        dt = pd.to_datetime(p.LastUpdated).dt.round("30min")
        keys = pd.MultiIndex.from_arrays([p.Capacity, dt])
        occ = pd.Series(p.Occupancy.to_numpy(), index=keys)[~keys.duplicated(keep=False)]
        a = pd.Timestamp("2016-01-01") + pd.to_timedelta(x[:, 6] - 1, unit="D")
        a += pd.to_timedelta(60*x[:, 4] + x[:, 5], unit="min")
        b = a + pd.Timedelta(hours=1)
        w = occ.loc[pd.MultiIndex.from_arrays([x[:, 0], b])].to_numpy()
        np.testing.assert_array_equal(y, w > x[:, 1])
        self._chronology(phase, a, b)

    def test_robot_and_room_fields(self):
        with ZipFile(uci._path("cobot")) as z:
            d = uci._robot_frame(z)
            x, y, phase = uci._cobot(z)
        np.testing.assert_array_equal(x, d.filter(regex="^(Current|Temperature|Speed)_"))
        t = pd.to_datetime(d.Timestamp.str.strip('"'), format="ISO8601")
        self._chronology(phase, t, t)
        self._no_shared_group("cobot", d["cycle "], d.grip_lost)
        with ZipFile(uci._path("roomcount")) as z:
            p = pd.read_csv(z.open("Occupancy_Estimation.csv"))
            x, y, phase = uci._room(z)
        t = pd.to_datetime(p.Date + " " + p.Time)
        self._chronology(phase, t, t)
        for col in phase.T:
            self.assertGreater(t[col == 1].min() - t[col == 0].max(), pd.Timedelta(minutes=30))
            self.assertGreater(t[col == 2].min() - t[col == 1].max(), pd.Timedelta(days=15))
        np.testing.assert_array_equal(x, p.filter(regex="^S[1-7]_(Temp|Light|Sound|CO2|PIR)$"))
        np.testing.assert_array_equal(y, p.Room_Occupancy_Count > 1)

    def test_wireless_file_blocks(self):
        with ZipFile(uci._path("wifiloc")) as z:
            x, y, phase = uci._wireless(z)
        self.assertEqual(x.shape, (2000, 7))
        np.testing.assert_array_equal(y, np.arange(2000) < 500)
        for p in phase.T:
            # At least ten excluded records between different roles, including room changes.
            rows = np.flatnonzero(p >= 0)
            self.assertTrue(np.all(np.diff(rows)[np.diff(p[rows]) != 0] > 10))
            for block in np.split(p, 4):
                self.assertEqual((block == 2).sum(), 90)
                self.assertTrue((np.diff(block[block >= 0]) >= 0).all())

    def test_glove_independent_users_and_marker_geometry(self):
        with ZipFile(uci._path("glove")) as z:
            p = pd.read_csv(z.open("allUsers.lcl.csv"), na_values="?").iloc[1:]
            x, _, _ = uci._glove(z)
        incomplete = p.groupby("User").Class.nunique()
        self.assertEqual(set(incomplete.index[incomplete != 5]), {4, 7})
        p = p[~p.User.isin([4, 7])]
        self._no_shared_group("glove", p.User, p.Class.isin([3, 4]))
        for i in range(0, len(p), 787):
            xyz = p.iloc[i, 2:].dropna().to_numpy().reshape(-1, 3)[::-1]
            row = np.r_[len(xyz), xyz.min(axis=0), np.median(xyz, axis=0),
                        xyz.mean(axis=0), xyz.max(axis=0)]
            np.testing.assert_allclose(x[i], row, rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
