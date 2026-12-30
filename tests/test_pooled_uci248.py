"""Independent data and partition checks for 248. No model fits."""

from bisect import bisect_left
from hashlib import sha256
from io import BytesIO
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.pooled248 import uci


# Shape, SHA-256 of concatenated ASCII hex digests in replication order.
EXPECTED = {
    "smlhouse": ((4103, 20), "4675e10a47a9ba47704ff5d365e8bb842a08ddd9f8d96f50bec2227bdb466d89"),
    "lamp": ((19681, 23), "f6465ebebf5afc6bdfd8892ad8db137014296e69d272c587ea26eca766b23f1a"),
    "steeluse": ((34949, 8), "1ec49cfefb0a71c15ac2faed673ee5b37f22c9843a5698f9a52ed5c80b7a0fbb"),
    "microgen": ((14058, 10), "057b081e5c10292a101f493a8c12f9078f78787de48a0194d1ec5137eefea848"),
    "aremmove": ((38164, 6), "dbb95f8d16b4e29b1650348563fd05c9fa7442485b6edacdf4f6e7810d293a29"),
    "ujifloor": ((20974, 52), "ce7bf0a4f8111bd2e3023afae73d3fe6dc4a851ce787dbea465c2169f1db57ac"),
    "blogreply": ((56968, 12), "86667e88b3e56b63c3fa50ffc510c3356496419a3034593e150254b96017b754"),
    "newslink": ((69451, 10), "1668a6c9a3e2a836a72db54d1ea9228e0ded94441beb2f24789a35d3cbe7e22b"),
    "thaivideo": ((6360, 10), "9538991cc05a138a2ff3036062411b8168ce86b19cafc2243943d20f57b152ae"),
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
                uci.load("lamp", r)

    def test_hash_failure_never_downloads_over_existing_file(self):
        with patch.object(uci, "_path") as path, patch.object(uci, "urlopen") as url:
            path.return_value.exists.return_value = True
            path.return_value.open.return_value = BytesIO(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                uci.fetch("lamp")
            url.assert_not_called()

    def test_profile_collision_in_binary32(self):
        x = np.zeros((5, 6))
        x[:, 0] = [1., 1.+2.**-30, 2., 2., 3.]
        x[0, 1] = -0.
        p = np.array([[1, 0, 0], [2, 2, 2], [1, 0, 0], [0, 1, 0], [-1, -1, -1]])
        x, y, role = uci._finish("lamp", x, [0, 1, 1, 0, 0], p)
        self.assertEqual(x.shape, (2, 6))
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(role[np.argsort(x[:, 0])], [[2, 2, 2], [1, 0, 0]])


@unittest.skipUnless(os.environ.get("BOOSTPATHS_248_AUDIT") == "1"
                     or all(uci._path(t).is_file() for t in uci.TASKS),
                     "Requires python -m research.pooled248.uci --fetch")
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

    def _time_gap(self, phase, stamp, gap):
        for col in phase.T:
            for j in (0, 1):
                self.assertGreater(stamp[col == j+1].min()-stamp[col == j].max(), gap)

    def test_one_hour_forecasts(self):
        for task in ("lamp", "steeluse", "smlhouse"):
            with ZipFile(uci._path(task)) as z:
                x, y, p = uci._READ[task](z)
                if task == "smlhouse":
                    a = pd.concat([pd.read_csv(z.open(f), header=None, sep=r"\s+",
                                               skiprows=1) for f in sorted(z.namelist())])
                    stamp = pd.to_datetime(a[0]+" "+a[1], dayfirst=True)
                    v = a[2]
                elif task == "steeluse":
                    a = pd.read_csv(z.open("Steel_industry_data.csv"))
                    stamp = pd.date_range("2018-01-01 00:15", periods=35040, freq="15min")
                    v = a.Usage_kWh
                else:
                    a = pd.read_csv(z.open("energydata_complete.csv"))
                    stamp = pd.to_datetime(a.date)
                    v = a.lights
            s = pd.Series(v.to_numpy(), index=stamp)
            target = s.shift(freq="-1h").reindex(s.index).dropna()
            now = s.loc[target.index].to_numpy()
            np.testing.assert_array_equal(y, target > (0 if task == "lamp" else now))
            np.testing.assert_array_equal(x[:, int(task == "lamp")], now)
            np.testing.assert_array_equal(x[:, -2], target.index.hour)
            self._time_gap(p, target.index, pd.Timedelta(hours=2))

    def test_turbine_horizon_and_original_test(self):
        with ZipFile(uci._path("microgen")) as z:
            x, y, p = uci._micro(z)
            pos = 0
            for role in ("train", "test"):
                with ZipFile(BytesIO(z.read(role+".zip"))) as w:
                    files = [s for s in w.namelist() if s.endswith(".csv")]
                    for fn in sorted(files, key=lambda s: int(s.split("_")[1][:-4])):
                        a = pd.read_csv(w.open(fn))
                        t = a.time.to_list()
                        lo = pos
                        for i in range(60, len(t), 5):
                            j = bisect_left(t, t[i]+60)
                            if j == len(t):
                                break
                            self.assertEqual(y[pos], a.el_power.iat[j] > 3000)
                            self.assertEqual(x[pos, 0], a.input_voltage.iat[i])
                            self.assertEqual(x[pos, -1], a.el_power.iat[i-60])
                            pos += 1
                        self.assertTrue((p[lo:pos] == p[lo]).all())
                        self.assertTrue(((p[lo] == 2) == (role == "test")).all())
            self.assertEqual(pos, len(y))

    def test_activity_duplicates_and_whole_recordings(self):
        with ZipFile(uci._path("aremmove")) as z:
            x, y, p = uci._arem(z)
        breaks = np.r_[np.arange(0, 81*480, 480), len(y)+1]
        # sitting/dataset8.csv has one missing measurement
        with ZipFile(uci._path("aremmove")) as z:
            files = sorted((s for s in z.namelist() if s.endswith(".csv")), key=lambda s: (len(s), s))
            seen = set()
            j = 0
            omit = set()
            for fn in files:
                a = np.loadtxt(BytesIO(z.read(fn).replace(b",", b" ")), skiprows=5)[:, 1:]
                key = frozenset(map(bytes, a))
                if key in seen:
                    omit.add(fn)
                    continue
                seen.add(key)
                if len(a) < 480:
                    breaks[j+1:] -= 1
                sl = slice(breaks[j], breaks[j+1])
                np.testing.assert_array_equal(a, x[sl])
                self.assertTrue((p[sl] == p[sl][0]).all())
                self.assertTrue((y[sl] == (fn.split("/")[0] not in ("lying", "standing", "sitting"))).all())
                j += 1
        self.assertEqual(j, 81)
        self.assertEqual(omit, {"cycling/dataset15.csv"} |
                         {f"lying/dataset{i}.csv" for i in range(10, 16)})

    def test_wifi_participants_test_and_aggregation(self):
        with ZipFile(uci._path("ujifloor")) as z:
            x, y, p = uci._uji(z)
            d = pd.concat([pd.read_csv(z.open("UJIndoorLoc/"+s+"Data.csv"))
                           for s in ("training", "validation")], ignore_index=True)
        for i in range(52):
            block = d.iloc[:, 10*i:10*i+10].replace(100, -105)
            np.testing.assert_array_equal(x[:, i], block.max(axis=1))
        np.testing.assert_array_equal(y, d.FLOOR == 0)
        for col in p.T:
            np.testing.assert_array_equal(col == 2, d.USERID == 0)
            self.assertEqual(pd.Series(col).groupby(d.USERID).nunique().max(), 1)

    def test_blog_history_does_not_cross_roles(self):
        with ZipFile(uci._path("blogreply")) as z:
            _, y, p = uci._blog(z)
            dates = []
            expected = []
            for fn in sorted(z.namelist()):
                feedback = pd.read_csv(z.open(fn), header=None, usecols=[280])
                expected.extend(feedback[280].gt(0))
                # Upper bound on original training base dates.
                day = pd.Timestamp("2011-12-31") if "train" in fn else pd.Timestamp(fn[14:24].replace(".", "-"))
                dates.extend([day]*len(feedback))
        np.testing.assert_array_equal(y, expected)
        self._time_gap(p, pd.DatetimeIndex(dates), pd.Timedelta(hours=96))
        original_training = pd.DatetimeIndex(dates).year == 2011
        self.assertEqual(original_training.sum(), 52397)
        self.assertTrue((p[original_training] == 0).all())

    def test_news_event_encoding(self):
        with ZipFile(uci._path("newslink")) as z:
            x, y, p = uci._news(z)
            d = pd.read_csv(z.open("Data/News_Final.csv"))
            for name in ("Economy", "Microsoft", "Obama", "Palestine"):
                q = pd.read_csv(z.open("Data/LinkedIn_"+name+".csv"), usecols=["IDLink", "TS144"])
                merged = d.loc[d.Topic == name.lower()].merge(q, on="IDLink")
                np.testing.assert_array_equal(merged.LinkedIn, merged.TS144)
        self.assertTrue((x[:, -4:].sum(axis=1) == 1).all())
        self.assertEqual(len(y), 71881)
        self.assertTrue(set(y) == {0, 1})
        self.assertTrue(np.all(np.diff(p[p[:, 0] >= 0], axis=0) >= 0))

    def test_seller_retrospective_format(self):
        with ZipFile(uci._path("thaivideo")) as z:
            x, y, p = uci._thai(z)
            d = pd.read_csv(z.open("Live_20210128.csv")).iloc[:, 1:12]
        d = d[d.status_type.isin(["photo", "video"])].drop_duplicates()
        stamp = pd.to_datetime(d.status_published, format="%m/%d/%Y %H:%M")
        self._time_gap(p, stamp, pd.Timedelta(0))
        np.testing.assert_array_equal(y, d.status_type.eq("video"))
        np.testing.assert_array_equal(x[:, :8], d.filter(regex="^num_").drop(columns="num_reactions"))
        np.testing.assert_array_equal(p[:, 0] == 2, stamp.dt.year == 2018)


if __name__ == "__main__":
    unittest.main()
