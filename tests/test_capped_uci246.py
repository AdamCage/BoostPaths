"""Independent partition and provenance checks. Never downloads data."""
from io import BytesIO
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.capped246 import uci


SHAPES = {
    # features, (rows, positives, distinct X) in fit, validation and test
    "fanrpm": (4, (81000, 27000, 74604), (36000, 12000, 34341), (36000, 12000, 32909)),
    "metropt": (7, (85538, 12402, 83171), (29634, 6857, 27331), (35017, 4889, 34571)),
    "pgcb": (9, (17333, 7201, 17333), (5628, 3771, 5628), (6738, 2800, 6738)),
    "i94flow": (8, (25220, 11838, 25201), (8538, 4282, 8536), (6365, 3134, 6359)),
    "ndvi": (27, (8436, 762, 8435), (2109, 207, 2109), (300, 40, 300)),
}


def sorted_rows(x, y):
    rows = np.column_stack((x, y))
    return rows[np.lexsort(rows.T)]


class InputRules(unittest.TestCase):
    def test_unknown(self):
        for name in ("", "grid", "other", None):
            with self.assertRaises(ValueError):
                uci.load(name)

    def test_cached_corruption_is_not_replaced(self):
        with patch.object(uci, "_file") as file, patch.object(uci, "urlopen") as network:
            file.return_value.exists.return_value = True
            file.return_value.open.return_value = BytesIO(b"wrong file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                uci.fetch("pgcb")
            network.assert_not_called()

    def test_time_and_future_in_same_block(self):
        t = pd.DatetimeIndex(["2022-01-01", "2022-01-31", "2022-02-01", "2022-02-08"])
        end = t + pd.Timedelta(days=1)
        intervals = [("2022-01-01", "2022-02-01"), ("2022-02-08", "2022-03-01")]
        np.testing.assert_array_equal(uci._periods(t, end, intervals), [0, -1, -1, 1])
        with self.assertRaises(ValueError):
            uci._periods(end, t, intervals)
        with self.assertRaises(ValueError):
            uci._periods(t, t, intervals*2)

    def test_preserve_latest_multiplicity_and_normalize_signed_zero(self):
        x = np.arange(6000*4, dtype=float).reshape(-1, 4)
        y = np.arange(len(x)) % 2
        part = np.repeat([0, 1, 2], 2000)
        x[[2000, 4000, 4001]] = x[0]
        x[2000, 0] = -0.
        X, Y, a, b, c = uci._finish("ndvi", x, y, part)
        np.testing.assert_array_equal([len(a), len(b), len(c)], [1999, 1999, 2000])
        self.assertEqual(set(Y[c][X[c, 0] == 0]), {0, 1})


@unittest.skipUnless(all(uci._file(t).is_file() for t in SHAPES),
                     "Run python -m research.capped246.uci --fetch for the raw checks")
class PublishedSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {t: uci.load(t) for t in uci.TASKS}

    def test_contract(self):
        self.assertEqual(uci.TASKS, tuple(SHAPES))
        for t, (x, y, *parts) in self.rows.items():
            with self.subTest(t=t):
                width, *expected = SHAPES[t]
                self.assertEqual(x.shape, (len(y), width))
                self.assertEqual(x.dtype, np.float64)
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue(all(v.flags.c_contiguous for v in (x, y, *parts)))
                self.assertTrue(all(v.ndim == 1 and v.dtype == np.int64 for v in (y, *parts)))
                self.assertEqual(uci.digest(x, y, *parts), uci.EXPECTED[t])
                np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
                seen = set()
                for idx, (n, labels, size) in zip(parts, expected, strict=True):
                    self.assertTrue(np.all(np.diff(idx) > 0))
                    self.assertEqual(set(y[idx]), {0, 1})
                    self.assertEqual((len(idx), int(y[idx].sum())), (n, labels))
                    identities = {row.tobytes() for row in x[idx] + 0.}
                    self.assertEqual(len(identities), size)
                    self.assertTrue(seen.isdisjoint(identities))
                    seen.update(identities)

    def test_fan_blocks(self):
        x, y, fit, valid, test = self.rows["fanrpm"]
        self.assertEqual(set(x[fit, 0]), set(range(20, 101, 10)))
        self.assertEqual(set(x[valid, 0]), {35, 55, 75, 95})
        self.assertEqual(set(x[test, 0]), {25, 45, 65, 85})
        raw = pd.read_csv(uci._file("fanrpm"))
        np.testing.assert_array_equal(sorted_rows(x, y), sorted_rows(raw.iloc[:, 1:], raw.wconfid == 3))

    def test_metro_future_state(self):
        with ZipFile(uci._file("metropt")) as z, z.open("MetroPT3(AirCompressor).csv") as src:
            f = pd.read_csv(src, usecols=["timestamp", *uci.CHANNELS, "DV_eletric"],
                            parse_dates=["timestamp"])
        inputs = f.iloc[::10].drop(columns="DV_eletric")
        inputs = inputs[inputs.timestamp.between("2020-07-15", "2020-09-01", inclusive="left")].copy()
        inputs["predicted_at"] = inputs.timestamp + pd.Timedelta(minutes=1)
        outputs = f[["timestamp", "DV_eletric"]].rename(columns={"timestamp": "recorded_at"})
        matched = pd.merge_asof(inputs, outputs, left_on="predicted_at", right_on="recorded_at",
                                direction="forward", tolerance=pd.Timedelta(seconds=14))
        expected = matched[matched.recorded_at < "2020-09-01"]
        x, y, _, _, test = self.rows["metropt"]
        np.testing.assert_array_equal(sorted_rows(x[test], y[test]),
                                      sorted_rows(expected[uci.CHANNELS], expected.DV_eletric))

    def test_power_exact_day(self):
        with ZipFile(uci._file("pgcb")) as z:
            f = uci._power_frame(z)
        self.assertTrue(f.index.is_unique and f.index.is_monotonic_increasing)
        self.assertTrue((f.index.minute == 0).all())
        shifted = f.load_shedding.shift(-24, freq="h").rename("answer")
        joined = f.join(shifted, how="inner")
        ok = joined.generation_mw.between(1, 30000) & joined.demand_mw.between(1, 30000)
        for k in ("gas", "liquid_fuel", "coal", "hydro"):
            ok &= (joined[k] >= 0) & (joined[k] <= joined.generation_mw)
        joined = joined[ok]
        x, y, *parts = self.rows["pgcb"]
        for idx, (lo, hi) in zip(parts, [("2022-01-01", "2023-12-30"),
                                         ("2024-01-08", "2024-08-30"),
                                         ("2024-09-08", "2025-06-16")], strict=True):
            rows = joined.loc[lo:hi]
            predictors = np.column_stack((rows[uci.POWER], rows.index.month, rows.index.day_of_week,
                                          rows.index.hour))
            np.testing.assert_array_equal(sorted_rows(x[idx], y[idx]),
                                          sorted_rows(predictors, rows.answer > 0))

    def test_i94_single_hour(self):
        with ZipFile(uci._file("i94flow")) as z, z.open(z.namelist()[0]) as src:
            f = pd.read_csv(src, compression="gzip", keep_default_na=False,
                            parse_dates=["date_time"])
        f = f.drop(columns=["weather_main", "weather_description"]).drop_duplicates()
        f = f[~f.date_time.duplicated(keep=False) & (f.temp > 0) & f.rain_1h.between(0, 1000)]
        f = f[f.date_time >= "2018-01-08"]
        t = f.date_time.dt
        inputs = np.column_stack((f[uci.WEATHER], f.holiday.ne("None").astype(int),
                                  t.month, t.day_of_week, t.hour))
        x, y, _, _, test = self.rows["i94flow"]
        np.testing.assert_array_equal(sorted_rows(x[test], y[test]),
                                      sorted_rows(inputs, f.traffic_volume >= 3600))

    def test_ndvi_prescribed_test(self):
        x, y, a, b, c = self.rows["ndvi"]
        with ZipFile(uci._file("ndvi")) as z:
            for name, idx in [("training.csv", np.r_[a, b]), ("testing.csv", c)]:
                with z.open(name) as src:
                    f = pd.read_csv(src)
                self.assertTrue(all(k.endswith("_N") for k in f.columns[2:]))
                np.testing.assert_array_equal(sorted_rows(x[idx], y[idx]),
                                              sorted_rows(f.iloc[:, 2:], f["class"] == "impervious"))
