"""Independent data and partition checks for the ML repositories in study 247."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from research.guarded247 import bench as b


# Canonical little-endian bytes of X, y followed by the nine index vectors.
EXPECTED = {
    "swissmetro": (10719, 12, 6216, "50ee779d0b89257e2f7fd84502f34572af46864bc3d3f18b7eaa5cae94c4257b"),
    "optima": (1628, 21, 1079, "16b7e3362aa299d77a84a545373ff8d6f8f6384465ec84e880d60491602fc980"),
    "hillstrom": (64000, 11, 9394, "70cb12184a7e7e6005609ec8f15818201152fedf5aa733f9080f4e4dfe634985"),
    "ranked10": (9879, 25, 4930, "2114d1bdd1afb31d871e73f516a1b565926100b1c4355ad62e2730159b5c0140"),
    "tafeng": (28610, 14, 13255, "1d3d665802864e60ed3113f289d05bdac84f8e2547025d98fd0ad84a332a90f9"),
    "moocweek": (3850, 15, 2459, "3b12bd447814a4f99aab13012a454ad36bcfcfe8869cac2a3078d778a654c770"),
    "ml1m": (6040, 30, 4120, "a7f49bb4b688077b732422a2a24ea442da6e36e35640460104a877774fdc77d6"),
}
CACHED = all((b.CACHE / key).is_file() for key in b.SOURCES)


class TestContracts(unittest.TestCase):
    def test_api_and_validation(self):
        self.assertEqual(b.TASKS, tuple(EXPECTED))
        self.assertEqual(set(b.FIELD_GROUPS), {"optima", "ml1m", "hillstrom"})
        for name, g in b.FIELD_GROUPS.items():
            self.assertEqual(len(g), EXPECTED[name][1])
            self.assertEqual(set(g), set(range(max(g)+1)))
        self.assertEqual(b.FIELD_GROUPS["ml1m"], (*range(12), *([12]*18)))
        self.assertEqual(b.FIELD_GROUPS["hillstrom"], (*range(5), 5, 5, 6, 6, 7, 7))
        self.assertEqual(b.FIELD_GROUPS["optima"], (*range(11), *([11]*7), 12, 12, 12))
        with self.assertRaises(ValueError):
            b.load("missing")
        for rep in (-1, 3, 0.0, False, None):
            with self.assertRaises(ValueError):
                b.load("optima", rep)
        with patch.object(b, "urlopen", side_effect=AssertionError("network")):
            with patch.object(b, "CACHE", Path(__file__).parent):
                with self.assertRaises(FileNotFoundError):
                    b.load("ml1m")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                b._check_file("hill.csv.gz", Path(__file__))

    def test_linked_components_include_transitive_float32_collisions(self):
        x = np.array([[0., 1.], [-0., 1.+1e-10], [3., 2.], [3., 2.], [7., 4.]])
        keys = b._profiles(x)
        linked = b._bind(keys, [1, 2, 2, 3, 4])
        self.assertEqual(len(set(linked[:4])), 1)
        self.assertNotEqual(linked[0], linked[-1])


@unittest.skipUnless(CACHED, "Use python -m research.guarded247.bench --fetch to audit the archives")
class TestPanel(unittest.TestCase):
    def test_all_three_partitions(self):
        for task, (n, p, count, checksum) in EXPECTED.items():
            with self.subTest(task=task):
                h = sha256()
                validations, tests = set(), set()
                for r in range(3):
                    x, y, *parts = b.load(task, r)
                    self.assertEqual((x.shape, y.shape, y.sum()), ((n, p), (n,), count))
                    self.assertEqual(x.dtype, np.float64)
                    self.assertEqual(y.dtype, np.int64)
                    self.assertTrue(np.isfinite(x).all() and (np.ptp(x, axis=0) > 0).all())
                    self.assertTrue(np.isin(y, [0, 1]).all())
                    if r == 0:
                        first = x, y
                        h.update(x.astype("<f8", copy=False).tobytes())
                        h.update(y.astype("<i8", copy=False).tobytes())
                    else:
                        np.testing.assert_array_equal(x, first[0])
                        np.testing.assert_array_equal(y, first[1])
                    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))
                    for i in parts:
                        self.assertEqual((i.dtype, i.ndim), (np.int64, 1))
                        self.assertGreaterEqual(len(i), 100)
                        self.assertEqual(set(y[i]), {0, 1})
                        h.update(i.astype("<i8", copy=False).tobytes())
                    for dtype in (np.float32, np.float64):
                        z = x.astype(dtype)
                        self.assertEqual(sum(len(np.unique(z[ix], axis=0)) for ix in parts),
                                         len(np.unique(z, axis=0)))
                    validations.add(parts[1].tobytes())
                    tests.add(parts[2].tobytes())
                self.assertEqual(len(validations), 3)
                self.assertEqual(len(tests), 1 if task in ("optima", "swissmetro", "ml1m") else 3)
                self.assertEqual(h.hexdigest(), checksum)

    def test_repeated_travel_surveys(self):
        for name in ("optima", "swissmetro"):
            d = pd.read_csv(b.CACHE / (name + ".dat"), sep="\t")
            if name == "swissmetro":
                d = d[d.CHOICE > 0]
                target = d.CHOICE == 2
            else:
                d = d[(d.Choice >= 0) & (d.CarAvail >= 0) & (d.NbMoto >= 0)
                      & (d.NbCar >= 0) & (d.NbBicy >= 0)]
                target = d.Choice == 1
            for r in range(3):
                x, y, *parts = b.load(name, r)
                np.testing.assert_array_equal(y, target)
                self.assertEqual(sum(d.ID.iloc[i].nunique() for i in parts), d.ID.nunique())
                if name == "optima":
                    np.testing.assert_array_equal(x[:, 11:].sum(axis=1),
                                                  (d.TypeCommune != 1).astype(int)+(d.TripPurpose != -1))

    def test_fixed_time_origins(self):
        with tarfile.open(b.CACHE / "mooc.tar.gz", mode="r:gz") as src:
            d = pd.read_csv(BytesIO(src.extractfile("act-mooc/mooc_actions.tsv").read()), sep="\t")
        early = d[d.TIMESTAMP < 604800]
        later = d[d.TIMESTAMP.between(604800, 1209600, inclusive="left")]
        counts = early.groupby("USERID").size()
        x, y, *_ = b.load("moocweek")
        np.testing.assert_array_equal(x[:, 0], counts)
        np.testing.assert_array_equal(x[:, -7:].sum(axis=1), counts)
        np.testing.assert_array_equal(y, counts.index.isin(later.USERID))
        self.assertTrue((x[:, 5] < 604800).all())

        sales = pd.read_csv(b.CACHE / "ta_feng.zip", usecols=["TRANSACTION_DT", "CUSTOMER_ID", "AMOUNT"])
        feb = sales.TRANSACTION_DT.str.startswith("2/")
        amounts = sales[~feb].groupby("CUSTOMER_ID").AMOUNT.sum()
        x, y, *_ = b.load("tafeng")
        np.testing.assert_array_equal(x[:, 6], amounts)
        np.testing.assert_array_equal(x[:, -3:].sum(axis=1), x[:, 0])
        np.testing.assert_array_equal(y, amounts.index.isin(sales.CUSTOMER_ID[feb]))

    def test_movie_no_current_rating_in_history(self):
        with ZipFile(b.CACHE / "ml1m.zip") as archive:
            rows = pd.read_csv(archive.open("ratings.dat"), sep=":", header=None, usecols=[0, 2, 4, 6])
        x, y, *_ = b.load("ml1m")
        stamp = []
        ties = 0
        for i, (_, block) in enumerate(rows.groupby(0)):
            v = block.to_numpy()
            v = v[np.lexsort((v[:, 1], v[:, 3]))]
            j = np.searchsorted(v[:, 3], v[9, 3], side="right")
            ties += int(j > 10)
            self.assertEqual(y[i], int(v[j, 2] >= 4))
            self.assertEqual(x[i, 0], j)
            self.assertGreater(x[i, 6], 0)
            self.assertEqual(list(x[i, 7:12]), list(np.bincount(v[:j, 2], minlength=6)[1:]))
            stamp.append(v[j, 3])
        self.assertGreater(ties, 0)
        dates = np.array(stamp) // 86400
        for r in range(3):
            _, _, fit, valid, test = b.load("ml1m", r)
            self.assertLess(dates[fit].max(), dates[valid].min())
            self.assertLess(dates[valid].max(), dates[test].min())


if __name__ == "__main__":
    unittest.main()
