"""Independent checks for the binary TabArena cohort of study 252."""
import csv
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.gate252 import arena


EXPECTED = {
    "amazon": "2e55a225712e7998f769e422a4b180a1add2d274cfa577a916cd4c6935cdb8b0",
    "bankmarketing": "3608373fb680f05d346fd6950cd3be672e0018d87da199a17857e9bed33ee5b1",
    "bankchurn": "cef73906810cc6438969f7098590e642a4868ed1cc7cfaa4ddc7f4e28f909d74",
    "churn": "41bb81c66b9b26cac8df5609b7f0967d8cc4fb4e9df2bd6836c49f764177ebb5",
    "coil": "ef5a05bb064cc44bdefd43e745a64fd51975caf73917c9aba5e298b7aee259d9",
    "credit": "55b0e9bc6e1a450580b21bb0e4f8cc701bb80820c0ed3afcd7ee98902ca8114b",
    "shipping": "ae67c8a59a14a10b01a7341a1ceacb27fa4feaa1eae1514d60793e41ceae21e2",
    "hazelnut": "2ca011f85d6f075e00f3a7132349f74af5a17cd9c6af7221c75ab4a8ad442e79",
    "heloc": "e44f72e5a96d043e2a60b1f93d561c3244b7c3df3e5c26a933fe3a55ff0f4f1f",
    "jobchange": "32bcf0cf008bea6e0d52951190999b0b49380b8cb3df8fb81e2b9be61dda059f",
    "coupon": "6b0fdeb2fbcf602da14e3e7e36431e76cc43ea8a1c8658885e1647af406ba453",
    "campaign": "1ecdf0913e46de0baf219b0fe387b70a9cd9be12f131ce2e9c394accaa4f2712",
    "shoppers": "c6b9d23549b68cf38f90b36495fc3c8f9dc4a7d7e87c04898dfd97ed9ac89e2f",
    "polish": "3e43cd87532aa1d39bd4c386766885082f2b49dfb311da22f0e349c0292142ce",
    "seismic": "02f22da60c6b09d922e635cc6cc90c9b257913b4e6302def972ec78109e4ce3a",
    "taiwan": "ce545dabcc2195cb1ca2034f6e13263c6810e9214445c2ccc09b8f29980f3cef",
    "naticus": "39601e072b2ff0fb09ee08f883bad388fc769ff804508621e3a9a6d36401a91f",
    "jm1": "c12a8288c06b1d48b79576d8bdbcaad827d06f698f48b73f4dc36da727594bc2",
}


class Encoding(unittest.TestCase):
    def test_inventory_and_fold_contract(self):
        self.assertEqual(list(EXPECTED), list(arena.TASKS))
        self.assertEqual(len(set(s.task for s in arena.SOURCES.values())), 18)
        self.assertEqual(len(set(s.data for s in arena.SOURCES.values())), 18)
        self.assertEqual(sum(s.n for s in arena.SOURCES.values()), 236761)
        for t, s in arena.SOURCES.items():
            self.assertTrue(t.isalnum() and 2000 <= s.n <= 50000 and 4 <= s.fields <= 100)
        for j in (True, False, -1, 3, 0., "0", None):
            with self.assertRaises(ValueError):
                arena.load("coil", j)
        with self.assertRaises(ValueError):
            arena.load("not-a-task")

    def test_bad_cache_aborts_before_network(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(arena, "CACHE", Path(tmp)):
            file = Path(tmp)/arena.STUDY[0]
            file.write_bytes(b"corrupt")
            with patch.object(arena, "urlopen") as download, self.assertRaisesRegex(ValueError, "SHA-256"):
                arena.fetch()
            download.assert_not_called()
            self.assertEqual(file.read_bytes(), b"corrupt")

    def test_encoding_is_fitted_only_on_inner_training_rows(self):
        data = [np.array([np.nan, 7.] + [9.]*11 + [-100., np.nan]),
                np.array(list("abcabcabcabcaab")),
                np.array(list("ababababababaac")),
                np.array(list("abcdefghijjjacc"))]
        tr = np.arange(13)
        x, groups = arena._encode(data, tr)
        self.assertEqual(groups, [0, 1, 1, 1, 2, 3])
        self.assertEqual(x[0, 0], 6.)
        self.assertEqual(x[-1, 0], 6.)
        self.assertEqual(x[-2, 0], -100.)
        # j has frequency 3 and a has frequency 2. The remaining levels tie.
        np.testing.assert_array_equal(x[:10, -1], [2, 3, 4, 5, 6, 7, 8, 9, 10, 1])
        np.testing.assert_array_equal(x[:3, 1:4], np.eye(3))
        np.testing.assert_array_equal(x[[0, 1, -1], 4], [0, 1, 0])
        for column in data[1:]:
            column[13:] = "z"
        y, mapping = arena._encode(data, tr)
        self.assertEqual(mapping, groups)
        np.testing.assert_array_equal(x[tr], y[tr])
        np.testing.assert_array_equal(y[13:, 1:], 0.)

    def test_groups_and_single_precision_collisions(self):
        z = np.repeat(np.arange(100, dtype=float), 5)
        z[0] = -0.
        z[5] += 2.**-31
        key = arena._raw_keys([z, np.repeat(np.arange(100).astype(str), 5)])
        self.assertEqual(len(np.unique(key)), 100)
        a, b = arena._inner(key, np.arange(len(z)), [252011, 42, 0])
        self.assertEqual(len(b), 100)
        self.assertFalse(set(key[a]) & set(key[b]))

    def test_cleanup_keeps_all_official_test_rows_and_ignores_labels(self):
        # One raw duplicate after binary32 rounding. In addition, categories
        # absent from training collapse to zero at the same numerical profile.
        n = 1200
        outer = np.repeat([1, 2, 0], 400)
        y = np.arange(n) % 2
        v = np.arange(n, dtype=float)
        v[800] = v[2]+2.**-30
        v[801:901] = v[100:200]
        category = np.arange(n).astype(str)
        category[800] = category[2]
        fields = [v, category, np.ones(n), np.zeros(n)]
        x, yy, a, b, c, _ = arena._prepare(fields, y, outer, 0, [252011, 101, 0])
        self.assertLess(len(x), n-1)
        self.assertEqual(len(c), 400)
        np.testing.assert_array_equal(x[c, 0], v[800:])
        np.testing.assert_array_equal(yy[c], y[800:])
        self.assertNotIn(2., x[np.r_[a, b], 0])
        changed = y.copy()
        changed[outer == 0] = 1-y[outer == 0]
        u, y2, a2, b2, c2, _ = arena._prepare(fields, changed, outer, 0, [252011, 101, 0])
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(np.r_[a, b, c], np.r_[a2, b2, c2])
        np.testing.assert_array_equal(y2[c2], 1-yy[c])
        self.assertFalse(set(map(tuple, x[b])) & set(map(tuple, x[c])))


def _official(s):
    """Read the OpenML targets and the first test cycle with stdlib only."""
    data = arena.CACHE/f"{s.data}_data.arff"
    with data.open("r", encoding="utf-8") as f:
        names = []
        for line in f:
            if line.upper().startswith("@ATTRIBUTE"):
                names.append(line.split()[1])
            if line.strip().lower() == "@data":
                break
        j = names.index(s.target)
        rows = csv.reader(f, quotechar="'", skipinitialspace=True, escapechar="\\")
        labels = np.array([int(r[j] == s.positive) for r in rows], dtype=np.int64)
    fold = np.full(s.n, -1)
    split = arena.CACHE/f"{s.task}_split.arff"
    with split.open("rb") as f:
        for line in f:
            if line.strip().lower() == b"@data":
                break
        for line in f:
            kind, row, repeat, k = line.strip().split(b",")
            if repeat != b"0":
                break
            if kind == b"TEST":
                if fold[int(row)] != -1:
                    raise AssertionError("Multiple outer test memberships")
                fold[int(row)] = int(k)
    return labels, fold


@unittest.skipUnless(os.getenv("BOOSTPATHS_252_AUDIT") == "1"
                     or all((arena.CACHE/f[0]).exists() for s in arena.SOURCES.values()
                            for f in arena._files(s)), "Run python -m research.gate252.arena --fetch")
class OpenML(unittest.TestCase):
    def test_full_snapshot(self):
        arena.inventory()
        total = np.zeros(3, dtype=np.int64)
        for t, s in arena.SOURCES.items():
            with self.subTest(task=t):
                check = sha256()
                official, folds = _official(s)
                self.assertEqual(len(official), s.n)
                self.assertEqual(set(folds), {0, 1, 2})
                for j in range(3):
                    x, y, a, b, c, groups = arena.load(t, j)
                    self.assertTrue(x.flags.c_contiguous and np.isfinite(x).all())
                    self.assertEqual(x.dtype, np.float64)
                    self.assertEqual(len(x), len(y))
                    self.assertTrue(4 <= x.shape[1] <= 100)
                    self.assertEqual(len(groups), x.shape[1])
                    self.assertEqual(set(groups), set(range(s.fields)))
                    self.assertIsInstance(groups, list)
                    np.testing.assert_array_equal(y[c], official[folds == j])
                    np.testing.assert_array_equal(np.sort(np.r_[a, b, c]), np.arange(len(x)))
                    f32 = x.astype(np.float32)
                    f32[f32 == 0.] = 0.
                    seen = set()
                    for role in a, b, c:
                        self.assertGreaterEqual(len(role), 100)
                        self.assertEqual(set(y[role]), {0, 1})
                        keys = {row.tobytes() for row in f32[role]}
                        self.assertTrue(keys.isdisjoint(seen))
                        seen.update(keys)
                    for arr in x, y, a, b, c, np.asarray(groups, dtype=np.int64):
                        if arr is not x:
                            self.assertEqual(arr.dtype, np.int64)
                            self.assertEqual(arr.ndim, 1)
                        check.update(str((arr.shape, arr.dtype.str)).encode("ascii"))
                        check.update(arr.tobytes())
                    total += [len(a), len(b), len(c)]
                self.assertEqual(check.hexdigest(), EXPECTED[t])
        np.testing.assert_array_equal(total, [371712, 91879, 236761])
