"""Synthetic edge cases and direct reproduction from archived journals only."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.gate252 import history as h


def _path(curve, limit=1536):
    best = curve.index(min(curve))
    values = (curve + [2.] * 50)[:min(limit, best + 51)]
    return dict(params={}, curve=values, hash=sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest(),
                rounds=best+1, kept=best+1, best=values[best], checked=values[best], digest="valid")


def _topology(axes=False):
    return dict(nodes=10, pairs=0 if axes else 4, used=10, actual=0 if axes else 4, xor=0 if axes else 1,
                selected=10., gain=10., best=10. if axes else 8.)


def _fake(series):
    paths, fits = {}, {}
    for model in h.MODELS:
        paths[model] = _path([.62, .5] if model == "common" else [.6])
        score = dict(loss=.8 if model == "common" else .4)
        display = dict(design="paired", size=80, free10=8, fixed10=16, error=0.)
        entry = dict(index=0, score=score, valid="valid", structure=_topology(model == "shared"))
        fits[model] = dict(entries=[entry])
        if series == 251:
            fits[model]["results"] = {"first": dict(weights=[1.], score=score.copy(), display=display)}
        else:
            entry["display"] = display
    return series, 5, {m: [{}] for m in h.MODELS}, paths, fits


class SyntheticChecks(unittest.TestCase):
    def test_validation_choices_on_both_archive_layouts(self):
        for series in h.COUNTS:
            args = _fake(series)
            row = h._one_split(*args)
            # At the first step shared wins. The second common step wins at its own minimum.
            self.assertEqual(row["choose_step"], .4)
            self.assertEqual(row["choose_min"], .8)
            self.assertAlmostEqual(row["valid_delta"], -.1)
            self.assertEqual(row["test_delta"], .4)
            self.assertEqual((row["strength"], row["pair_rate"], row["xor_rate"]), (.2, .4, .1))
            self.assertEqual((row["common_frac"], row["common_fixed10"], row["common_free10"]),
                             (.5, .5, .25))
            args[3]["common"] = _path([.6 - 1.e-13])
            tied = h._one_split(*args)
            self.assertEqual(tied["choose_min"], .4)
            self.assertEqual(tied["choose_step"], .4)

    def test_no_splits_and_no_mass(self):
        empty = dict.fromkeys(_topology(), 0)
        self.assertEqual(h._topology(empty), dict(strength=0., pair_rate=0., xor_rate=0.))
        for key, bad in [("xor", 5), ("pairs", 1), ("gain", 11.), ("best", 11.)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                h._topology({**_topology(), key: bad})

    def test_paired_checks(self):
        for violation in ("valid", "first", "score", "design", "display", "axis", "weight"):
            args = _fake(251)
            e = args[-1]["shared"]
            item, view = e["entries"][0], e["results"]["first"]
            if violation == "valid":
                item["valid"] = "other"
            if violation == "first":
                item["index"] = 1
            if violation == "score":
                item["score"]["loss"] = .9
            if violation == "design":
                view["display"]["design"] = "other"
            if violation == "display":
                view["display"]["fixed10"] = 0
            if violation == "axis":
                item["structure"] = _topology(False)
            if violation == "weight":
                view["weights"] = [.8, .2]
            with self.subTest(violation=violation), self.assertRaises(ValueError):
                h._one_split(*args)

    def test_stopping_and_parameters(self):
        exact = _path([.7] + [.8]*49 + [.5])
        h._check_path("shared", exact, {})
        past = _path([.7] + [.8]*50 + [.5])
        for bad in [past, _path([.7], limit=50), {**exact, "params": {"seed": 1}},
                    {**exact, "hash": "changed"}, {**exact, "checked": .6},
                    {**exact, "rounds": 2}, {**exact, "kept": 5}]:
            with self.assertRaises(ValueError):
                h._check_path("shared", bad, {})
        h._check_path("lightgbm", {**exact, "kept": 5}, {})

    def test_external_test_identity(self):
        parts = [dict(n=[200, 150, 100], positive=[20, 15, 10], width=5, groups_x=[0, 1, 2, 3, 3],
                      groups=[i, 42+i, "same"]) for i in range(3)]
        self.assertEqual(h._design(parts), 4)
        parts[-1]["groups"][2] = "changed"
        with self.assertRaisesRegex(ValueError, "pairing"):
            h._design(parts)

    def test_corruption_stops_before_decoding(self):
        with patch.object(h.Path, "read_bytes", return_value=b"not an archive"):
            for name in h.FILES:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    h._read(249, name)

    def test_sign_test_excludes_ties(self):
        same = [dict(a=.5, b=.5+1.e-13)]*4
        self.assertEqual(h._comparison(same, "a", "b")["sign_p"], 1.)
        result = h._comparison(same+[dict(a=.1, b=1.)]*5, "a", "b")
        self.assertEqual((result["wins"], result["ties"], result["sign_p"]), (5, 4, 2/32))


class Reproduction(unittest.TestCase):
    def test_independent_csv(self):
        raw = h.render()
        self.assertEqual(raw.count(b"\n"), 79)
        self.assertNotIn(b"\r", raw)
        rows = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual(Counter(int(x["series"]) for x in rows), h.COUNTS)
        self.assertEqual(len(set(x["task"] for x in rows)), 78)
        for row in rows:
            self.assertAlmostEqual(float(row["common"])-float(row["shared"]), float(row["test_delta"]))
            self.assertTrue(0 <= float(row["xor_rate"]) <= float(row["pair_rate"]) <= 1)
        self.assertEqual(raw, h.OUTPUT.read_bytes())

    def test_diagnostics(self):
        values = h.summary()
        for key, wins, delta in [
            ("shared-catboost", 44, -.000377249978),
            ("common-catboost", 47, -.001713489999),
            ("common-shared", 45, -.001336240021),
            ("choose_min-common", 33, .000158583310),
            ("choose_step-common", 30, -.000574206623)]:
            p = values["comparisons"][key]
            self.assertEqual(p["wins"], wins)
            self.assertAlmostEqual(p["mean"], delta, places=10)
        self.assertAlmostEqual(values["spearman"]["strength"], -.35762971206, places=10)
        self.assertAlmostEqual(values["means"]["common_frac"], .5260657321, places=9)
        self.assertEqual(values["subgroups"]["strong_valid"]["wins"], 18)
        self.assertEqual(values["subgroups"][251]["ties"], 1)


if __name__ == "__main__":
    unittest.main()
