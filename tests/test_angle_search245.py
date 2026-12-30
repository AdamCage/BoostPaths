"""Synthetic, in-memory checks of the study 245 search audit. Run with -BS."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.angle245 import check_search as audit


def _encode(obj):
    return (json.dumps(obj, sort_keys=True) + "\n").encode()


META = [dict(task=t, seed=s, n_inner=500, n_train=600, n_valid=100) for t, s in audit.NEW]
INPUTS = sha256(json.dumps(META, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _record(key, curve=None):
    if curve is None:
        curve = [.7, .6, .5] + [.5]*50
    header = f"(({len(curve)},), '<f8')".encode()
    digest = sha256(header + b"".join(struct.pack("<d", v) for v in curve)).hexdigest()
    trial = dict(params=audit._settings(key), curve=curve, curve_hash=digest,
                 evaluated=len(curve), rounds=curve.index(min(curve))+1, loss=min(curve))
    return dict(key=list(key), ns=123, trial=trial)


def _archive():
    """Make all linked registrations and every journal without reading any files."""
    data = {}
    for paths in audit.FILES.values():
        for path in paths:
            data[path] = b"fixture\n"

    def register(stage, **fields):
        files = {f: sha256(data[f]).hexdigest() for f in audit.FILES[stage]}
        blob = _encode(dict(files=files, **fields))
        data[f"results/245/{stage}.json"] = blob
        return sha256(blob).hexdigest()

    p = register("protocol", cap=1536, primary="angle", cases=audit.CASES, slots="ABE",
                 branch=audit.BRANCH, leaf=audit.LEAF, grid=audit.GRID)
    b = register("branch", control=p)
    proposals = {t: {m: [audit._settings((t, s, m, slot)) for slot in "01234"]
                     for m in audit.LIBS} for t, s in audit.NEW}
    register("transfer", branch=b, meta=META, proposals=proposals)
    for stage, keys in audit.KEYS.items():
        data[f"results/245/{stage}.jsonl"] = b"".join(_encode(_record(k)) for k in keys)
    return data


def _check(data):
    def read(path):
        return data[path.relative_to(audit.ROOT).as_posix()]
    with patch.object(Path, "read_bytes", read), patch.object(audit, "INPUTS", INPUTS):
        return audit.check_search()


class TrialTests(unittest.TestCase):
    key = ("year", 243011, "angle", "E")

    def test_exact_patience_stop_and_last_possible_improvement(self):
        # A decrease exactly 50 steps after the first minimum is still timely.
        for curve in ([.4]*51, [.4]*50 + [.3]*51, [1./i for i in range(1, 1537)],
                      [1./i for i in range(1, 1487)] + [1.]*50):
            audit._trial(self.key, _record(self.key, curve))

    def test_rehashed_invalid_stopping_points(self):
        for curve in ([.4]*50, [.4]*52, [.4]*51 + [.3]*51, [.1]*1536,
                      [1./i for i in range(1, 1538)], [-.1]*51, [0]*51,
                      [float("inf")]*51, [float("nan")]*51):
            with self.subTest(length=len(curve), first=curve[0]), self.assertRaises(ValueError):
                audit._trial(self.key, _record(self.key, curve))

    def test_wrong_clock_seed_hash_lengths_ties_and_types(self):
        for path, value in [
                (("ns",), -1), (("ns",), True), (("trial", "loss"), .5000001),
                (("key", 1), 243011.), (("trial", "curve", 0), .71),
                (("trial", "curve_hash"), "0"*64), (("trial", "evaluated"), 52),
                (("trial", "rounds"), 4), (("trial", "rounds"), 3.),
                (("trial", "params", "mode"), "open"), (("trial", "params", "max_depth"), 6),
                (("trial", "params", "patience"), 51), (("trial", "params", "l2"), 6),
                (("trial", "params", "n_estimators"), 384), (("unregistered",), None)]:
            r = _record(self.key)
            node = r
            for name in path[:-1]:
                node = node[name]
            node[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                audit._trial(self.key, r)

    def test_thread_counts_and_numeric_library_slots(self):
        for name, threads, field, widths in (
                ("catboost", "thread_count", "depth", [6, 8, 6, 4, 8]),
                ("lightgbm", "num_threads", "num_leaves", [31, 127, 31, 7, 63]),
                ("xgboost", "nthread", "max_depth", [6, 8, 6, 3, 8])):
            for i, size in enumerate(widths):
                key = ("video", 245011, name, str(i))
                r = _record(key)
                params = r["trial"]["params"]
                self.assertEqual(params[field], size)
                self.assertEqual(params["learning_rate"], [.12, .09, .07, .07, .05][i])
                self.assertEqual(params[threads], 1)
                params[threads] = 2
                with self.assertRaises(ValueError):
                    audit._trial(key, r)


class JournalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _archive()

    def test_complete_ordered_journals(self):
        results = _check(self.data)
        keys = list(results)
        self.assertEqual(len(keys), 394)
        self.assertEqual(keys[0], ("year", 243011, "axis", "C"))
        self.assertEqual(keys[111], ("jannis", 239020, "free", "E"))
        self.assertEqual(keys[112], ("year", 243011, "jump", "A"))
        self.assertEqual(keys[319], ("jannis", 239020, "residual", "E"))
        self.assertEqual(keys[320], ("nino", 245011, "axis", "A"))
        self.assertEqual(keys[-1], ("video", 245011, "xgboost", "4"))
        self.assertEqual(results[keys[0]]["trial"]["rounds"], 3)
        self.assertEqual(sum(m == "residual" for _, _, m, _ in keys), 18)
        self.assertTrue(all(k[-1] == "E" for k in keys if k[2] == "residual"))

    def test_missing_repeated_disordered_or_shadowed_records(self):
        for stage in ("controls", "branches", "fresh"):
            path = f"results/245/{stage}.jsonl"
            lines = self.data[path].splitlines(keepends=True)
            bad = lines[0].replace(b'"ns": 123', b'"ns": 10, "ns": 123')
            for rows in (lines[1:], lines + lines[:1], [lines[0]] + lines[:-1],
                         [lines[1], lines[0]] + lines[2:], [bad] + lines[1:]):
                with self.subTest(stage=stage), self.assertRaises(ValueError):
                    _check({**self.data, path: b"".join(rows)})

    def test_changed_sources_or_registration(self):
        with self.assertRaises(ValueError):
            _check({**self.data, "research/angle245/data.py": b"changed"})
        path = "results/245/transfer.json"
        for field in ("branch", "meta", "proposals"):
            cfg = json.loads(self.data[path])
            if field == "branch":
                cfg[field] = "0"*64
            elif field == "meta":
                cfg[field].reverse()
            else:
                cfg[field]["nino"]["catboost"][0]["leaf_estimation_iterations"] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                _check({**self.data, path: _encode(cfg)})

    def test_coordinated_change_to_registration_and_library_trial(self):
        path, journal = "results/245/transfer.json", "results/245/fresh.jsonl"
        cfg = json.loads(self.data[path])
        cfg["proposals"]["nino"]["xgboost"][4]["reg_lambda"] = 9.
        lines = list(map(json.loads, self.data[journal].splitlines()))
        changed = next(r for r in lines if r["key"] == ["nino", 245011, "xgboost", "4"])
        changed["trial"]["params"]["reg_lambda"] = 9.
        with self.assertRaises(ValueError):
            _check({**self.data, path: _encode(cfg), journal: b"".join(map(_encode, lines))})


if __name__ == "__main__":
    unittest.main()
