"""Offline extensions of archived validation curves. No fitting or numerical packages."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.horizon244 import check


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


def _curve(t, values):
    """Re-sign even the modified trials to exercise semantic checks."""
    digest = sha256(f"(({len(values)},), '<f8')".encode())
    for z in values:
        digest.update(struct.pack("<d", z))
    t.update(curve=values, loss=min(values), rounds=values.index(min(values))+1,
             evaluated=len(values), curve_hash=digest.hexdigest())


def _select(row, force=None):
    d = row["details"]
    trials = d["trials"]
    i = min(range(len(trials)), key=lambda j: trials[j]["loss"]) if force is None else force
    w = trials[i]
    d.update(indices=[i], rounds=[w["rounds"]], evaluated=[w["evaluated"]],
             path_losses=[w["loss"]], curves_hash=w["curve_hash"], refits=[len(trials)-1])
    return dict(key=[row[k] for k in ("task", "seed", "model")], winner=i, rounds=w["rounds"],
                curves=[t["curve_hash"] for t in trials])


def _extend(before):
    """New rounds equal the last loss, so no winner or full refit changes."""
    rows = deepcopy(before)
    for r in rows:
        trials = r["details"]["trials"]
        for t in trials:
            if "n_estimators" in t["params"]:
                t["params"]["n_estimators"] = 1536
            n = t["rounds"] + 50 - len(t["curve"])
            _curve(t, t["curve"] + [t["curve"][-1]]*n)
        cpu = dict(search_ns=[11]*len(trials), refit_ns=7, full_ns=11*len(trials)+7,
                   predict_ns=0, explain_ns=3)
        if "stats" in r["details"]:
            cpu["exact_ns"] = 1
        r["cpu"] = cpu
    return rows, [_select(r) for r in rows]


class JournalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = check._before()
        cls.rows, cls.picks = _extend(cls.before)
        cls.i = check.KEYS.index(("year", 243011, "xgboost"))

    def _audit(self, i, row, pick=None):
        rows, picks = self.rows.copy(), self.picks.copy()
        rows[i] = row
        if pick is not None:
            picks[i] = pick
        return check._audit(rows, self.before, picks)

    def test_complete_in_memory_journal(self):
        with patch.object(check, "ARCHIVE") as journal, patch.object(check, "DECISIONS") as picks:
            journal.read_bytes.return_value = b"".join(map(_encode, self.rows))
            picks.read_bytes.return_value = _encode(self.picks)
            self.assertEqual(check.check_runs(), self.rows)
            picks.read_bytes.return_value = _encode(self.picks[:-1])
            with self.assertRaises(ValueError):
                check.check_runs()
            journal.read_bytes.return_value = b"".join(map(_encode, reversed(self.rows)))
            picks.read_bytes.return_value = _encode(self.picks)
            with self.assertRaisesRegex(ValueError, "order"):
                check.check_runs()
            journal.read_bytes.return_value = b"".join(map(_encode, self.rows[:-1]))
            with self.assertRaisesRegex(ValueError, "length"):
                check.check_runs()
            journal.read_bytes.return_value = b'{"a":1,"a":2}\n'
            with self.assertRaises(ValueError):
                check.check_runs()

    def test_changed_prefix_rejected_even_with_recomputed_hash_and_decision(self):
        row = deepcopy(self.rows[self.i])
        trial = row["details"]["trials"][0]
        changed = trial["curve"].copy()
        changed[0] += .001
        _curve(trial, changed)
        with self.assertRaisesRegex(ValueError, "prefix"):
            self._audit(self.i, row, _select(row))

    def test_changed_tail_rejected_without_new_pretest_decision(self):
        row = deepcopy(self.rows[self.i])
        t = row["details"]["trials"][0]
        _curve(t, t["curve"][:-1] + [t["curve"][-1]+.0001])
        _select(row)
        with self.assertRaisesRegex(ValueError, "validation decision"):
            self._audit(self.i, row)

    def test_stopping_time_cannot_be_chosen_retroactively(self):
        for late in (False, True):
            with self.subTest(late=late):
                row = deepcopy(self.rows[self.i])
                trial = row["details"]["trials"][0]
                curve = trial["curve"]
                if late:
                    # Append a new optimum after the old stop and 50 more losses.
                    curve = curve + [trial["loss"]*.9]*51
                else:
                    curve = curve[:-1]
                _curve(trial, curve)
                with self.assertRaisesRegex(ValueError, "patience|Premature"):
                    self._audit(self.i, row, _select(row))

    def test_exact_tie_at_an_earlier_configuration_is_a_valid_switch(self):
        row = deepcopy(self.rows[self.i])
        d = row["details"]
        self.assertEqual(d["indices"], [1])
        t = d["trials"][0]
        _curve(t, t["curve"][:384] + [d["path_losses"][0]]*51)
        pick = _select(row)
        self.assertEqual((pick["winner"], pick["rounds"]), (0, 385))
        self._audit(self.i, row, pick)
        with self.assertRaisesRegex(ValueError, "winning trial"):
            self._audit(self.i, row, _select(row, force=1))
        t["rounds"] += 1
        with self.assertRaisesRegex(ValueError, "minimum"):
            self._audit(self.i, row, _select(row))

    def test_declining_loss_may_run_to_1536(self):
        row = deepcopy(self.rows[self.i])
        t = row["details"]["trials"][0]
        _curve(t, t["curve"][:384] + [.3-.0001*i for i in range(1152)])
        self._audit(self.i, row, _select(row))
        self.assertEqual(row["details"]["rounds"], [1536])
        _curve(t, t["curve"] + [.001])
        with self.assertRaisesRegex(ValueError, "curve"):
            self._audit(self.i, row, _select(row))

    def test_reject_modified_archival_fields(self):
        changes = [
            (("meta", "data_hash"), "a"*64),
            (("meta", "split_hash"), "b"*64),
            (("details", "trials", 0, "params", "mode"), "canopy"),
            (("details", "trials", 0, "params", "n_estimators"), 384),
            (("details", "trials", 0, "curve_hash"), "a"*64),
            (("details", "refits"), [0, 1]),
            (("details", "weights"), [True]),
            (("details", "stats", "xor"), 1),
            (("details", "structure_hash"), "b"*64),
            (("cpu", "full_ns"), 28),
            (("cpu", "search_ns"), [22]),
            (("cpu", "search_ns"), [23, -1]),
            (("cpu", "refit_ns"), 7.0),
            (("cpu", "predict_ns"), -1),
            (("attribution", "design"), "c"*64),
            (("attribution", "top", 0), [1, -1, 0]),
            (("attribution", "native_error"), .0001),
            (("attribution", "native_hash"), "d"*64),
            (("attribution", "mask_points"), 4100),
            (("logloss",), .8),
            (("pred_hash",), "f"*64),
        ]
        for path, replacement in changes:
            with self.subTest(path=path):
                row = deepcopy(self.rows[0])
                dest = row
                for k in path[:-1]:
                    dest = dest[k]
                dest[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    self._audit(0, row)

    def test_library_parameters_trial_count_and_unchanged_refit(self):
        for change in ("thread", "trial", "prediction"):
            with self.subTest(change=change):
                row = deepcopy(self.rows[self.i])
                if change == "thread":
                    row["details"]["trials"][0]["params"]["nthread"] = 2
                elif change == "trial":
                    row["details"]["trials"].pop()
                else:
                    row["pred_hash"] = "a"*64
                with self.assertRaises(ValueError):
                    self._audit(self.i, row, _select(row))

    def test_new_length_cannot_remove_an_old_split(self):
        row = deepcopy(self.rows[0])
        d = row["details"]
        t = d["trials"][d["indices"][0]]
        _curve(t, t["curve"][:384] + [.27]*51)
        d["structure_hash"] = "a"*64
        d["stats"]["axis"] -= 1
        with self.assertRaisesRegex(ValueError, "forest extension"):
            self._audit(0, row, _select(row))


if __name__ == "__main__":
    unittest.main()
