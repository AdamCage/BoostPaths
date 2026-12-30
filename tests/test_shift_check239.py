"""Mutation tests for the sealed 239 archive. Run with python -BS."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.confirm143 import check_scale
from research.shift239 import check


class ShiftAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = check.archive(239, 17)

    def test_original(self):
        _, scores, budgets = check.check_runs()
        self.assertEqual((len(scores), len(budgets)), (30, 51))

    def test_test_block_cannot_validate(self):
        for task in check.TASKS:
            with self.subTest(task=task):
                meta = next(r["meta"] for r in self.rows if r["task"] == task)
                with self.assertRaisesRegex(ValueError, "block assignment"):
                    check._metadata(task, 0, dict(meta, valid_block=meta["test_block"]))

    def test_crossed_test_orders(self):
        rows = [dict(meta=dict(r["meta"])) for r in self.rows]
        a, b = rows[0]["meta"], rows[1]["meta"]
        a["test_order_hash"], b["test_order_hash"] = b["test_order_hash"], a["test_order_hash"]
        with self.assertRaisesRegex(ValueError, "pre-fit inputs"):
            check._coverage(rows)

    def test_common_budget_is_maximum(self):
        row = deepcopy(self.rows[0])
        row["cpu"]["target_ns"] += 1
        with self.assertRaisesRegex(ValueError, "maximum CPU budget"):
            check._job(row, "jannis", 0, {})

    def test_missing_search_cost(self):
        row = deepcopy(self.rows[0])
        row["cpu"]["ledger"]["lightgbm"]["cost_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "total CPU"):
            check._control(row, "lightgbm", {})

    def test_prefix_parameters(self):
        row = deepcopy(self.rows[0])
        row["search"]["catboost"]["trials"][0]["params"]["depth"] += 1
        with self.assertRaisesRegex(ValueError, "parameters"):
            check._control(row, "catboost", {})

    def test_wrong_validation_subset(self):
        # Substitute a genuine evaluated trial outside the selected six.
        original, lib = next((r, m) for r in self.rows for m in check.LIBS
                             if len(r["search"][m]["trials"]) > 6)
        row = deepcopy(original)
        selected = row["records"]["tuned_"+lib]["indices"]
        selected[-1] = next(i for i in range(7) if i not in selected)
        selected.sort()
        with self.assertRaisesRegex(ValueError, "final subset"):
            check._control(row, lib, {})

    def test_wrong_inner_horizon(self):
        row = deepcopy(self.rows[0])
        row["records"]["shrink"]["trace"]["route"]["inner"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "phase length"):
            check._job(row, "jannis", 0, {})

    def test_hold_fixed_paths(self):
        row = deepcopy(self.rows[0])
        r = row["records"]["shrink"]
        r["aligned"][0] = (r["aligned"][0]+1) % (r["rounds"][0]+1)
        with self.assertRaisesRegex(ValueError, "unchanged paths"):
            check._job(row, "jannis", 0, {})

    def test_bad_attribution_game(self):
        row = deepcopy(self.rows[0])
        row["records"]["axis"]["attribution"]["exact_top"][0] = [1, -1, 0]
        with self.assertRaisesRegex(ValueError, "signed triple"):
            check._job(row, "jannis", 0, {})

    def test_summary_mutations(self):
        read = check_scale.table
        for target, field in (("folds", "half_top3"), ("tasks", "logloss"),
                              ("means", "rank"), ("budget", "ratio")):
            def corrupted(tag, name, count):
                data = read(tag, name, count)
                if name == target:
                    data = [dict(r) for r in data]
                    data[0][field] = str(float(data[0][field])+.05)
                return data

            with self.subTest(table=target), patch.object(check_scale, "table", corrupted):
                with self.assertRaisesRegex(ValueError, field):
                    check.check_runs()


if __name__ == "__main__":
    unittest.main()
