"""Offline checks for Review.html. No training logs or browser needed."""
from contextlib import redirect_stdout
from io import StringIO
import json
from math import log, sqrt
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.gate252 import demo, ledger as l


def fixture(n=4):
    data = {}
    for i in range(n):
        models = {}
        for z, m in enumerate(l.MODES):
            models[m] = []
            for j in range(3):
                pools = {}
                best = (i+j) % l.slots(m)
                for rule in l.policies(m):
                    size = dict(first=1, three=3, avgthree=3, full=6, avgfull=6).get(rule, 2+(i+j+z)%5)
                    weights = ([1./size]*size if rule in ("mean", "avgthree", "avgfull")
                               else [float(t == best % size) for t in range(size)])
                    pools[rule] = dict(loss=.5+.001*z+.003*j, auc=.7, brier=.21,
                                       cpu=size*(.1+.01*z), trees=52*sum(v > 0 for v in weights),
                                       frac=.42, fixed10=.4, free10=.25, weights=weights,
                                       slot=1+weights.index(max(weights)))
                models[m].append(dict(best=best, pools=pools))
        data[f"demo{i:02}"] = dict(n=[[900+i*120-j, 160+j, 300+i*90+j] for j in range(3)],
                                   fields=10, widths=[16,17,18], width=16, models=models)
    return data


def payload(d):
    return json.loads(demo.render(d).split(b'<script id="payload" type="application/json">')[1]
                      .split(b'</script>')[0])


class GateDemoTest(unittest.TestCase):
    def test_self_contained_and_deterministic(self):
        d = fixture()
        generated = demo.render(d)
        self.assertEqual(generated, demo.render(dict(reversed(list(d.items())))))
        self.assertEqual(payload(d)["panel"], d)
        page = generated.decode()
        self.assertNotRegex(page, r"(?i)https?:|<[^>]+ src=|fetch\(|XMLHttpRequest|@@DATA@@")
        self.assertIn('lang="ru"', page)
        self.assertIn("Холм 12", page)
        ids = re.findall(r' id="([a-zA-Z0-9]+)"', page.split('type="application/json"')[0])
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(set(re.findall(r"\$\('(\w+)'\)", page)).issubset(ids))
        self.assertTrue({"first", "mean", "direct", "avgfull", "controlTable", "detail"} <= set(ids))

    def test_source_paired_signs_and_holm(self):
        d = fixture(10)
        for i, item in enumerate(d.values()):
            for z, m in enumerate(l.CORE):
                for j, run in enumerate(item["models"][m]):
                    for p in run["pools"].values():
                        # Cycle loses two folds in each successful task.
                        p["loss"] = .5 if z == 0 else ((.4,.4,.8)[j] if i < 11-z else .3)
        info = payload(d)
        self.assertEqual(set(info["families"]), {"first", "mean", "direct", "avgfull"})
        for key, rows in info["families"].items():
            self.assertEqual([r["wins"] for r in rows], [10, 9, 8])
            self.assertEqual([r["p"] for r in rows], [v/1024 for v in (2,22,112)])
            self.assertEqual([r["holm"] for r in rows], [v/1024 for v in (6,44,112)])
            self.assertEqual([r["holm12"] for r in rows], [v/1024 for v in (24,176,448)])
            self.assertAlmostEqual(rows[1]["delta"], (-9/30+.2)/10)
            self.assertFalse(info["gates"][key]["adjusted"])
            self.assertEqual(rows[0]["left"], "mean" if key == "direct" else key)
            self.assertEqual(rows[0]["right"], "best" if key == "direct" else key)

    def test_joint_rule_all_twelve(self):
        d = fixture(18)
        for item in d.values():
            for r in item["models"]["cycle"]:
                r["pools"]["mean"]["free10"] = 0.
        self.assertTrue(all(all(a.values()) for a in payload(d)["gates"].values()))
        item = d["demo00"]["models"]
        item["catboost"][0]["pools"]["best"]["fixed10"] += .001
        item["cycle"][2]["pools"]["first"]["frac"] += .001
        for row in d.values():
            for r in row["models"]["lightgbm"]:
                r["pools"]["avgfull"]["loss"] = .1
        g = payload(d)["gates"]
        self.assertTrue(all(g["mean"].values()))
        self.assertFalse(g["first"]["concentration"])
        self.assertFalse(g["direct"]["stability"])
        self.assertTrue(g["avgfull"]["adjusted"])
        self.assertFalse(g["avgfull"]["descriptive"])

    def test_ties_do_not_count_toward_majority(self):
        d = fixture(18)
        for i, row in enumerate(d.values()):
            for j, r in enumerate(row["models"]["cycle"]):
                loss = r["pools"]["first"]["loss"]
                for m in l.LIBS:
                    p = row["models"][m][j]["pools"]["first"]
                    p["loss"] = loss+(5e-13 if i < 9 else .01)
                    row["models"][m][j]["pools"]["mean"]["loss"] = r["pools"]["mean"]["loss"]
        info = payload(d)
        for a in info["families"]["first"]:
            self.assertEqual((a["wins"], a["ties"], a["losses"], a["p"]), (9,9,0,2/512))
        self.assertFalse(info["gates"]["first"]["descriptive"])
        self.assertTrue(info["gates"]["first"]["adjusted"])
        self.assertEqual(info["families"]["mean"][0]["p"], 1.)
        self.assertFalse(info["gates"]["mean"]["adjusted"])

    def test_preserved_margins_and_worst_case(self):
        cases = payload(fixture(1))["toy"]
        self.assertEqual(len(cases), 9)
        for case in cases:
            a,b,c,d = case["counts"]
            self.assertEqual((a+b, c+d, a+c, b+d), (31,49,41,39))
            self.assertEqual(case["budget"], 2)

            def gain(cells, move):
                total = [a+move, b-move, c-move, d+move]
                signal = sum(total[i]-20 for i in cells)
                mass = len(cells)*40*(.25+.05/sqrt(160))
                return signal**2/(6.+mass*(1-len(cells)/4))

            masks = [(0,), (1,), (2,), (3,), (1,2)]
            best = max(masks, key=lambda cells: gain(cells, 0))
            self.assertAlmostEqual(case["axis"], max(gain((2,3),0),gain((1,3),0)))
            self.assertEqual(masks[case["mask"]], best)
            self.assertAlmostEqual(case["raw"], gain(best, 0)-2*log(5))
            self.assertAlmostEqual(case["protected"], min(gain(best, k) for k in range(-2,3))-2*log(5))
        self.assertGreater(cases[3]["protected"], cases[3]["axis"])
        self.assertGreater(cases[4]["raw"], cases[4]["axis"])
        self.assertLess(cases[4]["protected"], cases[4]["axis"])
        self.assertLess(cases[6]["raw"], cases[6]["axis"])

    def test_invalid_inputs(self):
        for bad in ("extra", "name", "fold", "width", "accuracy", "winner", "weights", "mixture", "slot"):
            with self.subTest(case=bad), self.assertRaises(ValueError):
                d = fixture(1)
                item = d["demo00"]
                run = item["models"]["cycle"][0]
                p = run["pools"]["mean"]
                if bad == "extra":
                    p["raw_predictions"] = [1.,2.]
                if bad == "name":
                    d["</script>"] = d.pop("demo00")
                if bad == "fold":
                    item["n"].pop()
                if bad == "width":
                    item["widths"][-1] = 3
                if bad == "accuracy":
                    p["auc"] = float('nan')
                if bad == "winner":
                    run["best"] = 1
                if bad == "weights":
                    p["weights"] = [.8,.2]
                if bad == "mixture":
                    p["weights"] = [1./4]*4
                if bad == "slot":
                    p["slot"] = 2
                demo.render(d)

    def test_cli_build_once_and_verify(self):
        tables = SimpleNamespace(interactive=fixture)
        with tempfile.TemporaryDirectory() as loc, redirect_stdout(StringIO()), \
             patch.dict(sys.modules, {"research.gate252.tables": tables}), \
             patch.object(demo, "OUTPUT", Path(loc)/"Review.html"):
            with patch.object(sys, "argv", ["demo.py", "--build"]):
                demo.main()
                with self.assertRaises(FileExistsError):
                    demo.main()
            with patch.object(sys, "argv", ["demo.py"]):
                demo.main()
                self.assertEqual(demo.OUTPUT.read_bytes(), demo.render(fixture()))
                demo.OUTPUT.write_bytes(b"edited")
                with self.assertRaises(ValueError):
                    demo.main()
                self.assertEqual(demo.OUTPUT.read_bytes(), b"edited")


if __name__ == "__main__":
    unittest.main()
