"""Check the self-contained page with invented aggregates and analytic scores."""

import csv
import io
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from research.angle245 import demo


def _source(*, change=None, skip=False, repeat=False, reverse=False):
    rows = [
        dict(task=t, model=m, logloss=.21 + i/100, auc=.84, brier=.12, cpu=99 + j,
             size=.42, half=.76, reserve=.7, fixed_05=.65, fixed_10=.55, ignored="</script>")
        for i, t in enumerate(demo.TASKS) for j, m in enumerate(demo.MODELS)
    ]
    if skip:
        rows.pop()
    if repeat:
        rows.append(rows[0])
    if change:
        rows[0].update(change)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(reversed(rows) if reverse else rows)
    file = Mock()
    file.open.side_effect = lambda **kwargs: io.StringIO(buf.getvalue())
    return file


def _run_js(expression):
    program = demo.CORE + "\nconsole.log(JSON.stringify(" + expression + "));"
    result = subprocess.run(["node", "--v8-pool-size=1", "-"], input=program,
                            capture_output=True, check=True, text=True, timeout=10)
    return json.loads(result.stdout)


class AnglePage(unittest.TestCase):
    def test_self_contained_and_deterministic(self):
        with patch.object(demo, "SUMMARY", _source()):
            page = demo.render()
        self.assertEqual(page, demo._page(demo._read(_source(reverse=True))))
        self.assertNotEqual(page, demo._page(demo._read(_source(change={"cpu": 123}))))
        text = page.decode("utf-8")
        self.assertIn(demo.CORE, text)
        self.assertNotRegex(text, r"(?:https?:|\bsrc\s*=|\bfetch\(|__\w+__)")
        self.assertNotIn("ignored", text)
        self.assertEqual(text.count("</script>"), 3)
        data = json.loads(re.search(r'id="data">(.*?)</script>', text).group(1))
        self.assertEqual(sum(map(len, data.values())), 88)
        self.assertEqual(data["video"]["catboost"]["cpu"], 107)
        self.assertEqual(set(data["main"]["angle"]), set(demo.FIELDS))

    def test_incomplete_or_corrupt_panel(self):
        for args in (dict(skip=True), dict(repeat=True), dict(change={"fixed_10": 1.1}),
                     dict(change={"model": "extra"}), dict(change={"auc": -1}),
                     dict(change={"cpu": "nan"}), dict(change={"logloss": "inf"})):
            with self.subTest(**args), self.assertRaises(ValueError):
                demo._read(_source(**args))

    def test_cli_never_replaces_page(self):
        out = Mock()
        out.open.side_effect = FileExistsError
        out.is_file.return_value = True
        out.read_bytes.return_value = b"expected"
        with patch.object(demo, "OUTPUT", out), patch.object(demo, "render", return_value=b"expected"), \
                patch("builtins.print"):
            with patch.object(sys, "argv", ["demo.py", "--build"]), self.assertRaises(FileExistsError):
                demo.main()
            with patch.object(sys, "argv", ["demo.py"]):
                demo.main()
                out.read_bytes.return_value = b"changed"
                with self.assertRaises(SystemExit):
                    demo.main()
        out.open.assert_called_once_with("xb")

    def test_certificate(self):
        threshold, bound = demo._certificate()
        self.assertEqual(threshold, 88)
        self.assertAlmostEqual(float(bound)*1e15, 3.921381368458257, places=12)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional")
    def test_angles_from_centered_directions(self):
        cases = list(itertools.product([0, 1, 16, 128, 255, 256], [0, .25, 3, 8],
                                       [2, 31, 513], ["xor", "corner"]))
        values = _run_js(json.dumps(cases) + ".map(x=>geometry(...x))")
        self.assertEqual(len(values), len(cases))
        for (m, lam, width, kind), g in zip(cases, values):
            # Weighted inner products of the four explicit cell indicators.
            weights = [(512-m)/4, m/4]*2

            def direction(bits):
                mean = sum(w*b for w, b in zip(weights, bits))/sum(weights)
                return [math.sqrt(w)*(b-mean) for w, b in zip(weights, bits)]

            x = direction([0, 0, 1, 1])
            y = direction([0, int(kind == "xor"), 1, 0])
            v, w = sum(a*a for a in x), sum(b*b for b in y)
            rho = sum(a*b for a, b in zip(x, y))/math.sqrt(v*w)
            sin2 = max(0., 1-rho*rho)
            a, b = v/(v+lam), w/(w+lam)
            # Positive eigenvalue from trace and determinant in the 2-D span.
            gain = .5*(b-a + math.hypot(b-a, 2*math.sqrt(a*b*sin2)))
            residual = a*b*sin2/(a-b*rho*rho) if m else 0
            with self.subTest(m=m, lam=lam, width=width, kind=kind):
                self.assertAlmostEqual(g["theta"], math.acos(rho), places=11)
                self.assertAlmostEqual(g["tau"], 2*math.log(5*(width-1)), places=12)
                self.assertAlmostEqual(g["angle"], gain, places=11)
                self.assertAlmostEqual(g["residual"], residual, places=11)
                self.assertEqual(g["changed"], m*(1 + int(kind == "xor")))
                self.assertEqual(g["charges"]["flat"], 1)
                self.assertEqual(g["charges"]["open"], 0)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional")
    def test_counterexample(self):
        values = _run_js("Array.from({length:511},(_,L)=>example(L))")
        passed = [i for i, v in enumerate(values) if v["benefit"] > v["angle"]]
        self.assertEqual(passed, list(range(88, 511)))
        for i, v in enumerate(values):
            self.assertAlmostEqual(v["benefit"], (i+1)/67, places=11)
            self.assertAlmostEqual(v["population"], -1.220298507462687, places=11)
            self.assertLess(v["benefit"], v["residual"])
        self.assertAlmostEqual(values[204]["angle"], 1.32388879096, places=9)
