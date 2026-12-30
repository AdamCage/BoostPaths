"""Independent, synthetic checks for the self-contained CornerVote illustration."""
from decimal import Decimal
from itertools import combinations
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.corner251 import geometry as g


def enumerate_line_pieces(loss, labels, row):
    """Reweight the data and inspect the winner between every pair of crossings."""
    n = len(labels)
    c = labels[row]
    d = labels.count(c)
    budget = min(Decimal(d), (Decimal(3*n*d)/(d+1)).sqrt())
    initial = [Decimal(1)]*n
    final = [x-budget/d if y == c else x for x, y in zip(initial, labels)]
    final[row] += budget

    def mean(w):
        return [sum(a*Decimal(str(v)) for a, v in zip(w, col))/n for col in zip(*loss)]

    avg = mean(initial)
    s = [a-b for a, b in zip(mean(final), avg)]
    points = {Decimal(0), Decimal(1)}
    for j, k in combinations(range(len(avg)), 2):
        delta = s[j]-s[k]
        if abs(delta) > Decimal("1e-20"):
            t = (avg[k]-avg[j])/delta
            if Decimal("1e-20") < t < 1-Decimal("1e-20"):
                points.add(t)
    cuts = sorted(points)
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        if hi-lo < Decimal("1e-20"):
            continue
        j = min(range(len(avg)), key=lambda a: avg[a]+s[a]*(lo+hi)/2)
        if out and out[-1][0] == j:
            out[-1][2] = float(hi)
        else:
            out.append([j, float(lo), float(hi)])
    spread = s[out[0][0]]-s[out[-1][0]]
    return out, float(spread/(4*n))


def dual(pieces, scores):
    """Maximise the height at 1/2 of a line below all eligible endpoints."""
    ends = [(t-.5, scores[k]) for k, a, b in pieces for t in (a, b)]
    slopes = [0.]+[(y-v)/(x-u) for (x, y), (u, v) in combinations(ends, 2)
                   if abs(x-u) > 1e-13]
    return max(min(y-t*x for x, y in ends) for t in slopes)


class Transfer(unittest.TestCase):
    def test_isolated_cli(self):
        raw = g.render()
        self.assertEqual(raw, g.render())
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn('lang="ru"', text)
        self.assertIn(g.ENGINE, text)
        self.assertNotIn("__ENGINE__", text)
        self.assertNotRegex(text, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(text.count("<script>"), 1)
        self.assertEqual(g.OUTPUT.parts[-3:], ("results", "251", "Transfer.html"))
        with TemporaryDirectory() as name, patch("builtins.print"):
            file = Path(name)/"Transfer.html"
            with patch.object(g, "OUTPUT", file):
                with patch("sys.argv", ["geometry.py", "--build"]):
                    g.main()
                    self.assertEqual(file.read_bytes(), raw)
                    with self.assertRaises(FileExistsError):
                        g.main()
                with patch("sys.argv", ["geometry.py"]):
                    g.main()
                    file.write_bytes(b"stale")
                    with self.assertRaises(ValueError):
                        g.main()

    @unittest.skipUnless(shutil.which("node"), "JavaScript runtime not installed")
    def test_js_against_crossings_and_dual(self):
        rng = random.Random(251011)
        cases = [
            # Equal loss sums in different orders, also a tie at the right boundary.
            dict(y=[0, 0, 1, 1], loss=[[.1, .2], [.2, .1], [.2, .2], [.1, .1]]),
            dict(y=[0, 0, 1, 1], loss=[[1, 1], [1, 2], [1, 1], [1, 1]]),
            dict(y=[0, 0, 0, 1], loss=[[.1]*3, [.2]*3, [.3]*3, [.1]*3]),
        ]
        for n in range(3, 21):
            y = [0]*(n-n//3)+[1]*(n//3)
            rng.shuffle(y)
            loss = [[rng.randint(1, 600)/100 for _ in range(2+n%4)] for _ in y]
            cases.append(dict(y=y, loss=loss))
        whole = g.render().decode().split("<script>")[1].split("</script>")[0]
        script = "new Function("+json.dumps(whole)+");\n"+g.ENGINE
        script += "\nconst extra="+json.dumps(cases)+";\n"+r"""
const report=[examples.sharp,examples.trio,...extra].map(({loss,y,phi})=>{
  const v=integrate(loss,y),rank=phi?stability(v,phi):null;
  const inspect=y.map((_,i)=>[0,.37,1].map(u=>at(v,y,i,u)));
  const risk=-lower(v,v.avg.map(x=>-x))-v.min;
  return {loss,y,v,rank,inspect,risk};
});
console.log(JSON.stringify(report));
"""
        proc = subprocess.run(["node", "--v8-pool-size=1", "-"], text=True,
                              input=script, encoding="utf-8", capture_output=True,
                              timeout=20, check=True)
        report = json.loads(proc.stdout)
        sharp, trio = report[:2]
        self.assertEqual(sharp["v"]["weights"], [.875, .125])
        self.assertEqual(sharp["v"]["regret"], 1/32)
        self.assertEqual(sharp["v"]["bound"], 1/32)
        self.assertEqual(sharp["risk"], 1/16)
        self.assertAlmostEqual(sharp["rank"]["radius"], 1/3)
        self.assertEqual([x["j"] for x in trio["v"]["intervals"][0]], [0, 1, 2])
        self.assertAlmostEqual(trio["v"]["capacity"][0], math.sqrt(144/7))
        self.assertEqual(trio["v"]["capacity"][1], 2.)
        self.assertEqual(report[3]["v"]["switches"], 0)
        self.assertEqual(report[4]["v"]["weights"], [1., 0., 0.])
        for item in report:
            loss, y, v = item["loss"], item["y"], item["v"]
            n = len(y)
            avg = [sum(col)/n for col in zip(*loss)]
            w = [0.]*len(avg)
            bound = 0.
            worst = 0.
            for i, intervals in enumerate(v["intervals"]):
                parts, charge = enumerate_line_pieces(loss, y, i)
                bound += charge
                worst -= dual(parts, [-a for a in avg])/n
                self.assertEqual(len(intervals), len(parts))
                for (j, lo, hi), part in zip(parts, intervals):
                    self.assertEqual(j, part["j"])
                    self.assertAlmostEqual(lo, part["lo"], places=12)
                    self.assertAlmostEqual(hi, part["hi"], places=12)
                    w[j] += (hi-lo)/n
                for u, info in zip((0, .37, 1), item["inspect"][i]):
                    weights = info["rows"]
                    self.assertGreaterEqual(min(weights), -1e-13)
                    for c in (0, 1):
                        mass = sum(a for a, b in zip(weights, y) if b == c)
                        self.assertAlmostEqual(mass, y.count(c), places=11)
                    d = y.count(y[i])
                    t = min(d, math.sqrt(3*n*d/(d+1)))
                    self.assertAlmostEqual(weights[i], 1+u*t*(1-1/d), places=11)
                    for j, x in enumerate(info["values"]):
                        direct = sum(a*r[j] for a, r in zip(weights, loss))/n
                        self.assertAlmostEqual(x, direct, places=11)
                    self.assertAlmostEqual(info["values"][info["winner"]], min(info["values"]))
            for a, b in zip(w, v["weights"]):
                self.assertAlmostEqual(a, b, places=11)
            self.assertAlmostEqual(sum(w), 1., places=11)
            expected = sum(a*b for a, b in zip(w, avg))
            self.assertAlmostEqual(v["expected"], expected, places=11)
            self.assertAlmostEqual(v["identity"], expected-min(avg), places=11)
            self.assertAlmostEqual(v["regret"], expected-min(avg), places=11)
            self.assertAlmostEqual(v["bound"], bound, places=11)
            self.assertAlmostEqual(item["risk"], worst-min(avg), places=11)
            self.assertLessEqual(item["risk"], 2*bound+1e-11)
            # Odds of an error in the logarithmic pool are the geometric mean.
            blend = sum(math.log1p(math.prod(math.expm1(a)**z for a, z in zip(r, w)))
                        for r in loss)/n
            self.assertAlmostEqual(v["mixture"], blend, places=11)
            self.assertLessEqual(blend, expected+1e-11)


if __name__ == "__main__":
    unittest.main()
