"""Independent, rational checks of the offline fixed-level CycleBoost illustration."""
from fractions import Fraction as F
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.gate252 import geometry as g


def parent(raw, mask, l2):
    """Work with rational centered scores and verify every legal checkerboard move."""
    q, *positive = raw
    bits = [(mask >> j) & 1 for j in range(4)]
    mu = F(sum(bits), 4)

    def gradient(p):
        return sum((F(s)-F(q, 2))*(a-mu) for s, a in zip(p, bits))

    z = gradient(positive)
    d = F(l2) + F(q, 4)*sum((a-mu)**2 for a in bits)
    k = bits[0]-bits[1]-bits[2]+bits[3]
    legal = []
    for s in range(-q, q+1):
        p = [a+s*b for a, b in zip(positive, (1, -1, -1, 1))]
        if min(p) < 0 or max(p) > q:
            continue
        assert p[0]+p[1] == positive[0]+positive[1]
        assert p[0]+p[2] == positive[0]+positive[2]
        assert gradient(p) == z+k*s
        legal.append(s)
    assert legal == list(range(legal[0], legal[-1]+1))
    return z, d, k, min(legal), max(legal)


def exact(w, r, upper, budget):
    """Interpolate linearly between rational breakpoints, without bisection."""
    def take(tau):
        return [min(c, max(F(0), target-tau/weight))
                for weight, target, c in zip(w, r, upper)]

    events = {F(0)}
    for a, b, u in zip(w, r, upper):
        events.add(a*b)
        events.add(max(F(0), a*(b-u)))
    low = F(0)
    if sum(take(low)) <= budget:
        return take(low), low
    if not budget:
        # At zero the multiplier is nonunique. The kernel uses the largest
        # unconstrained marginal value, even for an immobile parent.
        return take(max(events)), max(events)
    for high in sorted(events)[1:]:
        before, after = sum(take(low)), sum(take(high))
        if after <= budget:
            root = low+(high-low)*(before-budget)/(before-after)
            return take(root), root
        low = high
    raise AssertionError("No crossing")


def oracle(params, budget):
    """Score the two integer problems by ordering discrete marginal reductions."""
    w, r, caps = [], [], []
    for z, d, k, lo, hi in params:
        w.append(k*k/d)
        r.append(abs(z/k))
        caps.append(F(-lo if z*k > 0 else hi))
    t, tau = exact(w, r, caps, budget)
    midpoint, _ = exact(w, [F(1, 2)]*len(w), [1]*len(w), budget)
    bound = sum(a*x*(1-x) for a, x in zip(w, midpoint))
    spend = [x if p[0]*p[2] <= 0 else -x for x, p in zip(t, params)]
    b = [(z+k*s)/d for (z, d, k, _, _), s in zip(params, spend)]
    worst = sum(j*j*p[1] for j, p in zip(b, params))
    clean = sum(j*(2*p[0]-p[1]*j) for j, p in zip(b, params))
    fixed, after = [], []
    for (z, d, k, lo, hi), jump in zip(params, b):
        for direction, cap in [(-1, -lo), (1, hi)]:
            for a in range(cap):
                v = z+k*direction*a
                fixed.append(max(F(0), -2*k*direction*jump))
                after.append(max(F(0), (v*v-(v+k*direction)**2)/d))
    nominal = sum(z*z/d for z, d, *_ in params)
    guaranteed = clean-sum(sorted(fixed, reverse=True)[:budget])
    assert guaranteed == worst
    value = nominal-sum(sorted(after, reverse=True)[:budget])
    return dict(b=b, s=spend, worst=worst, clean=clean, bound=bound,
                tau=tau, spent=sum(t), after=value, delta=value-worst)


class Cycles(unittest.TestCase):
    def test_isolated_cli(self):
        raw = g.render()
        self.assertEqual(raw, g.render())
        self.assertNotIn(b"\r", raw)
        page = raw.decode("utf-8")
        self.assertIn('lang="ru"', page)
        self.assertIn(g.ENGINE, page)
        self.assertNotIn("__ENGINE__", page)
        self.assertNotRegex(page, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(page.count("<script>"), 1)
        self.assertEqual(g.OUTPUT.parts[-3:], ("results", "252", "Cycles.html"))
        with TemporaryDirectory() as name, patch("builtins.print"):
            file = Path(name)/"Cycles.html"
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
    def test_signed_integer_games_and_saddle(self):
        whole = g.render().decode().split("<script>")[1].split("</script>")[0]
        script = "new Function("+json.dumps(whole)+");\n"+g.ENGINE+r"""
const checks=[];
for(const key of Object.keys(examples))for(const l2 of [1,6,12.5,16]){
  for(const mask of [0,...masks]){
    const g=game(key,l2,mask);
    checks.push({data:examples[key].parents,g,mask,values:Array.from({length:maxK+1},(_,k)=>solve(g,k))});
  }
}
console.log(JSON.stringify(checks));
"""
        proc = subprocess.run(["node", "--v8-pool-size=1", "-"], text=True,
                              input=script, encoding="utf-8", capture_output=True,
                              timeout=20, check=True)
        checks = json.loads(proc.stdout)
        self.assertEqual(len(checks), 72)
        for group in checks:
            game, rows = group["g"], group["data"]
            mask, l2, name = game["mask"], game["l2"], game["key"]
            params = [parent(row, mask, l2) for row in rows]
            self.assertEqual(game["nominee"], 6)
            self.assertEqual(mask, group["mask"] or game["nominee"])
            self.assertEqual(game["budget"], math.ceil(math.sqrt(sum(q[0] for q in rows)/16)))
            for row, (z, d, k, lo, hi) in zip(game["rows"], params):
                self.assertEqual([row[key] for key in ("z", "d", "k", "lo", "hi")],
                                 [z, d, k, lo, hi])
            axis = sum(z*z/d for z, d, *_ in (parent(r, 12, l2) for r in rows))
            self.assertAlmostEqual(game["axis"], float(axis), places=11)
            self.assertAlmostEqual(game["nominal"], float(sum(z*z/d for z, d, *_ in params)))
            self.assertEqual(len(group["values"]), 13)
            for K, actual in enumerate(group["values"]):
                target = oracle(params, K)
                for key in ("worst", "bound", "clean", "tau", "spent", "delta"):
                    self.assertAlmostEqual(actual[key], float(target[key]), places=10,
                                           msg=(name, mask, l2, K, key))
                for key in ("b", "s"):
                    for x, y in zip(actual[key], target[key], strict=True):
                        self.assertAlmostEqual(x, float(y), places=11)
                joint = actual["oracle"]
                self.assertAlmostEqual(joint["fixed"], float(target["worst"]), places=10)
                self.assertAlmostEqual(joint["after"], float(target["after"]), places=10)
                for label in ("first", "second"):
                    self.assertLessEqual(sum(map(abs, joint[label])), K)
                    total = F(0)
                    for (z, d, k, lo, hi), j, s in zip(params, target["b"], joint[label]):
                        self.assertIsInstance(s, int)
                        self.assertTrue(lo <= s <= hi)
                        a = z+k*s
                        total += (2*a-d*j)*j if label == "first" else a*a/d
                    self.assertAlmostEqual(float(total), joint["fixed" if label == "first" else "after"])
                self.assertEqual(actual["passed"], target["worst"] > axis+2*math.log(5)+1e-10)
                if name in ("odd", "even"):
                    self.assertEqual(target["delta"], target["bound"])
                elif mask == 6 and l2 == 6:
                    self.assertEqual(actual["passed"], K < 4)
                    self.assertEqual(actual["s"][2], 0.)
                if name == "odd" and K == 1:
                    w = [k*k/d for _, d, k, *_ in params]
                    self.assertEqual(target["delta"], sum(w)/4-1/(4*sum(1/a for a in w)))
                if name == "even" and K == 2 and mask == 6 and l2 == 6:
                    self.assertEqual((target["worst"], target["after"]), (0, F(1, 2)))


if __name__ == "__main__":
    unittest.main()
