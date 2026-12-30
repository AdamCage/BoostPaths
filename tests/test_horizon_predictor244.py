"""Independent finite-game and active-constraint checks of the portable viewer."""
from fractions import Fraction
import hashlib
from itertools import product
import json
from math import comb, fsum, isfinite
import shutil
import subprocess
import unittest

from research.horizon244 import predictor as demo


def _brute_game(doc, x, z):
    """Enumerate all hybrid inputs on the changed coordinates only."""
    moved = [j for j in range(len(x)) if x[j] != z[j]]
    p = len(moved)
    scores = []
    for mask in range(1 << p):
        h = z.copy()
        for i, j in enumerate(moved):
            if mask & (1 << i):
                h[j] = x[j]
        scores.append(demo.portable.export.portable(doc, h))
    result = [0.] * len(x)
    for i, j in enumerate(moved):
        bit = 1 << i
        result[j] = fsum(
            (v - scores[k ^ bit]) / (p * comb(p - 1, k.bit_count() - 1))
            for k, v in enumerate(scores) if k & bit)
    return result


def _solve(rows, b):
    a = [list(row) + [v] for row, v in zip(rows, b)]
    for j in range(4):
        r = max(range(j, 4), key=lambda k: abs(a[k][j]))
        if abs(a[r][j]) < 1.e-13:
            return None
        a[r], a[j] = a[j], a[r]
        a[j] = [v / a[j][j] for v in a[j]]
        for k in range(4):
            if k != j:
                a[k] = [v - a[k][j]*w for v, w in zip(a[k], a[j])]
    return [row[-1] for row in a]


def _threshold(base, effects):
    """Minimum on a tie hyperplane using a fourth equation fixing a weight."""
    original = [(a+b)*.5 for a, b in zip(*effects[:2])]
    rank = sorted(range(14), key=lambda j: -abs(original[j]))
    best = (float("inf"), None)
    if abs(original[rank[2]]) == abs(original[rank[3]]):
        return 0., [.5, .5, 0., 0.]
    for j, k, sign, i, v in product(rank[:3], rank[3:], (-1, 1), range(4), (0., .5)):
        direction = 1 if original[j] > 0 else -1
        tie = [direction * row[j] - sign * row[k] for row in effects]
        unit = [float(r == i) for r in range(4)]
        q = _solve([[1.]*4, base, tie, unit], [1., (base[0]+base[1])*.5, 0., v])
        if q and min(q) >= -1.e-11 and max(q) <= .5 + 1.e-11 and sum(q[2:]) < best[0]:
            best = sum(q[2:]), q
    return best


class TestPredictor244(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = demo._model()
        cls.probes = cls.doc["examples"]
        cls.refs = [cls.probes[i] for i in demo.REFERENCES]
        cls.base = [v["raw"] for v in cls.refs]

    def test_self_contained_model(self):
        blob = demo.render()
        self.assertEqual(demo.OUTPUT.read_bytes(), blob)
        self.assertEqual(json.loads(blob.split(b'id="model">')[1].split(b"</script>")[0]), self.doc)
        self.assertIn(demo.ENGINE.encode(), blob)
        self.assertIn(demo.AUDIT.encode(), blob)
        for token in [b"__MODEL__", b"__REFS__", b"__DEFAULT__", b" src=", b"fetch(", b"https://"]:
            self.assertNotIn(token, blob)
        self.assertEqual(len(self.doc["trees"]), 601)

    def test_default_without_javascript(self):
        x = self.probes[demo.DEFAULT]
        phi = [_brute_game(self.doc, x["x"], r["x"]) for r in self.refs]
        for b, row in zip(self.base, phi):
            self.assertAlmostEqual(b+fsum(row), x["raw"], places=10)
        value, q = _threshold(self.base, phi)
        self.assertAlmostEqual(value, .1745388719431752, places=10)
        self.assertAlmostEqual(fsum(a*b for a, b in zip(q, self.base)), sum(self.base[:2])/2, places=11)
        mixed = [fsum(a*b for a, b in zip(q, col)) for col in zip(*phi)]
        old = [(a+b)*.5 for a, b in zip(*phi[:2])]
        self.assertAlmostEqual(mixed[8], mixed[9], places=10)
        self.assertAlmostEqual(mixed[8], 1.2158013114300574, places=10)
        self.assertGreater(abs(old[9]), abs(old[8]))
        self.assertEqual(sorted(range(14), key=lambda j: -abs(old[j]))[:3], [0, 1, 9])

    def test_exact_witness_matches_portable_model(self):
        certified = json.loads(demo.OUTPUT.with_name("witness.json").read_bytes())
        self.assertEqual(certified["model_sha256"], hashlib.sha256(demo.portable.MODEL.read_bytes()).hexdigest())
        self.assertEqual(certified["references"], list(demo.REFERENCES))
        self.assertEqual(certified["sample"], demo.DEFAULT)
        self.assertEqual(certified["critical"], [9, 8, 1])
        self.assertEqual((certified["k"], certified["m"], certified["slack"]), (3, 2, 0))
        q = list(map(Fraction, certified["weights"]))
        self.assertEqual(sum(q), 1)
        self.assertEqual(sum(q[2:]), Fraction(certified["radius"]))
        self.assertTrue(all(0 <= w <= Fraction(1, 2) for w in q))
        self.assertAlmostEqual(float(sum(q[2:])), .1745388719431752, places=12)

    @unittest.skipUnless(shutil.which("node"), "JavaScript cross-check requires Node.js")
    def test_geometry_including_tied_and_constant_backgrounds(self):
        # Signed fields and a negative challenger. The witness exists even
        # though the initial leaders are two positive and one negative.
        source = demo.AUDIT + """
const a=[6,5,-2,1], b=[6,5,-1,-5];
const s=audit([0,0,0,0],[a,a,b,b]);
const tied=audit([0,0,0,0],Array(4).fill([6,5,2,-2]));
const frozen=audit([-1,0,1,2],[a,a,b,b]);
const constant=audit([1,1,1,1],[a,a,a,a]);
console.log(JSON.stringify([s.radius,s.witness.sign,s.more,tied.radius,
  frozen.radius===Infinity,frozen.limit,constant.radius===Infinity,constant.limit]));
"""
        proc = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"], input=source,
                              capture_output=True, check=True, text=True, timeout=10)
        result = json.loads(proc.stdout)
        self.assertAlmostEqual(result[0], 3/7, places=12)
        self.assertEqual(result[1:], [-1, True, 0, True, 0, True, 1])

    @unittest.skipUnless(shutil.which("node"), "JavaScript cross-check requires Node.js")
    def test_javascript_all_presets(self):
        # Read the actual delivered JS and payload. The equations below use
        # the Python controls, not arguments supplied by the JS optimizer.
        source = """
const page=require('fs').readFileSync(process.argv[2],'utf8');
const read=id=>page.split('id="'+id+'">')[1].split('</script>')[0];
const model=JSON.parse(read('model'));
const refs=JSON.parse(process.argv[3]).map(i=>model.examples[i]);
const predict=Function(read('algorithm')+';return analyzer')()(model,refs);
const output=model.examples.map(e=>{
 const a=predict(e.x);
 return {raw:a.raw,values:a.values,r:a.radius,w:a.witness,
         path:[0,Math.floor(a.tick/2),a.tick,1000].map(a.sample)};
});
console.log(JSON.stringify(output));
"""
        proc = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-",
                               str(demo.OUTPUT), json.dumps(demo.REFERENCES)],
                              input=source, capture_output=True, check=True, text=True, timeout=30)
        js = json.loads(proc.stdout)
        self.assertEqual(len(js), len(self.probes))
        for x, got in zip(self.probes, js):
            self.assertEqual(x["raw"], got["raw"])
            self.assertEqual(len(got["values"]), 4)
            for i, (b, row) in enumerate(zip(self.base, got["values"])):
                self.assertAlmostEqual(fsum(row)+b, got["raw"], places=9)
                if i == 2:
                    for observed, known in zip(row, x["phi"], strict=True):
                        self.assertAlmostEqual(observed, known, places=9)
                if x == self.probes[demo.DEFAULT]:
                    brute = _brute_game(self.doc, x["x"], self.refs[i]["x"])
                    for observed, known in zip(row, brute, strict=True):
                        self.assertAlmostEqual(observed, known, places=9)
            radius, _ = _threshold(self.base, got["values"])
            self.assertTrue(isfinite(radius))
            self.assertAlmostEqual(got["r"], radius, places=10)
            start, mid, tie, end = got["path"]
            self.assertEqual(set(start["leaders"]), set(mid["leaders"]))
            self.assertNotEqual(set(start["leaders"]), set(end["leaders"]))
            self.assertAlmostEqual(tie["t"], radius, places=11)
            self.assertGreater(end["t"], radius)
            a, b = [got["w"][k] for k in ("j", "k")]
            self.assertAlmostEqual(abs(tie["phi"][a]), abs(tie["phi"][b]), places=10)
            for u in got["path"]:
                q = u["q"]
                self.assertGreaterEqual(min(q), -1.e-12)
                self.assertLessEqual(max(q), .5+1.e-12)
                self.assertAlmostEqual(sum(q), 1., places=12)
                self.assertAlmostEqual(u["t"], sum(q[2:]), places=12)
                self.assertAlmostEqual(fsum(w*raw for w, raw in zip(q, self.base)),
                                       sum(self.base[:2])/2, places=11)
                self.assertAlmostEqual(fsum(u["phi"])+u["base"], got["raw"], places=9)


if __name__ == "__main__":
    unittest.main()
