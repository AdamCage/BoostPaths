"""Independent checks for the two 245 exports. No training or raw files."""
import copy
from io import BytesIO
import json
from math import exp, fsum, inf, nextafter
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from research.angle245 import portable, predictor


def direct(doc, x):
    """Traverse in input units, independently of the histogram encoding."""
    total = doc["intercept"]
    paths = []
    for tree, values in zip(doc["rules"], doc["values"], strict=True):
        i = 0
        steps = []
        while i < len(tree) and tree[i][0] != -1:
            j, a, k, b, mask = tree[i]
            p = x[j] > doc["thresholds"][j][a]
            q = x[k] > doc["thresholds"][k][b]
            right = {
                1: not p and not q, 2: not p and q, 4: p and not q,
                8: p and q, 6: p != q, 12: p,
            }[mask]
            steps.append((i, int(p), int(q), int(right)))
            i = 2*i + 1 + right
        total += values[i]
        paths.append((steps, i, values[i]))
    return total, paths


def dividends(doc, x, ref):
    """Distribute the interaction dividend of each subset equally among its fields."""
    n = len(x)
    game = [portable.portable(doc, [u if mask >> j & 1 else ref[j] for j, u in enumerate(x)])
            for mask in range(1 << n)]
    for j in range(n):
        for mask in range(1 << n):
            if mask >> j & 1:
                game[mask] -= game[mask ^ (1 << j)]
    phi = [fsum(delta / mask.bit_count() for mask, delta in enumerate(game) if mask >> j & 1)
           for j in range(n)]
    return game[0], phi


class Exports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = portable.load()

    def test_selected_forests(self):
        for task, (slot, n) in {"nino": ("E", 68), "video": ("A", 48)}.items():
            doc = self.models[task]
            self.assertEqual(doc["key"], [task, 245011, "angle", slot])
            self.assertEqual(len(doc["rules"]), n)
            self.assertEqual(doc["probes"], portable.PROBES[task])
            self.assertEqual(set(doc), {"key", "intercept", "thresholds", "names", "ranges",
                                        "rules", "values", "structure_hash", "probe_hash", "probes"})
            self.assertEqual({r[4] for tree in doc["rules"] for r in tree if r[4] >= 0},
                             {1, 2, 4, 6, 8, 12})

    def test_edge_of_each_histogram(self):
        for doc in self.models.values():
            for j, cuts in enumerate(doc["thresholds"]):
                for i, cut in enumerate(cuts):
                    x = doc["probes"][1].copy()
                    x[j] = cut
                    self.assertEqual(portable._bins(doc, x)[j], i)
                    x[j] = nextafter(cut, inf)
                    self.assertEqual(portable._bins(doc, x)[j], i+1)
                    if i in (0, len(cuts)//2, len(cuts)-1):
                        self.assertEqual(portable.portable(doc, x), direct(doc, x)[0])

    def test_bad_inputs(self):
        doc = self.models["video"]
        for v in ([], [0.]*8, [None]*7, [inf]*7, [float("nan")]*7, [True]*7):
            with self.assertRaises(ValueError):
                portable.portable(doc, v)

    def test_full_game_against_dividends(self):
        for doc in self.models.values():
            x, r = doc["probes"][2:]
            base, phi = portable.explain(doc, x, r)
            y, values = dividends(doc, x, r)
            self.assertEqual(base, y)
            self.assertEqual(base, direct(doc, r)[0])
            self.assertAlmostEqual(base+fsum(phi), direct(doc, x)[0], places=12)
            for a, b in zip(phi, values, strict=True):
                self.assertAlmostEqual(a, b, places=12)
            self.assertEqual(portable.explain(doc, x, x)[1], [0.]*len(x))
            inverse = portable.explain(doc, r, x)[1]
            for a, b in zip(phi, inverse, strict=True):
                self.assertAlmostEqual(a, -b, places=12)

    def test_structure_tampering(self):
        for field in ("thresholds", "rules", "values"):
            doc = copy.deepcopy(self.models["nino"])
            if field == "rules":
                doc["rules"][0][0][4] = 8
            else:
                doc[field][0][0] += 1.e-5
            self.assertNotEqual(doc["structure_hash"], portable.structure_hash(doc))
            with self.assertRaises(ValueError):
                portable._validate("nino", doc, tuple(doc["key"]))

    def test_journal_guard(self):
        keys = portable.winners()
        rows = [dict(key=keys[t], rounds=len(d["rules"]), tree=dict(structure_hash=d["structure_hash"]))
                for t, d in self.models.items()]

        def check(items):
            raw = b"".join(json.dumps(r).encode()+b"\n" for r in items)
            with patch.object(portable, "FITS") as f:
                f.open.return_value = BytesIO(raw)
                portable._archive(self.models, keys)

        check(rows)
        for items in (rows[:1], rows+rows, [*rows[:1], dict(rows[1], tree={"structure_hash": "0"*64})]):
            with self.assertRaises(ValueError):
                check(items)

    def test_no_remote_assets_or_scores(self):
        with patch.object(portable, "load", return_value=self.models):
            page = predictor.render()
        if predictor.OUTPUT.is_file():
            self.assertEqual(page, predictor.OUTPUT.read_bytes())
        text = page.decode("utf-8")
        self.assertIn(predictor.ENGINE, text)
        self.assertNotRegex(text, r"(?:https?:|\bsrc\s*=|\bfetch\(|__MODELS__|__ENGINE__)")
        saved = re.search('<script type="application/json" id="models">(.*?)</script>', text).group(1)
        self.assertEqual(json.loads(saved), self.models)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional")
    def test_browser_engine(self):
        """Compare every tree and all subset contributions at synthetic inputs."""
        pairs = {}
        for task, d in self.models.items():
            first, second, third, fourth = d["probes"]
            on_cuts = [c[len(c)//2] for c in d["thresholds"]]
            above = [nextafter(v, inf) for v in on_cuts]
            pairs[task] = [(second, first), (third, fourth), (on_cuts, above), (first, first)]
        code = predictor.ENGINE + "\nconst data=" + json.dumps(self.models) + ";\n"
        code += "const pairs=" + json.dumps(pairs) + ";\n"
        code += """
const out={};
for(const [task,d] of Object.entries(data)){
 out[task]=pairs[task].map(([x,r])=>{
  const paths=d.rules.map((_,t)=>{
    const p=path(d,x,t);
    return [p.steps.map(s=>[s.k,s.i,s.j,s.side]),p.index,p.value];
  });
  return {a:explain(d,x,r), paths};
 });
}
console.log(JSON.stringify(out));"""
        proc = subprocess.run(["node", "--v8-pool-size=1", "-"], input=code, capture_output=True,
                              timeout=30, check=True, text=True)
        for task, examples in json.loads(proc.stdout).items():
            doc = self.models[task]
            for result, (x, ref) in zip(examples, pairs[task], strict=True):
                raw, paths = direct(doc, x)
                js = result["a"]
                self.assertEqual(result["paths"], json.loads(json.dumps(paths)))
                self.assertEqual(js["raw"], raw)
                self.assertAlmostEqual(js["prob"], 1/(1+exp(-raw)), places=14)
                self.assertEqual(js["n"], 1 << len(x))
                base, phi = portable.explain(doc, x, ref)
                self.assertEqual(js["base"], base)
                self.assertLess(js["error"], 1.e-12)
                game = portable._game(doc, x, ref)
                self.assertEqual([js["game"][str(i)] for i in range(len(game))], game)
                for j, (a, b) in enumerate(zip(js["phi"], phi, strict=True)):
                    self.assertAlmostEqual(a, b, places=12)
                    for k, avg in enumerate(js["marginal"][j]):
                        diffs = [game[i | (1 << j)] - game[i] for i in range(len(game))
                                 if i.bit_count() == k and not i & (1 << j)]
                        self.assertAlmostEqual(avg, fsum(diffs)/len(diffs), places=12)
