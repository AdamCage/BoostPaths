"""Independent finite-game and route checks on the actual JavaScript of Relay.html."""
from copy import deepcopy
from itertools import permutations, product
import json
from math import fsum
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from research.capped246 import portable, predictor


def sample():
    # A repeated field, a second pair below a first pair, an early leaf,
    # an axis-only tree, an empty heap position and a constant tree.
    deep = [
        [.012, 0, 0, 0, 0, 12],
        [.07, 3, 0, 5, 0, 1], [-.08, 1, 0, 2, 0, 6],
        [.014, 0, 1, 1, 0, 2], [-.09, 4, 0, 0, 0, 4],
        [.08, 5, 0, 3, 0, 8], [-.24, 0, 1, 0, 1, 12],
        [.21], [-.34], [.07], [-.41], [.19], [-.32], [.11], [.2]
    ]
    early = [[.02, 4, 0, 3, 0, 6], [.027], [-.06, 1, 0, 1, 0, 12], [], [], [-.19], [.13]]
    return dict(prior=-.557, theta=[.03, -.17, .24, -.36],
                cuts=[[2500, 4200], [69000], [1968], [0], [1], [6]],
                x=portable.X.copy(), ref=portable.REF.copy(),
                forest=[deep, early, [[-.04, 5, 0, 5, 0, 12], [.03], [-.12]], [[-.014]]])


def _walk(tree, cuts, x):
    """Use logical predicates and telescope endpoints independently of JS."""
    i, first = 0, None
    path = []
    while len(tree[i]) > 1:
        val, j, u, k, v, mask = tree[i]
        a, b = x[j] > cuts[j][u], x[k] > cuts[k][v]
        take = {12: a, 1: not a and not b, 2: not a and b,
                4: a and not b, 8: a and b, 6: a != b}[mask]
        child = 2*i + 1 + take
        path.append((i, child, 2 if first else int(mask != 12), tree[child][0]-val))
        if mask != 12 and first is None:
            first = (val, tree[child][0])
        i = child
    leaf = tree[i][0]
    p, q = first or (leaf, leaf)
    return (p, q-p, leaf-q), i, path


def _oracle(d, x):
    rows = [_walk(tree, d["cuts"], x) for tree in d["forest"]]
    parts = [fsum(v) for v in zip(*(row[0] for row in rows))]
    a, c, u, v = d["theta"]
    raw = d["prior"] + fsum(t[r[1]][0] for r, t in zip(rows, d["forest"], strict=True))
    relay = d["prior"]+a+(1+c)*parts[0]+(1+c+u)*parts[1]+(1+c+v)*parts[2]
    return (raw, relay, *parts)


def _permutations(d, x, ref):
    """Average over all 720 feature orders. Cached scores include the three parts."""
    values = {row: _oracle(d, row) for row in product(*zip(x, ref))}
    terms = [[[] for _ in range(5)] for _ in range(6)]
    for order in permutations(range(6)):
        row = list(ref)
        before = values[tuple(row)]
        for i in order:
            row[i] = x[i]
            after = values[tuple(row)]
            for j in range(5):
                terms[i][j].append(after[j]-before[j])
            before = after
    return [[fsum(a)/len(a) for a in b] for b in terms]


NODE = shutil.which("node")
SCRIPT = r"""
const page=require("fs").readFileSync(0,"utf8");
const read=id=>page.split('id="'+id+'">')[1].split('</script>')[0];
new Function(read('ui')); // parse the exact UI script as well
const model=JSON.parse(read("model"));
const engine=Function(read("algorithm")+"; return relayEngine;")()(model);
const {x,ref}=model;
const examples=[[x,ref],[ref,x],[x,x],[x.map((a,i)=>i%2?a:ref[i]),ref]];
const detail=process.argv[1]==="small";
if(detail) examples.push([model.cuts.map(a=>a[0]),ref]);
const games=examples.map(([row,r])=>({row,r,...engine.explain(row,r)}));
const probes=detail?Array.from({length:64},(_,m)=>x.map((a,j)=>m>>j&1?a:ref[j])):[];
if(detail) probes.push(model.cuts.map(a=>a[0]));
const paths=probes.map(row=>({row,score:engine.evaluate(row),
    traces:model.forest.map((_,t)=>engine.trace(row,t))}));
console.log(JSON.stringify({games,paths}));
"""


def _node(page, size="small"):
    p = subprocess.run([NODE, "--v8-pool-size=1", "-e", SCRIPT, size],
                       input=page, capture_output=True, timeout=40)
    if p.returncode:
        raise AssertionError(p.stderr.decode("utf-8", "replace"))
    return json.loads(p.stdout)


class TestRelayPage(unittest.TestCase):
    def assertVector(self, got, want, tol=1e-11):
        for x, y in zip(got, want, strict=True):
            self.assertAlmostEqual(x, y, delta=tol)

    def test_self_contained_and_deterministic(self):
        data = sample()
        snapshot = deepcopy(data)
        page = predictor.render(dict(data, slot=2, ignored="</script>"))
        self.assertEqual(predictor.render(data), page)
        with patch.object(portable, "load", return_value=data):
            self.assertEqual(page, predictor.render())
        self.assertEqual(data, snapshot)
        self.assertEqual(json.loads(page.split(b'id="model">')[1].split(b"</script>")[0]), data)
        self.assertIn(predictor.ENGINE.encode(), page)
        self.assertIn(predictor.UI.encode(), page)
        self.assertIn(b"anonymised_mot_test", page)
        self.assertIn("оценки безопасности", page.decode("utf-8"))
        for token in (b"\r", b"__ENGINE__", b"__MODEL__", b"__UI__", b" src=", b"fetch(", b"@import"):
            self.assertNotIn(token, page)

    def test_invalid_export(self):
        d = sample()
        for bad in [dict(theta=[.4]), dict(ref=[1]*5), dict(forest=[]), dict(prior=float("nan")),
                    dict(forest=[[[1, 3, 0, 0, 0, 12]]]), dict(forest=[[[1], [], [2]]]),
                    dict(forest=[[[1, 3, 0, 0, 0, 9], [0], [0]]]),
                    dict(forest=[[[1, 3, 0, 0, -1, 6], [0], [0]]])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                predictor.render(dict(d, **bad))

    def test_build_is_exclusive_and_verification_is_read_only(self):
        blob = predictor.render(sample())
        with (patch.object(portable, "load", return_value=sample()),
              patch.object(predictor, "OUTPUT") as path,
              patch.object(sys, "argv", ["predictor.py"]) as args,
              patch("builtins.print")):
            path.read_bytes.return_value = blob
            predictor.main()
            path.open.assert_not_called()
            path.read_bytes.return_value = blob + b" "
            with self.assertRaises(SystemExit):
                predictor.main()
            path.open.assert_not_called()
            path.read_bytes.return_value = blob
            args.append("--build")
            predictor.main()
            path.open.assert_called_once_with("xb")
            path.open.return_value.__enter__.return_value.write.assert_called_once_with(blob)
            path.open.side_effect = FileExistsError
            with self.assertRaises(FileExistsError):
                predictor.main()

    @unittest.skipUnless(NODE, "Node.js is needed for the JavaScript checks")
    def test_all_steps_and_exact_shapley(self):
        d = sample()
        out = _node(predictor.render(d))
        a, c, u, v = d["theta"]
        weights = [1+c, 1+c+u, 1+c+v]
        for item in out["paths"]:
            x, score, traces = item["row"], item["score"], item["traces"]
            self.assertVector([score["raw"], score["relay"], *score["parts"]], _oracle(d, x))
            self.assertAlmostEqual(fsum(t["relay"] for t in traces) + d["prior"] + a, score["relay"])
            for t, tree in zip(traces, d["forest"], strict=True):
                parts, i, steps = _walk(tree, d["cuts"], x)
                self.assertEqual(t["leaf"], i)
                self.assertVector(t["parts"], parts)
                self.assertAlmostEqual(t["raw"], tree[i][0])
                self.assertAlmostEqual(t["relay"], fsum(p*w for p, w in zip(parts, weights)))
                for step, (j, k, part, jump) in zip(t["path"], steps, strict=True):
                    self.assertEqual((step["node"], step["child"], step["part"]), (j, k, part))
                    self.assertEqual(step["raw"], jump)
                    self.assertAlmostEqual(step["relay"], jump*weights[part])
        for game in out["games"]:
            row, ref = game["row"], game["r"]
            oracle = _permutations(d, row, ref)
            for i, effect in enumerate(oracle):
                self.assertVector([game["rawPhi"][i], game["relayPhi"][i], *game["partsPhi"][i]], effect)
                if row[i] == ref[i]:
                    self.assertEqual(game["relayPhi"][i], 0.)
            for key in ["raw", "relay"]:
                self.assertAlmostEqual(game["score"][key], game["base"][key]+fsum(game[key+"Phi"]))

    @unittest.skipUnless(NODE, "Node.js is needed for the JavaScript checks")
    def test_four_corners_and_xor_on_threshold_equalities(self):
        d = sample()
        d["x"], d["ref"] = d["x"].copy(), d["ref"].copy()
        d["ref"][:2] = [2500, 69000]
        d["forest"] = [[[.1, 0, 0, 1, 0, mask], [-.4], [.3]] for mask in (1, 2, 4, 8, 6, 12)]
        d["theta"] = [0.]*4
        item = _node(predictor.render(d))
        for probe in item["paths"]:
            for trace, tree in zip(probe["traces"], d["forest"]):
                self.assertEqual(trace["leaf"], _walk(tree, d["cuts"], probe["row"])[1])
        for game in item["games"]:
            self.assertVector(game["relayPhi"], game["rawPhi"])

    @unittest.skipUnless(NODE, "Node.js is needed for the JavaScript checks")
    def test_fitted_portable_export_when_available(self):
        if not portable.FILE.is_file():
            self.skipTest("Awaiting the registered portable MOT model")
        d = portable.load()
        page = predictor.render()
        if predictor.OUTPUT.is_file():
            self.assertEqual(page, predictor.OUTPUT.read_bytes())
        for game in _node(page, "export")["games"]:
            row, ref = game["row"], game["r"]
            raw, relay, parts = portable.portable(d, row)
            score = game["score"]
            self.assertVector([score["raw"], score["relay"], *score["parts"]], [raw, relay, *parts], 1e-10)
            for name, (base, effects) in zip(("raw", "relay"), portable.explain(d, row, ref), strict=True):
                self.assertAlmostEqual(game["base"][name], base, delta=1e-10)
                self.assertVector(game[name+"Phi"], effects, 1e-10)
                self.assertAlmostEqual(base+fsum(game[name+"Phi"]), score[name], delta=1e-10)


if __name__ == "__main__":
    unittest.main()
