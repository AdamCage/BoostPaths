"""Independent observation-level oracle for the offline SharedBoost page."""

from functools import lru_cache
import itertools
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import patch, mock_open, Mock

from research.shared249 import geometry as g


CELLS = (
    (3, 11, 19, 11, 13, 21, 13, 5),
    (11, 19, 11, 3, 5, 13, 21, 13),
    (2, 10, 10, 2, 14, 22, 22, 14),
    (6, 12, 14, 8, 4, 10, 24, 18),
)


@lru_cache(maxsize=None)
def _stats(root, a, b, mask):
    """Expand actual 0/1 rows and solve a ridge regression on centered indicators."""
    table = []
    for group in CELLS:
        part = [(bits, int(i < count))
                for bits, count in zip(itertools.product((0, 1), repeat=3), group, strict=True)
                for i in range(24)]
        table.append(part)
    if root:
        table = [sum(table, [])]
    out = []
    for rows in table:
        right = [(mask >> (2*x[a]+x[b])) & 1 for x, _ in rows]
        rate = sum(right)/len(rows)
        assert 8 <= sum(right) <= len(rows)-8
        hessian = .25+.05/math.sqrt(768)
        x = [r-rate for r in right]
        gradient = math.fsum(t*(y-.5) for t, (_, y) in zip(x, rows))
        denom = 6+hessian*math.fsum(t*t for t in x)
        jump = gradient/denom
        out.append((2*gradient*jump-denom*jump**2, jump))
    return out


def _brute(root, mode, fee, adopt):
    """Consider every axis and every legal allocation after choosing the anchor."""
    axes = [_stats(root, j, j, 12) for j in range(3)]
    totals = [sum(v for v, _ in stats) for stats in axes]
    anchor = totals.index(max(totals))
    assert anchor == 0
    m = len(axes[0])
    candidates = [(q, (j, j, 12), [False]*m) for j, q in enumerate(totals)]
    pairs = [(0, b, code) for b in (1, 2) for code in (1, 2, 4, 8, 6)]
    if root and mode == "scout":
        pairs.append((1, 2, 6))
    if mode != "shared":
        for key in pairs:
            values = _stats(root, *key)
            for flags in itertools.product((False, True), repeat=m):
                if not any(flags) or (mode == "common" and not all(flags)):
                    continue
                q = sum((values[i] if flag else axes[anchor][i])[0]
                        for i, flag in enumerate(flags))
                cost = fee+(0 if mode == "common" else sum(flags)*adopt)
                candidates.append((q-cost, key, flags))
    return max(q for q, _, _ in candidates), len(candidates)


class Geometry(unittest.TestCase):
    def test_self_contained_and_deterministic(self):
        raw = g.render()
        self.assertEqual(raw, g.render())
        self.assertNotIn(b"\r", raw)
        page = raw.decode("utf-8")
        self.assertIn('lang="ru"', page)
        self.assertIn(g.ENGINE, page)
        self.assertNotIn("__ENGINE__", page)
        self.assertNotRegex(page, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(page.count("<script>"), 1)
        self.assertEqual(g.OUTPUT.parts[-3:], ("results", "249", "Geometry.html"))

    def test_cli_build_and_verify_without_artifact(self):
        memory = Mock(name="memory")
        memory.open = mock_open()
        with patch.object(g, "OUTPUT", memory), patch("builtins.print"):
            with patch("sys.argv", ["geometry.py", "--build"]):
                g.main()
                memory.open.assert_called_once_with("xb")
                memory.open().write.assert_called_once_with(g.render())
            with patch("sys.argv", ["geometry.py"]):
                memory.read_bytes.return_value = g.render()
                g.main()
                memory.read_bytes.return_value = b"outdated"
                with self.assertRaises(ValueError):
                    g.main()

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript engine unavailable")
    def test_browser_engine_vs_independent_exhaustion(self):
        page_js = g.render().decode().split("<script>")[1].split("</script>")[0]
        code = g.ENGINE + r"""
const runs=[];
for(const root of [false,true])for(const mode of modes){
  for(const p of [0,.5,2,4.4,6,8.5,8.6,10,14,20]){
    const v=solve(root,mode,0,p),boundary=v.best.net-v.base;
    for(const f of [0,1,DEFAULT,20,40,boundary,Math.max(0,boundary-1e-6)]){
      const game=solve(root,mode,f,p);
      const {rule,count,net,rows,gross,paid,fee}=game.best;
      runs.push([root,mode,f,p,game.base,[rule.a,rule.b,rule.mask],count,net,
        rows.map(r=>[r.joins,r.gain,r.jump,r.cost]),gross,paid,fee,direct(root,mode,f,p)]);
    }
  }
}
console.log(JSON.stringify({cells,runs}));
"""
        proc = subprocess.run(
            ["node", "--v8-pool-size=1", "-"], text=True, capture_output=True,
            input="new Function("+json.dumps(page_js)+");\n"+code, encoding="utf-8",
            timeout=15, check=True,
        )
        output = json.loads(proc.stdout)
        self.assertEqual(output["cells"], [list(c) for c in CELLS])
        self.assertEqual(len(output["runs"]), 560)
        cases = {}
        for root, mode, f, p, base, key, used, net, rows, gross, paid, fee, direct in output["runs"]:
            with self.subTest(root=root, mode=mode, opening=f, adoption=p):
                oracle, n = _brute(root, mode, f, p)
                self.assertAlmostEqual(oracle, net, places=9)
                self.assertAlmostEqual(oracle, direct["maximum"], places=9)
                self.assertEqual(n, direct["tried"])
                anchor = _stats(root, 0, 0, 12)
                self.assertEqual(len(rows), len(anchor))
                self.assertAlmostEqual(base, sum(a for a, _ in anchor))
                self.assertEqual(used, sum(row[0] for row in rows))
                self.assertEqual(paid, 0 if mode == "common" else used*p)
                self.assertEqual(fee, f if used else 0)
                self.assertAlmostEqual(gross-paid-fee, net)
                self.assertAlmostEqual(gross, sum(row[1] for row in rows))
                if net <= base+1e-10:
                    self.assertEqual(key, [0, 0, 12])
                if mode == "common" and used:
                    self.assertEqual(used, len(anchor))
                for i, (joins, gain, jump, cost) in enumerate(rows):
                    axis, value = anchor[i], _stats(root, *key)[i]
                    self.assertAlmostEqual(gain, (value if joins else axis)[0])
                    self.assertAlmostEqual(jump, (value if joins else axis)[1])
                    if mode != "common" and used:
                        self.assertEqual(joins, value[0] > axis[0]+p)
                    self.assertEqual(cost, p if joins and mode != "common" else 0)
                if math.isclose(f, 2*math.log(10)):
                    cases[root, mode, p] = (key, [i+1 for i, row in enumerate(rows) if row[0]])
        self.assertEqual(cases[False, "selective", 2], ([0, 1, 6], [1, 2, 4]))
        self.assertEqual(cases[False, "selective", 10], ([0, 1, 8], [4]))
        self.assertEqual(cases[False, "common", 2], ([0, 0, 12], []))
        self.assertEqual(cases[True, "scout", 2], ([1, 2, 6], [1]))
        self.assertEqual(cases[True, "selective", 2], ([0, 0, 12], []))


if __name__ == "__main__":
    unittest.main()
