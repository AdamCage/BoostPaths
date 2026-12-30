"""Offline checks for the synthetic level in the Geometry illustration."""

from itertools import product
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import Mock, mock_open, patch

from research.pooled248 import geometry


def _stats(counts, cut):
    """Build the centered predictor and Hessian directly on 108 observations."""
    rows = [(x, int(j < n)) for x, n in enumerate(counts, 1) for j in range(36)]
    s = sum(x > cut for x, _ in rows) / len(rows)
    z = math.fsum(((x > cut) - s) * (y - .5) for x, y in rows)
    d = 6 + math.fsum(.25 * ((x > cut) - s) ** 2 for x, _ in rows)
    return z, d


def _oracle(stats, price, rho, k):
    """Optimize all 64 fixed memberships directly, including the empty one."""
    def value(flags):
        # The center equals the arithmetic mean of the fitted shared jumps.
        active = [node[k] for flag, node in zip(flags, stats) if flag]
        if active:
            beta = (sum(z/(d+rho) for z, d in active)
                    / (len(active)-sum(rho/(d+rho) for _, d in active)))
        else:
            beta = 0.
        score = 0.
        for flag, node in zip(flags, stats):
            if flag:
                z, d = node[k]
                a = (z+rho*beta)/(d+rho)
                score += 2*z*a - d*a*a - rho*(a-beta)**2
            else:
                score += max(0., max(z*z/d for z, d in node)-price)
        return score

    return max(value(flags) for flags in product([True, False], repeat=len(stats)))


class Geometry(unittest.TestCase):
    def test_portable(self):
        raw = geometry.render()
        self.assertEqual(raw, geometry.render())
        self.assertNotIn(b"\r", raw)
        page = raw.decode("utf-8")
        self.assertIn('lang="ru"', page)
        self.assertIn(geometry.ENGINE, page)
        self.assertNotIn("__ENGINE__", page)
        self.assertNotRegex(page, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(page.count("<script>"), 1)

    def test_build_and_verify_in_memory(self):
        file = Mock(name="memory")
        file.open = mock_open()
        with patch.object(geometry, "OUTPUT", file), patch("builtins.print"):
            with patch("sys.argv", ["geometry.py", "--build"]):
                geometry.main()
                file.open.assert_called_once_with("xb")
                file.open().write.assert_called_once_with(geometry.render())
            with patch("sys.argv", ["geometry.py"]):
                file.read_bytes.return_value = geometry.render()
                geometry.main()
                file.read_bytes.return_value = b"stale"
                with self.assertRaises(ValueError):
                    geometry.main()

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript engine unavailable")
    def test_all_subsets_and_jump_reconstruction(self):
        page_js = geometry.render().decode().split("<script>")[1].split("</script>")[0]
        code = geometry.ENGINE + r"""
const runs=[];
for(const p of [0,.1,.5,2,4,6,6.75,8,10,12,16,18]){
  for(const r of [0,1,6,24,96])runs.push(solution(p,r));
}
console.log(JSON.stringify({counts,runs}));
"""
        # Parse the full page script as well as running the pure engine.
        proc = subprocess.run(
            ["node", "--v8-pool-size=1", "-"], text=True, capture_output=True,
            input="new Function("+json.dumps(page_js)+");\n"+code, encoding="utf-8",
            timeout=15, check=True,
        )
        output = json.loads(proc.stdout)
        self.assertEqual(len(output["counts"]), 6)
        for group in output["counts"]:
            self.assertEqual(sum(group), 54)
            self.assertTrue(all(0 <= n <= 36 for n in group))
        stats = [[_stats(g, k) for k in (1, 2)] for g in output["counts"]]
        self.assertEqual(len(output["runs"]), 60)
        presets = {}
        for case in output["runs"]:
            p, r = case["price"], case["rho"]
            with self.subTest(price=p, rho=r):
                opt = case["options"]
                self.assertEqual(len(opt), 2)
                for k, option in enumerate(opt):
                    score = _oracle(stats, p, r, k)
                    self.assertAlmostEqual(option["total"], score, places=10)
                    self.assertAlmostEqual(option["total"], option["base"]+option["gain"])
                    beta = option["beta"] or 0.
                    actual, share = 0., []
                    for row, node in zip(option["rows"], stats, strict=True):
                        self.assertGreaterEqual(row["bonus"], 0)
                        self.assertLessEqual(row["bonus"], p+1e-10)
                        a = row["jump"]
                        if row["kind"] == "stop":
                            self.assertIsNone(row["cut"])
                            self.assertEqual(a, 0)
                            self.assertEqual(row["backup"], 0)
                            continue
                        z, d = node[row["cut"]]
                        actual += 2*z*a-d*a*a
                        if row["kind"] == "common":
                            self.assertEqual(row["cut"], k)
                            self.assertAlmostEqual(a*(d+r), z+r*beta)
                            share.append(a)
                            actual -= r*(a-beta)**2
                        else:
                            self.assertEqual(row["kind"], "local")
                            self.assertAlmostEqual(a*d, z)
                            actual -= p
                    self.assertAlmostEqual(actual, score, places=9)
                    if share and r:
                        self.assertAlmostEqual(sum(share)/len(share), beta, places=9)
                expected = None if not p else int(opt[1]["total"] > opt[0]["total"]+1e-10)
                self.assertEqual(case["winner"], expected)
                rows = opt[expected or 0]["rows"]
                presets[p, r] = (expected, sum(c["kind"] == "common" for c in rows),
                                 sum(c["kind"] == "stop" for c in rows))
        self.assertEqual(presets[0, 24], (None, 0, 0))
        self.assertEqual(presets[8, 0], (0, 6, 0))
        self.assertEqual(presets[8, 24], (1, 4, 0))
        self.assertEqual(presets[12, 24], (0, 5, 1))


if __name__ == "__main__":
    unittest.main()
