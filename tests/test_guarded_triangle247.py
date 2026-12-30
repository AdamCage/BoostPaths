"""Independent arithmetic checks of the offline GuardBoost illustration."""

from itertools import combinations
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import Mock, mock_open, patch

from research.guarded247 import triangle


def _losses(a, b, k):
    logits = (3*a, a, a, 3*b, b, b) + (0.0,)*6

    def delta(moved):
        # The six negative logits are identical. All negative subsets of the
        # requested size give the same loss, so choose the first such subset.
        labels = [i not in moved for i in range(6)] + [i < len(moved) for i in range(6)]
        losses = [math.log1p(math.exp(-z if y else z)) for z, y in zip(logits, labels)]
        return math.fsum(losses)/12 - math.log(2)

    return delta(()), max(delta(s) for i in range(k+1) for s in combinations(range(6), i))


class GuardTriangle(unittest.TestCase):
    def test_self_contained(self):
        data = triangle.render()
        self.assertEqual(data, triangle.render())
        html = data.decode("utf-8")
        self.assertIn('lang="ru"', html)
        self.assertIn(triangle.ENGINE, html)
        self.assertNotIn("__ENGINE__", html)
        self.assertNotRegex(html, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(html.count("<script>"), 1)

    def test_build_and_check_without_writing(self):
        output = Mock(name="memory")
        output.open = mock_open()
        with patch.object(triangle, "OUTPUT", output), patch("builtins.print"):
            with patch("sys.argv", ["triangle.py", "--build"]):
                triangle.main()
                output.open.assert_called_once_with("xb")
                output.open().write.assert_called_once_with(triangle.render())
            with patch("sys.argv", ["triangle.py"]):
                output.read_bytes.return_value = triangle.render()
                triangle.main()
                output.read_bytes.return_value = b"stale"
                with self.assertRaises(ValueError):
                    triangle.main()

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript engine unavailable")
    def test_browser_math_against_all_exchanges(self):
        program = triangle.ENGINE + r"""
const output=[];
for(let k=0;k<=6;k++){
  const best=optimum(k),edge=optimum(k,true),samples=[];
  for(let i=0;i<=10;i++)for(let j=0;j<=10-i;j++){
    const a=i/10,b=j/10;
    const projected=weights(...fromPlane(...toPlane(a,b)));
    samples.push([score(a,b,k),field(a,b,k),projected]);
  }
  output.push([best,edge,samples]);
}
console.log(JSON.stringify(output));
"""
        proc = subprocess.run(
            ["node", "--v8-pool-size=1", "-"], input=program, text=True,
            encoding="utf-8", timeout=15, check=True, capture_output=True,
        )
        output = json.loads(proc.stdout)
        self.assertEqual(len(output), 7)
        for k, (best, edge, samples) in enumerate(output):
            with self.subTest(k=k):
                expected = (0.5, 0.39858424697493533, 0, 0, 0, 0, 0)[k]
                self.assertAlmostEqual(best["a"], expected, places=14)
                self.assertAlmostEqual(best["b"], expected, places=14)
                self.assertAlmostEqual(best["o"], 1-2*expected, places=14)
                self.assertEqual(edge["a"], int(k == 0))
                self.assertEqual(edge["b"], 0)
                for d in (best, edge):
                    self.assertAlmostEqual(d["worst"], _losses(d["a"], d["b"], k)[1], places=14)
                for d, heat, projected in samples:
                    a, b = d["a"], d["b"]
                    self.assertAlmostEqual(a, projected[0], places=14)
                    self.assertAlmostEqual(b, projected[1], places=14)
                    clean, worst = _losses(a, b, k)
                    self.assertAlmostEqual(d["clean"], clean, places=14)
                    self.assertAlmostEqual(d["worst"], worst, places=14)
                    self.assertAlmostEqual(d["extra"], worst-clean, places=14)
                    self.assertAlmostEqual(heat, worst, places=14)
                    self.assertLessEqual(best["worst"], worst+1e-14)
                    self.assertLessEqual(len(d["indices"]), k)
                    self.assertEqual(len(d["indices"]), len(set(d["indices"])))
                    witness = sum(d["z"][i] for i in d["indices"])/12
                    self.assertAlmostEqual(witness, worst-clean, places=14)
                    if k == 1 and (a == 0) != (b == 0):
                        self.assertGreater(worst, 0)
        self.assertAlmostEqual(output[1][0]["worst"], -0.031688443029456656, places=14)


if __name__ == "__main__":
    unittest.main()
