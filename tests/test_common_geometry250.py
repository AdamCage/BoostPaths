"""Independent, artifact-free oracle for the TemplateBoost single-level demonstration."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.common250 import geometry as g


CELLS = [[12, 14, 11, 0, 1, 7, 3, 16], [5, 1, 4, 9, 9, 10, 10, 16],
         [1, 15, 15, 10, 6, 3, 0, 14], [16, 6, 8, 8, 16, 7, 3, 0]]
MASKS = [1, 2, 4, 8, 6, 12, 10]


def scores(partner):
    """Expand the 512 observations and solve a centered least-squares problem."""
    result = []
    for counts in CELLS:
        points = [(bits, int(i < count)) for bits, count in zip(
            product((0, 1), repeat=3), counts, strict=True) for i in range(16)]
        assert len(points) == 128 and sum(y for _, y in points) == 64
        row = []
        for mask in MASKS:
            flags = [(mask >> (2*bits[0]+bits[partner+1])) & 1 for bits, _ in points]
            mean = Fraction(sum(flags), len(flags))
            rhs = sum((x-mean)*y for x, (_, y) in zip(flags, points, strict=True))
            curvature = 6+sum((x-mean)**2 for x in flags)/4
            jump = rhs/curvature
            gain = 84*(2*jump*rhs-curvature*jump**2)
            assert gain.denominator == 1
            row.append(int(gain))
        result.append(row)
    return result


def distance(a, b):
    if b < 0:
        return 0
    cells = range(4)
    dif = [((MASKS[a] >> i) & 1) != ((MASKS[b] >> i) & 1) for i in cells]
    return min(dif.count(False), dif.count(True))


def exhaustive(offers):
    best = {}
    seen = 0
    for j, table in offers:
        for t in range(5):
            for local in product(range(-1, 7), repeat=4):
                k = sum(distance(t, i) for i in local)
                b = sum(row[i] for row, i in zip(table, local, strict=True) if i >= 0)
                if k not in best or b > best[k][0]:
                    best[k] = (b, j, t)
                seen += 1
    assert seen == 40960
    return best


class Geometry(unittest.TestCase):
    def test_self_contained_cli(self):
        raw = g.render()
        self.assertEqual(raw, g.render())
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn('lang="ru"', text)
        self.assertIn(g.ENGINE, text)
        self.assertNotIn("__ENGINE__", text)
        self.assertNotRegex(text, r"https?:|<script\s+src|fetch\(|<iframe|@import")
        self.assertEqual(text.count("<script>"), 1)
        self.assertEqual(g.OUTPUT.parts[-3:], ("results", "250", "Geometry.html"))
        with TemporaryDirectory() as name, patch("builtins.print"):
            file = Path(name)/"Geometry.html"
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
    def test_js_exact_path_with_ties(self):
        # The production routine takes binary64 scores. Our integral 84-scaled
        # inputs are representable exactly, including all intersections.
        lib = runpy.run_path(str(Path(__file__).resolve().parents[1]/
                                 "src/boostpaths/common_paths/path.py"))
        offers = [(j, scores(j)) for j in (0, 1)]
        brute = exhaustive(offers)
        axis = max(sum(row[i] for row in table) for _, table in offers for i in (5, 6))
        self.assertEqual(axis, 1866)
        whole = g.render().decode().split("<script>")[1].split("</script>")[0]
        script = "new Function("+json.dumps(whole)+");\n"+g.ENGINE+r"""
const answers=[];
for(let f=0;f<=24;f++){
  const {path}=frontier(f);
  const pts=[[0,1],[4,1],[12,1]];
  for(const {start:[a,b]} of path){
    if(a>0)pts.push([1000*a-1,1000*b]);
    pts.push([a,b],[1000*a+1,1000*b]);
  }
  const tests=pts.map(tau=>{
    const {index,line,rows,gross,net,den}=choose(f,tau);
    return {tau,index,line,rows,gross,net,den,brute:direct(f,tau)};
  });
  answers.push({f,path,tests});
}
console.log(JSON.stringify({cells,masks,Q,answers}));
"""
        proc = subprocess.run(["node", "--v8-pool-size=1", "-"], text=True,
                              input=script, encoding="utf-8", capture_output=True,
                              timeout=20, check=True)
        data = json.loads(proc.stdout)
        self.assertEqual(data["cells"], CELLS)
        self.assertEqual(data["masks"], MASKS)
        self.assertEqual(data["Q"], [q for _, q in offers])
        self.assertEqual(len(data["answers"]), 25)
        for group in data["answers"]:
            fee = group["f"]
            path = lib["frontier"](axis, 84*fee, offers)
            actual = [(84*Fraction(*r["start"]), r["b"], r["k"],
                       None if r["j"] < 0 else r["j"], -1 if r["j"] < 0 else r["t"])
                      for r in group["path"]]
            self.assertEqual(actual, path)
            if fee == 5:
                self.assertEqual([k for _, _, k, _, _ in path], [4, 3, 2, 1, 0])
                self.assertEqual([j for _, _, _, j, _ in path], [0, 0, 1, 0, None])
            for row in group["tests"]:
                tau = Fraction(*row["tau"])
                target = max([(axis, 0)]+[(s-84*(fee+k*tau), -k)
                                          for k, (s, _, _) in brute.items()])
                value = Fraction(row["net"], row["den"])
                line = row["line"]
                self.assertEqual((84*value, -line["k"]), target)
                self.assertEqual(row["brute"], dict(net=row["net"], k=line["k"], tried=40961))
                self.assertEqual(line, group["path"][row["index"]])
                self.assertEqual(row["gross"], line["b"]+84*fee*(line["j"] >= 0))
                self.assertEqual(row["gross"], sum(item["score"] for item in row["rows"]))
                for i, item in enumerate(row["rows"]):
                    q = offers[max(0, line["j"])][1][i]
                    local = line["local"][i]
                    self.assertEqual(item["d"], distance(line["t"], local))
                    self.assertEqual(item["score"], q[local] if local >= 0 else 0)
                    if line["j"] >= 0:
                        self.assertEqual(item["score"]-84*tau*item["d"],
                                         max(u-84*tau*distance(line["t"], r)
                                             for r, u in enumerate(q)))


if __name__ == "__main__":
    unittest.main()
