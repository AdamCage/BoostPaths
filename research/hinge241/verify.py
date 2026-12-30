"""Validate conditional thresholds, interaction bounds and the comparison journals."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.hinge241.check import check_runs

MANIFEST = RESULTS/"241/manifest.json"
STAMP = "61577ea330181ee57332dff5c3dbf7cfe26e9c5add47f919e0d559c4a9a17dca"


def hashes():
    paths = {RESULTS/"240/manifest.json",ROOT/"research/241.md"}
    paths.add(ROOT/"output/pdf/MovingThresholds.pdf")
    paths.update((ROOT/"src/boostpaths/hinge_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*241*.py"))
    paths.update(p for p in (ROOT/"research/hinge241").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def verify(seal=False):
    from research.hinge241.attribution import verify as exact_moments
    from research.hinge241.diagnose import verify as check_tables
    from research.hinge241.demo import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"241 launch")
    exact_moments()
    check_tables()
    check_runs()
    require(render()==(MANIFEST.parent/"Thresholds.html").read_bytes(),"241 interaction demo")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"241 manifest")
    print("241 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"241 arguments")
    verify(sys.argv[1:]==["--seal"])
