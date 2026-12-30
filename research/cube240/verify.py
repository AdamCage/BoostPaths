"""Standard-library audit for smoothing the accepted leaf corrections."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.cube240.check import check_runs

MANIFEST = RESULTS/"240/manifest.json"
STAMP = "b94f12492181fb3a3f930c830578f2790300a97061341bfe1df7461947a9c7c1"


def hashes():
    paths = {RESULTS/"239/manifest.json",ROOT/"research/240.md"}
    paths.add(ROOT/"output/pdf/ReferencePairs.pdf")
    paths.update((ROOT/"src/boostpaths/cube_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*240*.py"))
    paths.update(p for p in (ROOT/"research/cube240").iterdir()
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
    from research.cube240.moments import verify as exact_moments
    from research.cube240.pairs import render as pair_display
    from research.cube240.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"240 launch")
    exact_moments()
    check_runs()
    require(render()==(MANIFEST.parent/"Cube.html").read_bytes(),"240 report")
    require(pair_display()==(MANIFEST.parent/"References.html").read_bytes(),"240 reference demo")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"240 manifest")
    print("240 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"240 arguments")
    verify(sys.argv[1:]==["--seal"])
