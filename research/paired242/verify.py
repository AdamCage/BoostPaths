"""Validate the six-path tuple study, diagnostic bounds and attribution audits."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.paired242.check import check_runs

MANIFEST = RESULTS/"242/manifest.json"
STAMP = "cca9eaa0d373afb961fc54cfe35659ff25db4b1def882230c2e874fb0f736433"


def hashes():
    paths = {RESULTS/"241/manifest.json",ROOT/"research/242.md"}
    paths.add(ROOT/"output/pdf/TupleWeights.pdf")
    paths.update((ROOT/"src/boostpaths/paired_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*242*.py"))
    paths.update(p for p in (ROOT/"research/paired242").iterdir()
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
    from research.paired242.boundary import verify as boundary
    from research.paired242.certificate import verify as certificates
    from research.paired242.explanations import verify as explanations
    from research.paired242.demo import render
    from research.paired242.compare import render as comparison
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"242 launch")
    check_runs()
    require(len(boundary())==25,"242 critical transition")
    certificates()
    explanations()
    require(render()==(MANIFEST.parent/"Tuples.html").read_bytes(),"242 tuple demonstration")
    require(comparison()==(MANIFEST.parent/"Compare.html").read_bytes(),"242 paired task chart")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"242 manifest")
    print("242 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"242 arguments")
    verify(sys.argv[1:]==["--seal"])
