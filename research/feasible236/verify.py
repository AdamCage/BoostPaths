"""Standard-library audit for the support-constrained interaction search."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.feasible236.check import check_runs

MANIFEST = RESULTS/"236/manifest.json"
STAMP = "c96926ff0f57d24f028bd3b1812855991e04398b32f0c639d2299f969008e24f"


def hashes():
    paths = {RESULTS/"235/manifest.json",ROOT/"research/236.md"}
    paths.update((ROOT/"src/boostpaths/feasible_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*236*.py"))
    paths.update(p for p in (ROOT/"research/feasible236").iterdir()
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
    from research.feasible236.report import render
    from research.feasible236.check_truth import check_truth
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"236 launch")
    check_runs()
    check_truth()
    require(render()==(MANIFEST.parent/"Feasible.html").read_bytes(),"236 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"236 manifest")
    print("236 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"236 arguments")
    verify(sys.argv[1:]==["--seal"])
