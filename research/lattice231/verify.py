"""Standard-library audit for the panel, local hierarchy diagnostics and report."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.lattice231.check import check_runs

MANIFEST = RESULTS/"231/manifest.json"
STAMP = "d3b064b84fe0768e927524acca5f5e62c2459db22a5fdfbc1882ff2287f1b503"


def hashes():
    paths = {RESULTS/"230/manifest.json",ROOT/"research/231.md",ROOT/"output/pdf/LatticeStep.pdf"}
    paths.update((ROOT/"src/boostpaths/lattice_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*231*.py"))
    paths.update(p for p in (ROOT/"research/lattice231").iterdir()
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
    from research.lattice231.summary import validate
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"231 launch")
    check_runs()
    validate()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"231 manifest")
    print("231 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"231 arguments")
    verify(sys.argv[1:]==["--seal"])
