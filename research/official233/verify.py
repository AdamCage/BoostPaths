"""Standard-library audit for the three published test sets, CPU ledgers and report."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.official233.check import check_runs
from research.official233.coverage import validate as validate_coverage

MANIFEST = RESULTS/"233/manifest.json"
STAMP = "99b85f88ec9528ea11423ea781db0509cd981e5a756a3e2d681db29c26e972d5"


def hashes():
    paths = {RESULTS/"232/manifest.json",ROOT/"research/233.md"}
    paths.update((ROOT/"src/boostpaths/transition_audit").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*233*.py"))
    paths.update(p for p in (ROOT/"research/official233").iterdir()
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
    from research.official233.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"233 launch")
    check_runs()
    validate_coverage()
    require(render()==(MANIFEST.parent/"Official.html").read_bytes(),"233 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"233 manifest")
    print("233 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"233 arguments")
    verify(sys.argv[1:]==["--seal"])
