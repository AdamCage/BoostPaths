"""Standard-library audit for the signed interaction search and attribution experiment."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.collision234.check import check_runs

MANIFEST = RESULTS/"234/manifest.json"
STAMP = "95ff58c0a86dbdabdc66dfa597a943bdc9b1d60f776bc94b858dc74c0e70bc74"


def hashes():
    paths = {RESULTS/"233/manifest.json",ROOT/"research/234.md"}
    paths.update((ROOT/"src/boostpaths/collision_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*234*.py"))
    paths.update(p for p in (ROOT/"research/collision234").iterdir()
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
    from research.collision234.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"234 launch")
    check_runs()
    require(render()==(MANIFEST.parent/"Collision.html").read_bytes(),"234 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"234 manifest")
    print("234 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"234 arguments")
    verify(sys.argv[1:]==["--seal"])
