"""Standard-library audit for the anchored leaf refinements."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.refit238.check import check_runs

MANIFEST = RESULTS/"238/manifest.json"
STAMP = "260ec049a45a559b7fb0d1f1a97f40a3858d9757cce54281b5a308099a4fb6a2"


def hashes():
    paths = {RESULTS/"237/manifest.json",ROOT/"research/238.md"}
    paths.update((ROOT/"src/boostpaths/refit_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*238*.py"))
    paths.update(p for p in (ROOT/"research/refit238").iterdir()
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
    from research.refit238.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"238 launch")
    check_runs()
    require(render()==(MANIFEST.parent/"Refit.html").read_bytes(),"238 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"238 manifest")
    print("238 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"238 arguments")
    verify(sys.argv[1:]==["--seal"])
