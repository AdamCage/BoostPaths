"""Standard-library audit for the external block comparison."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.shift239.check import check_runs

MANIFEST = RESULTS/"239/manifest.json"
STAMP = "ef4b5890fc680ddf88970516db4422cf14a4503e8d63b33ff61b9b0c5001ea9e"


def hashes():
    paths = {RESULTS/"238/manifest.json",ROOT/"research/239.md"}
    paths.add(ROOT/"output/pdf/AnchoredLeaves.pdf")
    paths.update((ROOT/"tests").glob("test_*239*.py"))
    paths.update(p for p in (ROOT/"research/shift239").iterdir()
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
    from research.shift239.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"239 launch")
    check_runs()
    require(render()==(MANIFEST.parent/"Shift.html").read_bytes(),"239 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"239 manifest")
    print("239 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"239 arguments")
    verify(sys.argv[1:]==["--seal"])
