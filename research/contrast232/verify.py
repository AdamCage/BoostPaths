"""Standard-library audit for the panel, local hierarchy diagnostics and report."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.contrast232.check import check_runs

MANIFEST = RESULTS/"232/manifest.json"
STAMP = "be107113cfe1ee64145e52ea6ad714c4fd1d671069f58ae7c47366998e91e77d"


def hashes():
    paths = {RESULTS/"231/manifest.json",ROOT/"research/232.md"}
    paths.update((ROOT/"src/boostpaths/contrast_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*232*.py"))
    paths.update(p for p in (ROOT/"research/contrast232").iterdir()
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
    from research.contrast232.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"232 launch")
    check_runs()
    require(render()==(MANIFEST.parent/"Contrast.html").read_bytes(),"232 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"232 manifest")
    print("232 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"232 arguments")
    verify(sys.argv[1:]==["--seal"])
