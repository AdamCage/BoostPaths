"""Standard-library audit for the conditional interaction experiment."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.conditional235.check import check_runs

MANIFEST = RESULTS/"235/manifest.json"
STAMP = "a7ddfd77db4a34e737dc0fdc023ab7a7e84c481f7964c175637f76ed7f623409"


def hashes():
    paths = {RESULTS/"234/manifest.json",ROOT/"research/235.md"}
    paths.update((ROOT/"src/boostpaths/conditional_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*235*.py"))
    paths.update(p for p in (ROOT/"research/conditional235").iterdir()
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
    from research.conditional235.report import render
    from research.conditional235.support import verify as support
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"235 launch")
    check_runs()
    support()
    require(render()==(MANIFEST.parent/"Conditional.html").read_bytes(),"235 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"235 manifest")
    print("235 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"235 arguments")
    verify(sys.argv[1:]==["--seal"])
