"""Recompute the evidence in studies 221-225 using Python's standard library."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS,require
from research.switch221 import report
from research.switch221.check import check221
from research.switch222.check import check222
from research.reuse223.check import check223
from research.reuse223.gaps import gaps
from research.reduce224.check import check224
from research.standalone225.check import check225

FOLDERS = ("switch221","switch222","reuse223","reduce224","standalone225")
MANIFEST = RESULTS/"225/manifest.json"


def hashes():
    files = {RESULTS/"220/manifest.json"}
    for module in ("switch_paths",):
        files.update((ROOT/"src/boostpaths"/module).glob("*.py"))
    for n,folder in enumerate(FOLDERS,221):
        files.add(ROOT/f"research/{n}.md")
        files.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        files.update((ROOT/"tests").glob(f"test_*{n}*.py"))
        files.update(p for p in (RESULTS/str(n)).rglob("*") if p!=MANIFEST and
                     p.suffix in (".json",".jsonl",".csv",".html",".gz"))
    result = {}
    for p in sorted(files):
        b = p.read_bytes()
        if p.suffix in (".py",".md",".html",".jsonl"):
            b = b.replace(b"\r\n",b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return result


def verify(seal=False):
    digest = hashes()
    if not seal:
        require(digest==json.loads(MANIFEST.read_bytes()),"221-225 manifest")
    check221()
    check222()
    check223()
    require((ROOT/"research/reuse223/gaps.md").read_text(encoding="utf-8")==gaps(),"223 gaps")
    check224()
    check225()
    report.check_demo()
    require(report.OUTPUT.read_bytes()==report.build(),"221 interactive report")
    if seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(digest,indent=2,sort_keys=True)+"\n")
    require(digest==hashes()==json.loads(MANIFEST.read_bytes()),"Changed sources or artifacts")
    print(f"221-225 journals, summaries, interactive report and {len(digest)} hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"Expected no arguments or --seal")
    verify(sys.argv[1:]==["--seal"])
