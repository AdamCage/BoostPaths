"""Recompute the evidence in studies 210-220 using Python's standard library."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS,require
from research.context210 import errors
from research.pilot211.check import check211
from research.scaled212 import report
from research.scaled212.check import check212
from research.scale213.check import check213
from research.prefix214.check import check214
from research.share215.check import check215
from research.project216.check import check216
from research.revisit217.check import check217
from research.transfer218.check import check218,combined
from research.conditional219.check import check219

FOLDERS = ("context210","pilot211","scaled212","scale213","prefix214","share215",
           "project216","revisit217","transfer218","conditional219","diagnose220")
MANIFEST = RESULTS/"220/manifest.json"
PAPER = ROOT/"output/pdf/SharedEffects.pdf"


def hashes():
    files = {RESULTS/"209/manifest.json",PAPER}
    for module in ("scale_paths","prefix_paths","projected_paths"):
        files.update((ROOT/"src/boostpaths"/module).glob("*.py"))
    for n,folder in enumerate(FOLDERS,210):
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
    from research.diagnose220.check import check220
    digest = hashes()
    if not seal:
        require(digest==json.loads(MANIFEST.read_bytes()),"210-220 manifest")
    require(len(errors.verify())==83,"210 diagnostics")
    check211()
    check212()
    require(report.OUTPUT.read_bytes()==report.build(),"212 interactive report")
    check213(negative_tests=True)
    check214()
    check215()
    check216()
    check217()
    check218()
    for r in combined():
        print(f"108 tasks, {r['model']} vs {r['rival']}, delta {r['delta']:+.7f}, {r['wins']}/{r['ties']}/{r['losses']}")
    check219()
    check220()
    if seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(digest,indent=2,sort_keys=True)+"\n")
    require(digest==hashes()==json.loads(MANIFEST.read_bytes()),"Changed sources or artifacts")
    print(f"210-220 journals, summaries, interactive report and {len(digest)} hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"Expected no arguments or --seal")
    verify(sys.argv[1:]==["--seal"])
