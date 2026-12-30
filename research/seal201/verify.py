"""Recompute the evidence in studies 201-209 using Python's standard library."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS,archive,require
from research.confirm143.check_scale import _protocol
from research.cpu202.check import audit
from research.fresh203 import influence,report

FOLDERS = ("seal201","cpu202","fresh203","export204","nominal205","grow206","branch207","test208","guard209")
MANIFEST = RESULTS/"209/manifest.json"
PAPER = ROOT/"output/pdf/AlignedRouteBoost.pdf"


def hashes():
    files = {RESULTS/"200/manifest.json",PAPER}
    for module in ("fast_routes","field_routes","grown_routes"):
        files.update((ROOT/"src/boostpaths"/module).glob("*.py"))
    for n,folder in enumerate(FOLDERS,201):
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


def primary():
    lock = _protocol(201)
    require(lock["max_trials"]==512 and lock["patience"]==50,"201 search settings")
    audit(202)
    cfg,_,ledger = audit(203)
    require(len(cfg["order"])==25 and len({m["data_hash"] for m in cfg["data"].values()})==25,
            "203 unique sources")
    known = set(json.loads((RESULTS/"200/protocol.json").read_bytes())["order"]["wide"])
    history = list(archive(200,166))
    seen = {r["data_hash"] for r in history}
    require(not (known | {r["task"] for r in history}).intersection(cfg["order"])
            and not seen.intersection(m["data_hash"] for m in cfg["data"].values()),
            "reused development task or array")
    require(sum(r["trials"] for r in ledger)==10095 and all(r["met"] for r in ledger),
            "203 search totals")
    influence.verify()
    require(report.OUTPUT.read_bytes()==report.build(),"203 interactive report")


def verify(seal=False):
    from research.seal201.extra import check204,check205
    from research.branch207 import report as growth
    from research.guard209.run import check209
    digest = hashes()
    if not seal:
        require(digest==json.loads(MANIFEST.read_bytes()),"201-209 manifest")
    primary()
    check204()
    check205()
    # Building this report first rederives 206, 207 and 208 from their journals.
    require(growth.OUTPUT.read_bytes()==growth.build(),"207 interactive report")
    check209()
    if seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(digest,indent=2,sort_keys=True)+"\n")
    require(digest==hashes()==json.loads(MANIFEST.read_bytes()),"Changed sources or artifacts")
    print(f"201-209 journals, summaries, interactive reports and {len(digest)} hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"Expected no arguments or --seal")
    verify(sys.argv[1:]==["--seal"])
