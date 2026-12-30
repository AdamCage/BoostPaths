"""Audit studies 227 and 228, including the diagnostic subgroup counts in the text."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, archive, require
from research.compete227.check import check227
from research.mixed228.population import check_population
from research.mixed228.check import check228

MANIFEST = RESULTS/"228/manifest.json"


def extra():
    rows = archive(227,216)
    choices = [r["traces"]["all"]["sequence"] for r in rows]
    totals = [sum(seq.count(k) for seq in choices) for k in ("next","pair","switch","contrast")]
    require(totals==[42703,1015,1169,401] and sum(set(s)!={"next"} for s in choices)==190
            and sum("contrast" in s or "switch" in s for s in choices)==182,"227 action counts")
    require(sum(len(r["traces"]["plain"]["sequence"]) for r in rows)==50954,"227 original rounds")
    d = []
    for r in rows:
        new,prev = r["records"]["all"],r["records"]["plain"]
        d.append((new["path_losses"][1]-prev["path_losses"][1],new["logloss"]-prev["logloss"]))
    for label,sign in (("lower",-1),("same",0),("higher",1)):
        subset = [(v,w) for v,w in d if int(v>1.e-12)-int(v< -1.e-12)==sign]
        values = [w for v,w in subset]
        print(f"227 path validation {label}, n={len(values)}, average external delta {mean(values):+.9f}, "
              f"wins {sum(v< -1.e-12 for v in values)}, losses {sum(v>1.e-12 for v in values)}")
    rows = [r for r in archive(228,256) if r["model"]=="all" and r["case"]=="dominant"]
    count = 0
    for r in rows:
        rule,cols = r["info"]["rule"],r["fields"]
        selected = {rule[k]["column"] for k in ("left","right")}
        require(cols[6] in selected and len(selected.intersection(cols[4:6]))==1,"228 dominant pair")
        count += set(rule["columns"])==set(cols[:4])
    require(len(rows)==16 and count==11,"228 dominant selector")
    print("228 dominant recovered the four selector columns 11 times in 16 fits.")


def hashes():
    files = {RESULTS/"226/manifest.json",ROOT/"output/pdf/HiddenSwitch.pdf"}
    files.update((ROOT/"src/boostpaths/step_switch").glob("*.py"))
    for n,folder in ((227,"compete227"),(228,"mixed228")):
        files.add(ROOT/f"research/{n}.md")
        files.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        files.update((ROOT/"tests").glob(f"test_*{n}*.py"))
        files.update(p for p in (RESULTS/str(n)).iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(files):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def verify(seal):
    sums = hashes()
    check227()
    check_population()
    check228()
    extra()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"227-228 manifest")
    print("227-228 paper, results and",len(sums),"file hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"227-228 arguments")
    verify(sys.argv[1:]==["--seal"])
