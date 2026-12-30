"""Audit the recorded paths, selective examples, refits and human-readable summaries."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.angle245 import demo, examples, tables, portable, predictor
from research.angle245.decisions import OUT, FITS, LOCK, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "2740652a012284c70409626cd73233b4fbcefbe0a4bed14c6a8d8f9a3aafae9e",
    "branch.json": "b87896fe5f9b414db4b004386a3cc602b38dc7b57d6be8d28e630cfa5f28b683",
    "transfer.json": "22f633ccb3eaad59292f4d654bc7390c06587ef6d7a5dd3885d4ccb7ab84bdf8",
    "refit.json": "8be596963cbbf964e3d2291ea26e6a3d94bb7fec8edf047824b67fc66747002b",
}


def hashes():
    paths = {RESULTS/"244/manifest.json",ROOT/"research/245.md"}
    paths.add(ROOT/"output/pdf/GateAngles.pdf")
    paths.update((ROOT/"src/boostpaths/angle_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_angle*245*.py"))
    paths.update(p for p in (ROOT/"research/angle245").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def report_tables():
    """Verify the five parallel performance tables and the additional AUC/Brier table."""
    from statistics import mean
    import csv
    def read(name):
        with (OUT/name).open(encoding="utf-8") as file:
            return list(csv.DictReader(file))
    index = {(r["task"],r["model"]):r for r in read("summary.csv")}
    fixed = {(r["task"],r["model"]):r for r in read("fixed_summary.csv")}
    topology = read("gates.csv")
    effects = read("factorial.csv")
    cols = ("year","sgemm","cook","main")
    methods = set(tables.MODELS)
    jump = {"jump","flat","angle","open","residual"}
    focus = {"jump","flat","angle","canopy",*tables.LIBS}
    count = 0
    for report in ("research/245.md","research/angle245/theory.md"):
        rows = (ROOT/report).read_text(encoding="utf-8").splitlines()
        english = "angle245" in report
        checks = [("Year",methods),("B",{"axis","canopy"}),
                  ("Buoys" if english else "Буи",methods),
                  ("Size" if english else "Доля полей",focus),
                  ("Pairs (%)" if english else "Парных узлов, %",jump)]
        if not english:
            checks.append(("AUC трёх задач",focus))
        for header,models in checks:
            def cells(line):
                return [x.strip().replace("**","") for x in line.strip("|").split("|")]
            start, = (i for i,line in enumerate(rows) if line.startswith("| ") and header in cells(line)[1:]
                      and (header!="Year" or "CPU" in line))
            seen = set()
            for line in rows[start+2:start+2+len(models)]:
                label,*values = cells(line)
                m = label.lower()
                seen.add(m)
                def column(source,tasks):
                    return [float(source[t,m]["logloss"]) for t in tasks]
                if header=="Year":
                    expected = column(index,cols)+[float(index["main",m]["cpu"])]
                    decimals = [6,6,6,6,1]
                elif header=="B":
                    expected = [mean(float(r[a]) for r in effects if r["model"]==m and
                                     r["measure"]=="test") for a in "BCDE"]
                    decimals = [6]*4
                elif header in ("Buoys","Буи"):
                    expected = column(index,("nino","video","transfer","jannis"))
                    decimals = [6]*4
                elif header=="AUC трёх задач":
                    expected = [float(index[t,m][k]) for t in ("main","transfer") for k in ("auc","brier")]
                    decimals = [6]*4
                elif header in ("Size","Доля полей"):
                    expected = [100*float(index["main",m][k])
                                for k in ("size","half","reserve","fixed_05","fixed_10")]
                    decimals = [1]*5
                else:
                    share = mean(float(r["share"]) for r in topology if r["task"] in tables.TASKS
                                 and r["model"]==m and r["slot"]=="E")
                    expected = column(fixed,cols)+[100*share]
                    decimals = [6,6,6,6,1]
                for x,y,k in zip(values,expected,decimals,strict=True):
                    require(abs(float(x.replace(",","."))-y)<=.5*10**(-k)+1.e-10,
                            "Incorrect report cell "+report+" "+header+" "+m+" "+x)
                    count += 1
            require(seen==models,"Incorrect report coverage")
    return count


def verify(seal=False):
    sums = hashes()
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"245 "+name)
    require(tables.verify()==10,"245 summary tables")
    require(report_tables()==362,"245 published numerical tables")
    examples.verify()
    require(demo.render()==(OUT/"Angles.html").read_bytes(),"245 interactive report")
    require(portable.verify(require_journal=True)=={"nino":68,"video":48},"245 exported trees")
    require(predictor.render()==(OUT/"Explain.html").read_bytes(),"245 local prediction")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"245 manifest")
    jobs = len(json.loads(LOCK.read_bytes())["refits"])
    print("245 verified",len(sums),"file hashes, 655 validation curves, 198 choices,",
          jobs,"distinct jobs including",len(FITS.read_bytes().splitlines()),
          "new fits, 36 paired contrasts and both exact examples.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"245 arguments")
    verify(sys.argv[1:]==["--seal"])
