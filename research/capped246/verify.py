"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.capped246 import demo, tables, portable, predictor, labels, ledger as l
from research.capped246.ledger import OUT, FITS, LOCK, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "1020e319ebd790e0904d17350d88f3416b94eac8c46facc71b619c0983305d8d",
    "decisions.json": "5825d4fd587c2fd6c75f1fb3dfacf83bd8317c7f9c1367930b184121293b04d9",
}


def hashes():
    paths = {RESULTS/"245/manifest.json",ROOT/"research/246.md"}
    paths.add(ROOT/"output/pdf/RelayBoost.pdf")
    paths.update((ROOT/"src/boostpaths/capped_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_capped*246*.py"))
    paths.update(p for p in (ROOT/"research/capped246").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(flat="Flat",jump="Jump",catboost="CatBoost",lightgbm="LightGBM",
                 xgboost="XGBoost",relay="Relay")
    def name(p):
        return names[p.split("_")[0]]+(" + G" if p.endswith("_global") else "")
    def grid(en,local,rows):
        def line(cells):
            return "| "+" | ".join(x.replace(".",",") if ru and j else x for j,x in enumerate(cells))+" |"
        cols = (local if ru else en).split("/")
        return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*map(line,rows)])
    s = {(r["policy"],r["scenario"]):r for r in data["summary"]}
    test = {(r["task"],r["policy"]):r["loss"] for r in data["panel"] if r["scenario"]=="matched"}
    def row(p):
        a = s[p,"matched"]
        return [name(p),*(f"{a[k]:.6f}" for k in ("loss","auc","brier")),
                f"{a['used']:.2f}",f"{100*a['share']:.1f}",str(a["saturated"])]
    def paired(r):
        return [name(r["right"]),f"{r['delta']:+.6f}",str(r["wins"]),str(r["losses"]),
                f"{r['loo_low']:+.6f}",f"{r['loo_high']:+.6f}",f"{r['holm']:.4f}"]
    def summary(p):
        return [name(p),*(f"{s[p,sc]['loss']:.6f}" for sc in ("first","three","twelve","one","two"))]
    def controls():
        for key in ("before","through","skip","raw","common_raw","common_global","local","pooled","relay"):
            base = "raw" if key in ("before","through","skip","raw") else "relay"
            v = data["controls"]
            dif = [r[base]-r[key] for r in v]
            yield [key,f"{mean(r[key] for r in v):.6f}",f"{mean(dif):+.6f}",
                   str(sum(z< -tables.EPS for z in dif)),str(sum(z>tables.EPS for z in dif))]
    def label_totals():
        values = list(labels.counts())
        for regime in ("original","preserve","free"):
            g = [r["certified"] for r in values if r["regime"]==regime]
            yield [regime,*(str(sum(v>=k for v in g)) for k in (0,1,5,10,50,100))]
    return dict(
        label_table=grid("References/Zero/One/Five/Ten/Fifty/Hundred",
                         "Опоры/0/1/5/10/50/100",label_totals()),
        outcomes=grid("Method/Log loss/AUC/Brier/Trials/CPU %/Full",
                      "Метод/Log Loss/AUC/Brier/Проб/CPU %/Все 12",map(row,l.POLICIES)),
        tasks=grid("Source/Flat/Jump/Cat/LGB/XGB/Relay","Источник/Flat/Jump/Cat/LGB/XGB/Relay",
                   ([t,*(f"{test[t,p]:.6f}" for p in tables.BASIC)] for t in l.TASKS)),
        primary=grid("Rival/Change/W/L/Min LOO/Max LOO/Holm",
                     "Соперник/Разность/В/П/Мин. LOO/Макс. LOO/Холм",
                     (paired(r) for r in data["paired"] if r["left"]=="flat" and r["holm"] is not None)),
        budgets=grid("Method/First/Three/Twelve/Clock 1/Clock 2",
                     "Метод/Первая/Три/Двенадцать/Часы 1/Часы 2",map(summary,tables.BASIC)),
        controls=grid("Variant/Log loss/Change/W/L","Вариант/Log Loss/Разность/В/П",controls()),
        explanation=grid("Method/Size/Halves/Reserve/Signed/Fixed 5/Fixed 10",
                         "Метод/Размер/Половины/Резерв/Со знаком/При 5 %/При 10 %",
                         ([name(r["policy"]),*(f"{100*r[k]:.1f}" for k in
                           ("frac","half","reserve","signed","fixed_05","fixed_10"))]
                          for r in data["attribution"])),
        sensitivity=grid("References/Queries/At 0.1/At 1/Contrasts/Solved",
                         "Опоры/Объектов/При 0,1/При 1/Условий/Решено",
                         ([r["regime"],*(str(r[k]) for k in
                           ("n","stable_01","stable_1","contrasts","solved"))] for r in data["certificates"])))


def verify(seal=False):
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"246 "+name)
    require(tables.verify()==11,"246 summary tables")
    require(labels.verify()==264,"246 label sensitivity")
    book,rows,fits,meta = tables.inputs()
    require(len(fits)==205 and len(rows)==660,"246 fit coverage")
    data = tables.tables()
    require(len(data["joint"])==264 and all(
        r["lo"] is not None and r["hi"] is not None and isfinite(r["lo"]) and isfinite(r["hi"])
        for r in data["joint"]),"246 finite joint bounds")
    require(all(r["supported"] for r in data["sensitivity"]),"Unaffordable first trial")
    for ru,path in ((True,ROOT/"research/246.md"),(False,ROOT/"research/capped246/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"246 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Budget.html").read_bytes(),"246 budget page")
    require(portable.verify()==643,"246 exported trees")
    require(predictor.render()==(OUT/"Relay.html").read_bytes(),"246 local prediction")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"246 manifest")
    print("246 verified",len(sums),"file hashes, 660 validation paths, 205 external evaluations,",
          "12 CSV tables, 264 joint bounds, 643 exported trees and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"246 arguments")
    verify(sys.argv[1:]==["--seal"])
