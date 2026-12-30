"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.pooled248 import demo, tables, geometry, ledger as l
from research.pooled248.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "a3a3c6c3063178bd7c4c64f5e4af52991e812bb4b441b278f1f23b0d427fd209",
    "decisions.json": "bb23b49041d7729e6a33aea6721010d0a46da22b6e5f7cc2a832fb7c42fd5fb5",
}


def hashes():
    paths = {RESULTS/"247/manifest.json",ROOT/"research/248.md"}
    paths.add(ROOT/"output/pdf/PooledBoost.pdf")
    paths.update((ROOT/"src/boostpaths/pooled_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_pooled*248*.py"))
    paths.update(p for p in (ROOT/"research/pooled248").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(joint="PooledBoost",catboost="CatBoost",lightgbm="LightGBM",
                 xgboost="XGBoost")
    def grid(en,local,rows):
        def line(cells):
            return "| "+" | ".join(x.replace(".",",") if ru and j else x for j,x in enumerate(cells))+" |"
        cols = (local if ru else en).split("/")
        return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*map(line,rows)])
    scores = {(r["model"],r["rule"]):r for r in data["summary"] if r["rep"]=="all"}
    diffs = {(r["task"],r["model"]):r["loss"] for r in data["sources"] if r["rule"]=="first"}
    def test(r):
        return [names.get(r["rival"],r["rival"]),r["right"],*(f"{r[k]:+.6f}" for k in ("delta","median")),
                str(r["wins"]),str(r["ties"]),str(r["losses"]),f"{r['holm']:.5f}"]
    def criterion(group):
        return grid("Rival/Rule/Mean/Median/W/T/L/Holm","Соперник/Правило/Средняя/Медиана/В/Н/П/Холм",
                    (test(r) for r in data["paired"] if r["rep"]=="all" and r["group"]==group))
    def task(t):
        first = diffs[t,"joint"]
        return [t,f"{first:.5f}",*(f"{first-diffs[t,m]:+.5f}" for m in (*l.LIBS,"axis"))]
    def metrics(m):
        r = scores[m,"first"]
        return [names.get(m,m),*(f"{r[k]:.6f}" for k in ("loss","auc","brier")),
                f"{r['trees']:.1f}",f"{r['cpu']:.3f}"]
    def volume(r):
        return [r["model"],*(str(r[k]) if r[k] is not None else "-"
                             for k in ("nodes","shared","pairs","xor","continued"))]
    return dict(primary=criterion("primary"),secondary=criterion("secondary"),ablation=criterion("ablation"),
        quality=grid("Method/First/Best/Mean/Standard/CPU 3",
                     "Метод/Первая/Лучшая/Среднее/Стандарт/CPU 3",
                     ([names[m],*(f"{scores[m,r]['loss']:.6f}" for r in l.RULES),
                       f"{scores[m,'best']['cpu']:.3f}"] for m in l.CORE)),
        costs=grid("Method/Log loss/AUC/Brier/Trees/CPU",
                   "Метод/Потеря/AUC/Brier/Деревья/CPU",
                   (metrics(m) for m in l.MODES)),
        tasks=grid("Source/Joint/v Cat/v Light/v XGB/v axis",
                   "Источник/Joint/к Cat/к Light/к XGB/к axis",
                   (task(r["task"]) for r in data["design"] if r["split"]==0)),
        pilot=grid("Variant/Grid/Loss/v Cat/v Light/v XGB/Sum",
                   "Вариант/Серия/Потеря/к Cat/к Light/к XGB/Сумма",
                   ([r["variant"],str(r["stage"]),f"{r['loss']:.6f}",
                     *(str(r[k]) for k in (*l.LIBS,"total"))]
                    for r in data["development"] if r["variant"] in
                    ("joint","slow","pooled","joint_l2","slow_l2","slow_strict","slow_common","sparse_slow"))),
        games=grid("Method/Size/Signed/Fixed 5/Fixed 10/Free 10",
                   "Метод/Размер/Знаки/Фикс 5/Фикс 10/Своб 10",
                   ([names.get(m,m),
                     *(f"{100*scores[m,'first'][k]:.2f}" for k in ("frac","signed","fixed05","fixed10","free10"))]
                    for m in l.MODES)),
        structure=grid("Variant/Nodes/Shared/Pairs/XOR/Below",
                       "Вариант/Узлы/Общие/Пары/XOR/Глубже",
                       (volume(r) for r in data["counts"])),
        sensitivity=grid("Rival/Low 1/High 1/Low 2/High 2",
                         "Соперник/Мин 1/Макс 1/Мин 2/Макс 2",
                         ([names[r["rival"]],*(f"{r[k]:+.6f}" for k in ("low","high","low2","high2"))]
                          for r in data["influence"] if r["model"]=="joint")),
        posthoc=grid("Variant/Rival/Mean/Wins/Size gap/Fixed gap",
                     "Вариант/Соперник/Средняя/Победы/Размер/Устойчивость",
                     ([r["model"],names[r["rival"]],f"{r['delta']:+.6f}",str(r["wins"]),
                       *(f"{100*r[k]:+.3f}" for k in ("size_delta","stable_delta"))]
                      for r in data["influence"] if r["model"] in ("axis","shared","uncoupled"))))


def verify(seal=False):
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"248 "+name)
    require(tables.verify()==12,"248 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==18 and len(rows)==len(fits)==810,"248 fit coverage")
    data = tables.tables()
    require([len(data[k]) for k in ("development","design","trials","panel","sources","topology",
            "frontiers","segments","influence")]==[32,54,1242,1458,486,756,54,432,36],"248 table sizes")
    require([sum(r[k] for r in data["frontiers"]) for k in
            ("parents","zero","half","nominal","double","swaps")]==[408,400,153,74,35,37],"248 price path")
    for ru,path in ((True,ROOT/"research/248.md"),(False,ROOT/"research/pooled248/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"248 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"248 review page")
    require(geometry.render()==(OUT/"Geometry.html").read_bytes(),"248 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"248 manifest")
    print("248 verified",len(sums),"file hashes, 2304 development fits, 1242 validation paths,",
          "810 external evaluations, 12 CSV tables, 54 price paths, both local pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"248 arguments")
    verify(sys.argv[1:]==["--seal"])
