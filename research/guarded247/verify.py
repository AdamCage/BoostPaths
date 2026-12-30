"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247 import demo, tables, stress, ledger as l
from research.guarded247.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "7df548939ec9079b9b7e9cf73a7b860ef10be3d3c140904d58b4a5c4369c6f34",
    "decisions.json": "27dd7cb79df26401011e5ebab35daf6782ad8558344e9cdcef92697ce90129cf",
}


def hashes():
    paths = {RESULTS/"246/manifest.json",ROOT/"research/247.md"}
    paths.add(ROOT/"output/pdf/GuardBoost.pdf")
    paths.update((ROOT/"src/boostpaths/guarded_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_guarded*247*.py"))
    paths.update(p for p in (ROOT/"research/guarded247").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(flat="Flat",jump="Jump",catboost="CatBoost",lightgbm="LightGBM",
                 xgboost="XGBoost")
    def grid(en,local,rows):
        def line(cells):
            return "| "+" | ".join(x.replace(".",",") if ru and j else x for j,x in enumerate(cells))+" |"
        cols = (local if ru else en).split("/")
        return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*map(line,rows)])
    scores = {(r["model"],r["rule"]):r for r in data["summary"] if r["rep"]=="all"}
    diffs = {(r["task"],r["model"]):r["loss"] for r in data["sources"] if r["rule"]=="first"}
    def test(r):
        return [names[r["rival"]],r["right"],*(f"{r[k]:+.6f}" for k in ("delta","median")),
                str(r["wins"]),str(r["ties"]),str(r["losses"]),f"{r['holm']:.5f}"]
    def criterion(group):
        return grid("Rival/Rule/Mean/Median/W/T/L/Holm","Соперник/Правило/Средняя/Медиана/В/Н/П/Холм",
                    (test(r) for r in data["paired"] if r["rep"]=="all" and r["group"]==group))
    def control(r):
        return [r["rule"],f"{r['loss']:.6f}",f"{r['worst']:+.6f}",
                *(str(round(r[k]*72)) for k in ("changed","mixed","hurt")),f"{r['harm']:.6f}"]
    def task(t):
        first = diffs[t,"flat"]
        return [t,f"{first:.5f}",*(f"{first-diffs[t,m]:+.5f}" for m in (*l.LIBS,"jump"))]
    def special():
        for (t,j,_),r in stress.verify().items():
            v = r["probes"][str(r["k"])]
            if min(v["left"],v["right"])>=0 and v["upper"]<0:
                e = next(z for z in data["panel"] if z["task"]==t and z["split"]==j
                         and z["model"]=="flat" and z["rule"]=="guard")
                yield [t,str(j),str(r["k"]),str(r["threshold"]),
                       *(f"{v[f]:+.7f}" for f in ("left","right","upper")),f"{e['delta']:+.7f}"]
    return dict(block=grid("Source/Split/k/Stop/B/A/Joint/Test",
                           "Источник/Разрез/k/Стоп/B/A/Смесь/Тест",special()),
        primary=criterion("primary"),secondary=criterion("secondary"),
        quality=grid("Method/First/Best/Mean/Stack/Guard",
                     "Метод/Первая/Лучшая/Среднее/Stack/Guard",
                     ([names[m],*(f"{scores[m,r]['loss']:.6f}" for r in l.RULES[:5])]
                      for m in l.MODES)),
        costs=grid("Method/AUC/Brier/CPU 1/CPU 3/AUC G/Brier G",
                   "Метод/AUC/Brier/CPU 1/CPU 3/AUC G/Brier G",
                   ([names[m],*(f"{scores[m,a][k]:.5f}" for a,k in
                     (("first","auc"),("first","brier"),("first","cpu_max"),("guard","cpu_max"),
                      ("guard","auc"),("guard","brier")))] for m in l.MODES)),
        tasks=grid("Source/Flat/v Cat/v Light/v XGB/v Jump",
                   "Источник/Flat/к Cat/к Light/к XGB/к Jump",
                   (task(r["task"]) for r in data["design"] if r["split"]==0)),
        control=grid("Rule/Loss/Worst/Changed/Mixed/Worse/Harm",
                     "Правило/Потеря/Худшая/Смена/Смесь/Хуже/Ущерб",
                     (control(scores["flat",a]) for a in l.RULES)),
        games=grid("Method/Rule/Size/Signed/Fixed 5/Fixed 10/Free 10",
                   "Метод/Правило/Размер/Знаки/Фикс 5/Фикс 10/Своб 10",
                   ([names[r["model"]],r["rule"],
                     *(f"{100*r[k]:.2f}" for k in ("frac","signed","fixed05","fixed10","free10"))]
                    for r in data["attribution"] if r["rep"]=="all")),
        profile=grid("Support/Center/Zero/Unit/Infinite/Rows/Solved",
                     "Опоры/Центр/Ноль/Единица/Всегда/Строк/Решено",
                     ([r["regime"],*(str(r[k]) for k in ("at_center","zero_stable","unit_stable",
                       "infinite","contrasts","solved"))] for r in data["certificates"])))


def verify(seal=False):
    from research.guarded247 import triangle
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"247 "+name)
    require(tables.verify()==11,"247 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==24 and len(rows)==len(fits)==360,"247 fit coverage")
    data = tables.tables()
    require([len(data[k]) for k in ("trials","panel","sources","joint")]==[1080,2880,960,1728],
            "247 table sizes")
    probes = stress.verify()
    require(len(probes)==72 and sum(
        p["probes"][str(p["k"])]["lower"]>=0 for p in probes.values())==40,"Blocking evidence")
    for ru,path in ((True,ROOT/"research/247.md"),(False,ROOT/"research/guarded247/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"247 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"247 review page")
    require(triangle.render()==(OUT/"Triangle.html").read_bytes(),"247 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"247 manifest")
    print("247 verified",len(sums),"file hashes, 1080 validation paths, 360 external evaluations,",
          "72 blocking profiles, 11 CSV tables, 1728 ranking intervals, both local pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"247 arguments")
    verify(sys.argv[1:]==["--seal"])
