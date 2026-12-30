"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean
from itertools import combinations

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.shared249 import demo, tables, geometry, identity, ledger as l
from research.shared249.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "aa1b7039f6d6106578c0b560a7f391bde952db9f81c4f65b4694c55d0d0cc9f7",
    "decisions.json": "6c555e16624d340cb73fe0ac5a2aa20649cc1bae6708e5db1152d183a3c186de",
}


def hashes():
    paths = {RESULTS/"248/manifest.json",ROOT/"research/249.md"}
    paths.add(ROOT/"output/pdf/SharedBoost.pdf")
    paths.update((ROOT/"src/boostpaths/shared_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_shared*249*.py"))
    paths.update(p for p in (ROOT/"research/shared249").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(shared="SharedBoost",catboost="CatBoost",lightgbm="LightGBM",
                 xgboost="XGBoost")
    def grid(en,local,rows):
        def line(cells):
            return "| "+" | ".join(x.replace(".",",") if ru and j else x for j,x in enumerate(cells))+" |"
        cols = (local if ru else en).split("/")
        return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*map(line,rows)])
    scores = {(r["model"],r["rule"]):r for r in data["summary"] if r["rep"]=="all"}
    diffs = {(r["task"],r["model"]):r["loss"] for r in data["sources"] if r["rule"]=="first"}
    tasks = [v["task"] for v in data["design"] if v["split"]==0]
    def tests(*groups):
        return [r for r in data["paired"] if r["rep"]=="all" and r["group"] in groups]
    def test(r):
        return [names.get(r["rival"],r["rival"]),r["rule"],*(f"{r[k]:+.6f}" for k in ("delta","median")),
                str(r["wins"]),str(r["ties"]),str(r["losses"]),f"{r['holm']:.5f}"]
    def criterion(*groups):
        return grid("Rival/Rule/Mean/Median/W/T/L/Holm","Соперник/Правило/Средняя/Медиана/В/Н/П/Холм",
                    map(test,tests(*groups)))
    def task(t):
        first = diffs[t,"shared"]
        return [t,f"{first:.5f}",*(f"{first-diffs[t,m]:+.5f}" for m in (*l.LIBS,"common"))]
    def metrics(m):
        r = scores[m,"first"]
        return [names.get(m,m),*(f"{r[k]:.6f}" for k in ("loss","auc","brier")),
                f"{r['trees']:.1f}",f"{r['cpu']:.3f}"]
    def volume(r):
        return [r["model"],*(str(r[k]) if r[k] is not None else "-"
                             for k in ("nodes","pairs","xor","continued","mixed","direct"))]
    def limits(m):
        g = [r for r in data["limits"] if r["model"]==m]
        return [names[m],f"{mean(r['afford'] for r in g):.2f}",
                *(str(sum(r[k] for r in g)) for k in ("full","leader","change")),
                *(f"{mean(r[k] for r in g):.3f}" for k in ("spent","left"))]
    def explore(m,b):
        d = [diffs[t,m]-diffs[t,b] for t in tasks]
        high = max(mean(v for k,v in enumerate(d) if k not in pair)
                   for pair in combinations(range(len(tasks)),2))
        return [m,names.get(b,b),f"{mean(d):+.6f}",str(sum(z<-1.e-12 for z in d)),f"{high:+.6f}",
                *(f"{100*(scores[m,'first'][k]-scores[b,'first'][k]):+.3f}"
                  for k in ("frac","fixed10"))]
    def clocks(r):
        return [names[r["rival"]],str(round(r["radius"]*100)),
                *(f"{r[k]:+.6f}" for k in ("lo","hi")),str(r["min_wins"]),str(r["max_wins"])]
    def entries():
        for m in l.MODES:
            yield m,"first"
        for m in l.CORE:
            yield m,"cpu"
    return dict(primary=criterion("first","cpu"),equal=criterion("equal"),ablation=criterion("ablation"),
        quality=grid("Method/First/CPU/Three/Six","Метод/Первая/CPU/Три/Шесть",
                     ([names[m],*(f"{scores[m,r]['loss']:.6f}" for r in l.RULES[:4])] for m in l.CORE)),
        costs=grid("Method/Log loss/AUC/Brier/Trees/CPU",
                   "Метод/Потеря/AUC/Brier/Деревья/CPU",
                   (metrics(m) for m in l.MODES)),
        tasks=grid("Source/Shared/v Cat/v Light/v XGB/v common",
                   "Источник/Shared/к Cat/к Light/к XGB/к common",map(task,tasks)),
        games=grid("Method/Rule/Size/Signed/Fixed 5/Fixed 10/Free 10",
                   "Метод/Правило/Размер/Знаки/Фикс 5/Фикс 10/Своб 10",
                   ([names.get(m,m),a,
                     *(f"{100*scores[m,a][k]:.2f}" for k in ("frac","signed","fixed05","fixed10","free10"))]
                    for m,a in entries())),
        structure=grid("Variant/Nodes/Pairs/XOR/Below/Mixed/Direct",
                       "Вариант/Узлы/Пары/XOR/Глубже/Смеш./Корень",map(volume,data["counts"])),
        sensitivity=grid("Rival/Rule/Low 1/High 1/Low 2/High 2",
                         "Соперник/Правило/Мин 1/Макс 1/Мин 2/Макс 2",
                         ([names[r["rival"]],r["rule"],*(f"{r[k]:+.6f}" for k in ("low","high","low2","high2"))]
                          for r in tests("first","cpu"))),
        posthoc=grid("Variant/Rival/Mean/Wins/High 2/Size/Fixed 10",
                     "Вариант/Соперник/Средняя/Победы/Макс 2/Размер/Фикс 10",
                     (explore(a,b) for a in ("common","selective","scout") for b in l.LIBS)),
        budget=grid("Method/Trials/All six/Sets cap/Changes/Spent/Unused",
                    "Метод/Попытки/Все 6/Лимит/Смены/Расход/Остаток",map(limits,l.CORE)),
        clocks=grid("Rival/Error %/Low/High/Min wins/Max wins",
                    "Соперник/Ошибка %/Мин/Макс/Мин побед/Макс побед",
                    (clocks(r) for r in data["profiles"] if r["radius"] in (.05,.1,.25) and r["inclusive"])),
        scale=grid("Method/Law/Log loss/AUC/Brier/Steps/CPU",
                   "Метод/Закон/Потеря/AUC/Brier/Шаги/CPU",
                   ([names.get(r["model"],r["model"]),r["law"],
                     *(f"{r[k]:.6f}" for k in ("loss","auc","brier")),str(r["trees"]),f"{r['cpu']:.2f}"]
                    for r in data["scale"])))


def verify(seal=False):
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"249 "+name)
    require(len(identity.verify())==54,"Shared tree identity")
    require(tables.verify()==15,"249 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==22 and len(rows)==len(fits)==594,"249 fit coverage")
    data = tables.tables()
    require([len(data[k]) for k in ("design","trials","panel","sources","topology","incumbents",
            "scale","frontiers","profiles","ranges","thresholds")]==[
            66,1914,1914,638,494,1012,12,4863,455,264,6],"249 table sizes")
    for ru,path in ((True,ROOT/"research/249.md"),(False,ROOT/"research/shared249/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"249 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"249 review page")
    require(geometry.render()==(OUT/"Geometry.html").read_bytes(),"249 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"249 manifest")
    print("249 verified",len(sums),"file hashes, 54 identities, 1914 validation paths,",
          "1012 external fits, 12 scale runs, 15 CSV tables, both pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"249 arguments")
    verify(sys.argv[1:]==["--seal"])
