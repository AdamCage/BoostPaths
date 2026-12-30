"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.common250 import tables, identity, proof, ledger as l
from research.common250.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "611c069db33aae02cb8cb8aa5e5e7d1d79675ed51474187c3ef2a37ebdd38706",
    "decisions.json": "f0b921485397ae3da63abcf1d9dc3153f69e19d89948482f9c035dd38b74350e",
}


def hashes():
    paths = {RESULTS/"249/manifest.json",ROOT/"research/250.md"}
    paths.add(ROOT/"output/pdf/TemplateBoost.pdf")
    paths.update((ROOT/"src/boostpaths/common_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_common*250*.py"))
    paths.update(p for p in (ROOT/"research/common250").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html",".cpp"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(common="common",template="TemplateBoost",iforest="IF",catboost="CatBoost",lightgbm="LightGBM",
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
        first = diffs[t,"common"]
        return [t,f"{first:.5f}",*(f"{first-diffs[t,m]:+.5f}" for m in (*l.LIBS,l.IF,"template"))]
    def metrics(m):
        r = scores[m,"first"]
        return [names.get(m,m),*(f"{r[k]:.6f}" for k in ("loss","auc","brier")),
                f"{r['trees']:.1f}",f"{r['cpu']:.3f}"]
    def volume(r):
        return [r["model"],*(str(r[k]) if r[k] is not None else "-"
                             for k in ("nodes","pairs","xor","continued","mixed","modified","edits"))]
    def limits(m,a):
        g = [r for r in data["limits"] if r["model"]==m and r["rule"]==a]
        return [names[m],a,f"{mean(r['afford'] for r in g):.2f}",
                *(str(sum(r[k] for r in g)) for k in ("full","leader")),
                *(f"{mean(r[k] for r in g):.3f}" for k in ("spent","left"))]
    def clocks(r):
        return [names[r["rival"]],r["rule"],str(round(r["radius"]*100)),
                *(f"{r[k]:+.6f}" for k in ("lo","hi")),str(r["min_wins"]),str(r["max_wins"])]
    def entries():
        for m in l.MODES:
            if m!=l.IF:
                yield m,"first"
        for m in l.CORE:
            yield m,"cpu"
    def price_rows():
        for k in ("parents","pieces","switches","edits0","edits1","edits2","edits4","limit"):
            x = [r[k] for r in data["prices"]]
            yield [k,str(sum(x)),f"{mean(x):.3f}",str(min(x)),str(max(x)),str(sum(v>0 for v in x))]
    cpu = {(r["task"],r["model"]):r["loss"] for r in data["sources"] if r["rule"]=="cpu"}
    def tuning(m):
        d = [cpu[t,m]-diffs[t,m] for t in tasks]
        idx = [v["slot"] for v in data["panel"] if v["rule"]=="cpu" and v["model"]==m]
        return [names[m],f"{mean(d):+.6f}",str(sum(z<-1.e-12 for z in d)),str(idx.count(1)),
                str(idx.count(4)),str(idx.count(6))]
    def corners(m):
        d = [diffs[t,"corners"]-diffs[t,m] for t in tasks]
        u = mean(z for z,t in zip(d,tasks) if t!="latencyup")
        return [names.get(m,m),f"{mean(d):+.6f}",str(sum(z<-1.e-12 for z in d)),f"{u:+.6f}",
                f"{mean(sorted(d)[2:]):+.6f}"]
    return dict(primary=criterion("first","cpu"),equal=criterion("equal"),ablation=criterion("ablation"),
        template=criterion("template"),expanded=criterion("expanded","iforest"),
        quality=grid("Method/First/CPU/Three/Six/Five","Метод/Первая/CPU/Три/Шесть/Пять",
                     ([names[m],*(f"{scores[m,r]['loss']:.6f}" if (m,r) in scores else "-"
                                   for r in l.RULES[:5])] for m in l.ALL)),
        costs=grid("Method/Log loss/AUC/Brier/Trees/CPU",
                   "Метод/Потеря/AUC/Brier/Деревья/CPU",
                   (metrics(m) for m in l.MODES)),
        tasks=grid("Source/Common/v Cat/v Light/v XGB/v IF/v Edit",
                   "Источник/Common/к Cat/к Light/к XGB/к IF/к Edit",map(task,tasks)),
        games=grid("Method/Rule/Size/Signed/Fixed 5/Fixed 10/Free 10",
                   "Метод/Правило/Размер/Знаки/Фикс 5/Фикс 10/Своб 10",
                   ([names.get(m,m),a,
                     *(f"{100*scores[m,a][k]:.2f}" for k in ("frac","signed","fixed05","fixed10","free10"))]
                    for m,a in entries())),
        structure=grid("Variant/Nodes/Pairs/XOR/Below/Mixed/Changed/Edits",
                       "Вариант/Узлы/Пары/XOR/Глубже/Смеш./Замены/Правки",map(volume,data["counts"])),
        sensitivity=grid("Rival/Rule/Low 1/High 1/Low 2/High 2/No PIR",
                         "Соперник/Правило/Мин 1/Макс 1/Мин 2/Макс 2/Без PIR",
                         ([names[r["rival"]],r["rule"],*(f"{r[k]:+.6f}" for k in ("low","high","low2","high2","no_pir"))]
                          for r in tests("first","cpu"))),
        splits=grid("Rival/Rule/Split 1/Split 2/Split 3/Raw p/Holm 6",
                    "Соперник/Правило/Разрез 1/Разрез 2/Разрез 3/p/Холм 6",
                    ([names[r["rival"]],r["rule"],
                      *(f"{z['delta']:+.6f}" for z in data["paired"] if z["group"]==r["group"] and
                        z["rival"]==r["rival"] and z["rep"]!="all"),f"{r['p']:.6f}",f"{r['holm6']:.6f}"]
                     for r in tests("first","cpu"))),
        budget=grid("Method/Rule/Trials/Full/Sets cap/Spent/Unused",
                    "Метод/Правило/Попытки/Все/Лимит/Расход/Остаток",
                    (limits(m,a) for a,ms in (("cpu",l.CORE),("five",l.ALL)) for m in ms)),
        clocks=grid("Rival/Rule/Error %/Low/High/Min wins/Max wins",
                    "Соперник/Правило/Ошибка %/Мин/Макс/Мин побед/Макс побед",
                    (clocks(r) for r in data["profiles"] if r["radius"] in (.05,.1,.25) and r["inclusive"])),
        tuning=grid("Booster/Change/Better/Slot 1/Slot 4/Slot 6",
                    "Бустинг/Сдвиг/Лучше/Слот 1/Слот 4/Слот 6",map(tuning,l.CORE)),
        corners=grid("Rival/Mean/Wins/No latency/High 2",
                     "Соперник/Средняя/Победы/Без latency/Макс 2",map(corners,(*l.ALL,"shared"))),
        prices=grid("Quantity/Total/Mean/Min/Max/Positive","Величина/Сумма/Среднее/Мин/Макс/Выше 0",price_rows()))


def verify(seal=False):
    from research.common250 import demo, geometry
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"250 "+name)
    require(len(identity.verify())==66,"Shared tree identity")
    require(tables.verify()==16,"250 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==25 and len(rows)==len(fits)==825,"250 fit coverage")
    data = tables.tables()
    require(all(len(proof.certificate(i))==proof.bound(i) for i in range(1,7)) and all(r["pieces"]<=proof.bound(r["parents"])
            and r["edits0"]<proof.bound(r["parents"]) for r in data["prices"]),"Path bound or proof")
    require([len(data[k]) for k in ("design","trials","panel","sources","topology","incumbents",
            "prices","segments","frontiers","profiles","ranges","thresholds")]==[
            75,2475,2775,925,642,1410,75,373,11920,1187,700,14],"250 table sizes")
    for ru,path in ((True,ROOT/"research/250.md"),(False,ROOT/"research/common250/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"250 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"250 review page")
    require(geometry.render()==(OUT/"Geometry.html").read_bytes(),"250 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"250 manifest")
    print("250 verified",len(sums),"file hashes, 66 identities, 2475 validation paths,",
          "1410 external fits, 16 CSV tables, both pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"250 arguments")
    verify(sys.argv[1:]==["--seal"])
