"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.gate252 import tables, transfer, history, ledger as l
from research.gate252.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "cf694a3aab80aeb37d2456e886d16858e9411bed27948f28de1330402e6e7dd9",
    "decisions.json": "1695f12a655c69369a555572c049117cdf38c61a720e6fe53322aa81c530e9e0",
}


def hashes():
    paths = {RESULTS/"251/manifest.json",ROOT/"research/252.md"}
    paths.add(ROOT/"output/pdf/CycleBoost.pdf")
    paths.update((ROOT/"src/boostpaths/cycle_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_gate*252*.py"))
    paths.update(p for p in (ROOT/"research/gate252").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html",".cpp"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(cycle="Cycle",catboost="CatBoost",lightgbm="LightGBM",xgboost="XGBoost")
    def grid(en,local,rows):
        def line(cells):
            return "| "+" | ".join(x.replace(".",",") if ru and j else x for j,x in enumerate(cells))+" |"
        cols = (local if ru else en).split("/")
        return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*map(line,rows)])
    scores = {(r["model"],r["rule"]):r for r in data["summary"] if r["rep"]=="all"}
    diffs = {(r["task"],r["model"],r["rule"]):r["loss"] for r in data["sources"]}
    tasks = [v["task"] for v in data["design"] if v["split"]==0]
    def tests(*groups):
        return [r for r in data["paired"] if r["rep"]=="all" and r["group"] in groups]
    def test(r):
        key = {"equal":r["rule"],"selection":r["right"]}.get(r["group"],r["group"])
        return [names.get(r["rival"],r["rival"]),key,*(f"{r[k]:+.6f}" for k in ("delta","median")),
                str(r["wins"]),str(r["ties"]),str(r["losses"]),f"{r['holm']:.5f}"]
    def criterion(*groups):
        return grid("Rival/Rule/Mean/Median/W/T/L/Holm","Соперник/Правило/Средняя/Медиана/В/Н/П/Холм",
                    map(test,tests(*groups)))
    def influence(r):
        return [names[r["rival"]],r["group"],*(f"{r[k]:+.6f}" for k in ("low","high","low2","high2")),
                f"{r['holm12']:.5f}"]
    def task(t):
        first,vote = (diffs[t,"cycle",a] for a in ("first","mean"))
        return [t,f"{first:.5f}",f"{vote:.5f}",*(f"{vote-diffs[t,m,'best']:+.5f}" for m in l.LIBS)]
    def metrics(m,a):
        r = scores[m,a]
        return [names[m],a,*(f"{r[k]:.6f}" for k in ("loss","auc","brier")),
                f"{r['trees']:.1f}",f"{r['cpu']:.3f}"]
    def sizes(m,a):
        r = scores[m,a]
        return [names[m],a,*(f"{r[k]:.4f}" for k in ("frac","reserve","signed","fixed10","free10"))]
    def volume(r):
        return [r["model"],*(str(r[k]) for k in ("nodes","pairs","xor","continued","offers","multiple"))]
    def limits(m,a):
        g = [r for r in data["limits"] if r["model"]==m and r["rule"]==a]
        return [names[m],a,f"{mean(r['afford'] for r in g):.2f}",
                *(str(sum(r[k] for r in g)) for k in ("full","leader","change")),
                *(f"{mean(r[k] for r in g):.3f}" for k in ("spent","left"))]
    def clock(r):
        def delta(label):
            z = {(v["task"],v["split"],v["model"],v["rule"]):v["loss"]
                 for v in data["clocks"] if v["clock"]==label}
            d = [mean(z[t,j,"cycle",r["rule"]]-z[t,j,r["rival"],r["right"]]
                      for j in l.REPS) for t in tasks]
            return [f"{mean(d):+.6f}",str(sum(x< -tables.EPS for x in d))]
        return [names[r["rival"]],r["group"],*delta("earlier"),*delta("later")]
    rules = [(m,a) for a in ("first","mean","best","avgfull") for m in l.CORE]
    def attacks(r):
        return [r["model"],*(str(r[k]) for k in ("proposed","rejected","budget","changed")),
                f"{r['spent']:.1f}",f"{r['protected']:.2f}"]
    def past(r):
        return [names.get(r["rival"],r["rival"]),f"{r['delta']:+.6f}",str(r["wins"]),str(r["ties"]),
                str(r["losses"]),*(f"{r[k]:+.4f}" for k in ("frac","fixed10","free10"))]
    def controls(m):
        r = scores[m,"first"]
        return [m,f"{r['loss']:.6f}",f"{r['cpu']:.3f}",*(f"{r[k]:.4f}" for k in ("frac","fixed10","free10"))]
    return dict(primary=criterion(*tables.PRIMARY),equal=criterion("equal"),
        ablation=criterion("ablation"),standard=criterion("standard"),selection=criterion("selection"),
        sensitivity=grid("Rival/Rule/Low 1/High 1/Low 2/High 2/Holm 12","Соперник/Правило/Мин 1/Макс 1/Мин 2/Макс 2/Холм 12",
                         map(influence,tests(*tables.PRIMARY))),
        quality=grid("Model/Rule/Log loss/AUC/Brier/Trees/CPU",
                     "Модель/Правило/Потеря/AUC/Brier/Деревья/CPU",
                     (metrics(m,a) for m,a in rules)),
        tasks=grid("Source/First/Mean/v Cat/v Light/v XGB",
                   "Источник/Первая/Mean/к Cat/к Light/к XGB",map(task,tasks)),
        costs=grid("Model/Rule/Trials/Six/Cap/Flip/CPU/Left","Модель/Правило/Попытки/Шесть/Лимит/Смена/CPU/Запас",
                   (limits(m,a) for m in l.CORE for a in ("mean",))),
        shape=grid("Model/Nodes/Pairs/XOR/Grow/Levels/Multi","Модель/Узлы/Пары/XOR/Рост/Уровни/Неск",
                   map(volume,data["counts"])),
        explanation=grid("Model/Rule/Mass/Share/Signed/Fixed/Free",
                         "Модель/Правило/Масса/Общие/Знаки/Фикс/Своб",
                         (sizes(m,a) for m,a in rules)),
        attacks=grid("Model/Proposals/Veto/Budget/Jumps/Used/Margin",
                     "Модель/Предл/Отказ/Бюджет/Скачки/Расход/Запас",map(attacks,data["counts"])),
        controls=grid("Model/Log loss/CPU/Mass/Fixed/Free","Модель/Потеря/CPU/Масса/Фикс/Своб",
                      map(controls,[r["model"] for r in data["counts"]])),
        clocks=grid("Rival/Rule/First CPU/W/Second CPU/W","Соперник/Правило/Замер 1/В/Замер 2/В",
                    map(clock,tests("mean","direct","standard"))),
        past=grid("Rival/Mean/W/T/L/Mass/Fixed/Free","Соперник/Средняя/В/Н/П/Масса/Фикс/Своб",
                  map(past,[v for v in data["legacy"] if v["series"]=="all"])))


def verify(seal=False):
    from research.gate252 import demo, geometry
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"252 "+name)
    require(history.render()==(OUT/"history.csv").read_bytes(),"Development study")
    require(tables.verify()==13,"252 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==18 and len(rows)==len(fits)==540,"252 fit coverage")
    data = tables.tables()
    require([len(data[k]) for k in ("design","trials","panel","sources","topology","paired",
            "limits","clocks","legacy","past")]==[
            54,1620,1836,612,648,136,432,864,20,78],"252 table sizes")
    require(len(data["games"])>0 and sum(s["test"] for s in data["design"])==236761,"Coverage")
    for ru,path in ((True,ROOT/"research/252.md"),(False,ROOT/"research/gate252/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"252 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"252 review page")
    require(geometry.render()==(OUT/"Cycles.html").read_bytes(),"252 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"252 manifest")
    print("252 verified",len(sums),"file hashes, 468 historical controls, 1620 validation paths,",
          "1620 external fits, 13 derived CSV tables, both pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"252 arguments")
    verify(sys.argv[1:]==["--seal"])
