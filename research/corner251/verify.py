"""Independent entry point. No numerical packages or source records needed."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.corner251 import tables, identity, separation, ledger as l
from research.corner251.ledger import OUT, require

RESULTS = ROOT/"results"
MANIFEST = OUT/"manifest.json"
STAMPS = {
    "protocol.json": "11d3c88664baa7bbfbd7417750d0ff7708614c4a3ae20de181e0a1c7e3dfb9b3",
    "decisions.json": "289e4f1b0ead38513e1b761557207cc1febf56555d454687df5b59dfb6e4c457",
}


def hashes():
    paths = {RESULTS/"250/manifest.json",ROOT/"research/251.md"}
    paths.add(ROOT/"output/pdf/CornerVote.pdf")
    paths.update((ROOT/"src/boostpaths/corner_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_corner*251*.py"))
    paths.update(p for p in (ROOT/"research/corner251").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html",".cpp"))
    paths.update(p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():l.hash_file(p) for p in sorted(paths)}


def blocks(ru=False):
    data = tables.tables()
    names = dict(corner="Corner",catboost="CatBoost",lightgbm="LightGBM",xgboost="XGBoost")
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
                f"{r['holm9']:.5f}"]
    def task(t):
        first,vote = (diffs[t,"corner",a] for a in ("first","vote"))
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
    def integration(m,cols):
        g = [r for r in data["integration"] if r["model"]==m]
        return [names[m],*(fmt.format(mean(r[k] for r in g)) for k,fmt in cols)]
    def pooled(cols):
        return [integration(m,cols) for m in l.CORE]
    def clock(r):
        def delta(label):
            z = {(v["task"],v["split"],v["model"],v["rule"]):v["loss"]
                 for v in data["clocks"] if v["clock"]==label}
            d = [mean(z[t,j,"corner",r["rule"]]-z[t,j,r["rival"],r["right"]]
                      for j in l.REPS) for t in tasks]
            return [f"{mean(d):+.6f}",str(sum(x< -tables.EPS for x in d))]
        return [names[r["rival"]],r["group"],*delta("earlier"),*delta("later")]
    rules = [(m,a) for a in ("first","vote","best") for m in l.CORE]
    def coverage(m):
        rows = [r for r in data["integration"] if r["model"]==m]
        return [names[m],str(sum(r["tv_min"]>0 for r in rows)),str(sum(r["tv_min"]>.1 for r in rows)),
                *(f"{mean(r[k] for r in rows):.5f}" for k in ("tv_min","tv","tv_max")),
                f"{max(r['tv_min'] for r in rows):.5f}"]
    def formula(r):
        return [str(r["rows"]),*(f"{r[k]:.8f}" for k in ("ray","dirichlet","separation","bound"))]
    def many(r):
        return [str(r["groups"]),str(r["rows"]),*(f"{r[k]:.10f}" for k in ("ray","dirichlet","separation"))]
    def real(m):
        return [names[m],*(f"{scores[m,r]['loss']:.6f}" for r in ("matched","mean","boot","vote","avgfull"))]
    return dict(primary=criterion(*tables.PRIMARY),equal=criterion("equal"),
        ablation=criterion("geometry","sampling"),standard=criterion("standard"),selection=criterion("selection"),
        sensitivity=grid("Rival/Rule/Low 1/High 1/Low 2/High 2/Holm 9","Соперник/Правило/Мин 1/Макс 1/Мин 2/Макс 2/Холм 9",
                         map(influence,tests(*tables.PRIMARY))),
        quality=grid("Model/Rule/Log loss/AUC/Brier/Trees/CPU",
                     "Модель/Правило/Потеря/AUC/Brier/Деревья/CPU",
                     (metrics(m,a) for m,a in rules)),
        tasks=grid("Source/First/Vote/v Cat/v Light/v XGB",
                   "Источник/Первая/Vote/к Cat/к Light/к XGB",map(task,tasks)),
        costs=grid("Model/Rule/Trials/Six/Cap/Flip/CPU/Left","Модель/Правило/Попытки/Шесть/Лимит/Смена/CPU/Запас",
                   (limits(m,a) for m in l.CORE for a in ("vote","best"))),
        shape=grid("Model/Nodes/Pairs/XOR/Grow/Levels/Multi","Модель/Узлы/Пары/XOR/Рост/Уровни/Неск",
                   map(volume,data["counts"])),
        explanation=grid("Model/Rule/Mass/Share/Signed/Fixed/Free",
                         "Модель/Правило/Масса/Общие/Знаки/Фикс/Своб",
                         (sizes(m,a) for m,a in rules)),
        support=grid("Model/Active/Eff/Max/Turns/TV","Модель/Число/Эфф/Макс/Смены/TV",
                     pooled([(k,"{:.4f}") for k in ("support","effective","mass","rate","tv")])),
        law=grid("Model/Nominal/Half/Full","Модель/Исходно/Половина/Полная",
                 pooled([(k,"{:.5f}") for k in ("nominal","half","all")])),
        uncertainty=grid("Model/Pos/Over .1/Low/Est/High/Max low",
                         "Модель/Выше 0/Выше 0,1/Мин/Оценка/Макс/Макс мин",map(coverage,l.CORE)),
        gains=grid("Model/Excess/Bound/Val gain/Test shift/Test gain/Net",
                   "Модель/Избыток/Граница/Вал выиг/Сдвиг/Выигрыш/Итог",
                   pooled([(k,"{:+.6f}" if k in ("shift","delta") else "{:.6f}")
                           for k in ("regret","bound","val_gain","shift","gain","delta")])),
        clocks=grid("Rival/Rule/First CPU/W/Second CPU/W","Соперник/Правило/Замер 1/В/Замер 2/В",
                    map(clock,tests("vote","direct","standard"))),
        weights=grid("Model/Matched/Mean/Boot/Vote/Avg six",
                     "Модель/Matched/Mean/Boot/Vote/Сред 6",map(real,l.CORE)),
        fixed=grid("Rows/Transfer/Dirichlet/TV/Lower","Строки/Перенос/Дирихле/TV/Граница",
                   map(formula,separation.fixed())),
        many=grid("Groups/Rows/Transfer/Dir low/TV low","Группы/Строки/Перенос/Мин Дир/Мин TV",
                  map(many,separation.witnesses())))


def verify(seal=False):
    from research.corner251 import demo, geometry
    for name,digest in STAMPS.items():
        require(sha256((OUT/name).read_bytes()).hexdigest()==digest,"251 "+name)
    require(len(identity.verify())==75,"Corner implementation identity")
    require(tables.verify()==12,"251 summary tables")
    doc,rows,fits = tables.inputs()
    require(len(doc["meta"])==31 and len(rows)==len(fits)==837,"251 fit coverage")
    data = tables.tables()
    require([len(data[k]) for k in ("design","trials","panel","sources","topology","paired",
            "limits","clocks","integration","costs")]==[
            93,2697,4929,1643,1023,160,744,1488,372,93],"251 table sizes")
    require(all(r["separation"]>=r["bound"] for r in separation.fixed()),"Three-candidate bound")
    require(all(r["gain"]>=-1.e-10 and abs(r["shift"]-r["gain"]-r["delta"])<1.e-10
                for r in data["integration"]),"External decomposition")
    for ru,path in ((True,ROOT/"research/251.md"),(False,ROOT/"research/corner251/theory.md")):
        body = path.read_text(encoding="utf-8")
        for label,block in blocks(ru).items():
            require(body.count(block)==1,"251 report table "+label+" in "+str(path))
    require(demo.render()==(OUT/"Review.html").read_bytes(),"251 review page")
    require(geometry.render()==(OUT/"Transfer.html").read_bytes(),"251 toy example")
    sums = hashes()
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"251 manifest")
    print("251 verified",len(sums),"file hashes, 75 identities, 2697 validation paths,",
          "2697 external fits, 12 CSV tables, both pages and both reports.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"251 arguments")
    verify(sys.argv[1:]==["--seal"])
