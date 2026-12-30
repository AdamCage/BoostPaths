"""Generate and validate an offline contrast explorer from the four audited tables."""
from csv import DictReader
from html import escape
from math import exp, log
from pathlib import Path
from statistics import median, mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.peel229.report import num

OUT = ROOT/"results/232"
LABELS = {"pure":"Чистое взаимодействие", "bridge":"Только потомки",
          "main":"Строка или столбец", "full":"Все три направления", "blend":"Смесь pure и full"}
CASES = {"xor":("Взаимодействие",(0., 0., 12.)),
         "row":("Один признак",(12., 0., 0.)),
         "mix":("Смешанный сигнал",(7., 7., 7.))}


def rows(table):
    with (OUT/f"{table}.csv").open(encoding="utf-8",newline="") as stream:
        return list(DictReader(stream))


def aggregate():
    groups = {m:[] for m in LABELS}
    for r in rows("choices"):
        groups[r["model"]].append(r)
    totals = {}
    for m,batch in groups.items():
        n = sum(int(r["n"]) for r in batch)
        totals[m] = dict(tables=n,weight=mean(float(r["weight"]) for r in batch),
                         **{k:sum(float(r[k]) for r in batch)/n for k in ("pairs","root_pair","splits")})
    return totals


def retention():
    """Descriptive ratios of mean gains, including one-source deletions."""
    data = {}
    for r in rows("tasks"):
        data.setdefault((r["panel"],r["task"]),{})[r["model"]] = float(r["logloss"])
    def share(panel="all",exclude=None):
        subset = [v for (p,t),v in data.items() if t!=exclude and panel in ("all",p)]
        return (mean(v["order"]-v["bridge"] for v in subset) /
                mean(v["order"]-v["pure"] for v in subset))
    omitted = [(share(exclude=t),t) for _,t in data]
    return share(),share("develop"),share("transfer"),min(omitted),max(omitted)


def balanced(axes):
    # Equal masses h=6, temperature .5, precision 3. Work directly
    # in the orthonormal basis of row, column and interaction contrasts.
    directions = ((.5,.5,-.5,-.5), (.5,-.5,.5,-.5), (.5,-.5,-.5,.5))
    def vector(v):
        return tuple(sum(a*b[i] for a,b in zip(v,directions)) for i in range(4))
    def term(indices):
        d = len(indices)
        factor = .5/(3*d+3)
        v = tuple(a*factor if i in indices else 0. for i,a in enumerate(axes))
        evidence = exp(.5*(.5*sum(a*b for a,b in zip(v,axes))-d*log(1.+1./d)))
        return evidence,vector(v)
    def mix(first,second):
        a,b = first[0],second[0]
        return .5*(a+b),tuple((a*x+b*y)/(a+b) for x,y in zip(first[1],second[1]))
    pure = term([2])
    full = term([0,1,2])
    return vector(axes),dict(pure=pure,bridge=(1.,(0.,)*4),main=mix(term([0]),term([1])),
                             full=full,blend=mix(pure,full))


def diagram(name,axes):
    def matrix(v,digits):
        cells = "".join(f'<b class="{"pos" if x>0 else "neg" if x<0 else "null"}">'
                        f'{num(x,digits,True)}</b>' for x in v)
        return f'<div class="matrix">{cells}</div>'
    g,values = balanced(axes)
    out = [f'<div><h3>Градиенты</h3>{matrix(g,1)}<small>вход в узел</small></div>']
    for m,(bf,vec) in values.items():
        out.append(f'<div><h3>{m}</h3>{matrix(vec,3)}<small>log B = {num(log(bf),3,True)}</small></div>')
    return f'<div class="example {name}"><h4>{CASES[name][0]}</h4>{"".join(out)}</div>'


def comparisons(tasks):
    data = [r for r in rows("effects") if r["metric"]=="logloss" and r["panel"]=="all"]
    significant = {r["rival"] for r in data if float(r["adjhigh"])<0.}
    outcome = ("Чистый контраст обошёл оба основных контроля." if significant >= {"main","bridge"}
               else "Преимущество чистого контраста над обоими основными контролями не подтверждено.")
    limit = 1.08*max(abs(float(r[k])) for r in data for k in ("adjlow","adjhigh"))
    body = []
    for r in data:
        m = r["rival"]
        lo,hi,d = (float(r[k]) for k in ("adjlow","adjhigh","delta"))
        md = median(t["pure"]-t[m] for t in tasks.values())
        w,l = int(r["less"]),int(r["more"])
        track = (f'<div class="track"><div style="left:{50+50*lo/limit:.4f}%;'
                 f'width:{50*(hi-lo)/limit:.4f}%"></div><i style="left:{50+50*d/limit:.4f}%"></i></div>')
        body.append(f"""<tr><th>{m}<small>{LABELS[m]}</small></th><td>{num(d,6,True)}</td><td>{track}</td>
        <td>[{num(lo,6,True)} … {num(hi,6,True)}]</td><td>{num(md,6,True)}</td>
        <td>{w} / {len(tasks)-w-l} / {l}</td></tr>""")
    return outcome, "".join(body)


def panels():
    per_model = {r["model"]:r for r in rows("means") if r["panel"]=="all"}
    stats = aggregate()
    body = []
    for m in LABELS:
        t = stats[m]
        r = per_model[m]
        body.append(f"""<tr><th>{m}</th><td>{num(r["logloss"])}</td><td>{num(r["auc"])}</td>
        <td>{num(r["brier"])}</td><td>{t["tables"]:,}</td><td>{num(t["pairs"],3)}</td>
        <td>{num(100*t["root_pair"],1)} %</td><td>{num(100*t["weight"],1)} %</td></tr>""".replace(
            f'{t["tables"]:,}', f'{t["tables"]:,}'.replace(","," ")))
    return "".join(body)


def task_rows(tasks,panel):
    out = []
    for name in sorted(tasks):
        v = tasks[name]
        deltas = []
        for m in LABELS:
            if m=="pure":
                continue
            d = v["pure"]-v[m]
            css = "win" if d< -1e-12 else "lose" if d>1e-12 else ""
            deltas.append(f'<td class="{css}">{num(d,7,True) if abs(d)>1e-12 else "0"}</td>')
        out.append(f'<tr><th>{escape(name)}</th><td>{panel[name]}</td><td>{num(v["pure"],7)}</td>'
                   f'{"".join(deltas)}</tr>')
    return "".join(out)

CSS = """
*{box-sizing:border-box}
:root{--ink:#172e3e;--faint:#526574;--line:#d5dfdd;--teal:#086654;--rust:#954225}
body{margin:0 auto;padding:36px 36px 48px;max-width:1180px;background:#f8f8f4;color:var(--ink);
font:16px/1.45 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;font-size:13px;font-weight:650;letter-spacing:1.6px;
border-bottom:2px solid;color:var(--teal);padding-bottom:12px}
h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.13}
h1{font-size:clamp(34px,4.2vw,56px);margin:26px 0 15px}
h2{font-size:30px;margin:32px 0 14px}
p{margin:12px 0;max-width:91ch}
.lead{font-size:20px;max-width:84ch;color:var(--teal);font-weight:600}
.note,small{color:var(--faint);font-size:14px}
small{display:block;font-weight:400;font-family:'Segoe UI',sans-serif}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
tr{border-bottom:1px solid var(--line);background:white}
thead tr{background:#e8eeed}
th,td{text-align:right;padding:10px 12px}
th:first-child{text-align:left}
tbody th{font-family:Consolas,monospace;font-size:15px}
tbody th small{font-size:13px}
.track{width:100%;min-width:145px;position:relative;background:linear-gradient(to right,#e5e9e9 49.6%,
#73848e 49.6% 50.4%,#e5e9e9 50.4%) no-repeat center / 100% 1px;height:24px}
.track:before{content:'';position:absolute;left:50%;width:1px;top:0;bottom:0;background:#73848e}
.track div{position:absolute;height:4px;top:10px;background:var(--teal)}
.track i{position:absolute;width:12px;height:12px;top:6px;border-radius:50%;
background:var(--teal);box-shadow:0 0 0 2px white;transform:translateX(-50%)}
#bars{width:25%;text-align:center}
.chooser{background:#fff;border:1px solid var(--line);padding:19px;margin:18px 0 10px}
input[type=radio]{accent-color:var(--teal);margin:0 7px 0 0}
label{margin-right:22px;cursor:pointer;white-space:nowrap}
input:checked+label{color:var(--teal);font-weight:650}
.example{display:none;grid-template-columns:repeat(6,1fr);text-align:center;gap:14px}
#xor:checked~.xor,#row:checked~.row,#mix:checked~.mix{display:grid}
h3{margin:18px 0 7px;font:600 16px Consolas,monospace}h4{display:none}
.matrix{display:grid;grid-template-columns:repeat(2,1fr);gap:3px;margin-bottom:7px}
.matrix b{padding:10px 1px;font-size:15px;font-weight:600}
.null{background:#eff1f2;color:#435661}.pos,.lose{color:var(--rust);background:#f9e3da}
.neg,.win{color:var(--teal);background:#d9efe8}
details{margin-top:24px;border-top:1px solid var(--line);padding:15px 0}
summary{font-size:18px;cursor:pointer;color:var(--teal);font-weight:600}
details .scroll{max-height:550px}details thead{position:sticky;top:0}
@media(max-width:980px){.example{grid-template-columns:repeat(3,1fr)}}
@media(max-width:560px){body{padding:20px 14px}header{font-size:10px;letter-spacing:1px}
.example{grid-template-columns:repeat(2,1fr);gap:8px}.chooser{padding:10px}
.matrix b{font-size:13px}label:after{content:'';display:block;margin-bottom:6px}}
@media print{body{padding:0;font-size:12px}tbody th,th,td,small,.matrix b{font-size:10px;padding:4px}
.track{min-width:90px}input,label{display:none}.example{display:grid;grid-template-columns:repeat(6,1fr);
gap:4px;break-inside:avoid}h4{display:block;grid-column:span 6;margin:4px}h3{margin:0;font-size:12px}}
"""


def render():
    tasks,panel = {},{}
    for r in rows("tasks"):
        if r["model"] in LABELS:
            tasks.setdefault(r["task"],{})[r["model"]] = float(r["logloss"])
            panel[r["task"]] = "83" if r["panel"]=="develop" else "25"
    outcome,comparison = comparisons(tasks)
    frac,_,_,bottom,top = retention()
    buttons = "".join(f'<input type="radio" name="signal" id="{k}" {"checked" if k=="xor" else ""}>'
                      f'<label for="{k}">{v[0]}</label>' for k,v in CASES.items())
    examples = "".join(diagram(k,v[1]) for k,v in CASES.items())
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Четыре ветви одного узла · BoostPaths 232</title><style>{CSS}</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 232</span><span>108 ЗАДАЧ &nbsp; · &nbsp; 2 РАЗРЕЗА</span></header>
<main><h1>Что даёт разрез по двум признакам?</h1>
<p class="lead">{outcome}</p>
<p>Во всех пяти режимах дерево может проверить два пороговых условия сразу. Из каждой из четырёх ячеек
оно может продолжить ветвление по-своему. Мы меняем только то, какую поправку разрешено добавить в самом узле.</p>
<h2>Чистое взаимодействие против четырёх альтернатив</h2>
<p>Из log loss у <b>pure</b> вычитаем потерю другого режима. Слева от нуля лучше pure.
Круг показывает среднее по задачам. Отрезок показывает парный интервал с поправкой Бонферрони на четыре сравнения.</p>
<div class="scroll"><table><thead><tr><th>Соперник</th><th>Среднее</th><th id="bars">← &nbsp; 0 &nbsp; →</th>
<th>Интервал</th><th>Медиана</th><th>В / = / П</th></tr></thead><tbody>{comparison}</tbody></table></div>
<p class="note">Общий уровень ошибки 5 %. Для основного вывода нужны отрицательные верхние границы сразу у bridge
и main. Последний столбец показывает победы, равенства и поражения pure при допуске 10⁻¹².</p>
<p>Даже без поправки в самом узле режим <b>bridge</b> сохраняет <b>{num(100*frac,1)} %</b> среднего
снижения потери у pure относительно модели с одними бинарными разрезами. При исключении любой одной
задачи доля составляет от {num(100*bottom[0],1)} до {num(100*top[0],1)} %. Это описательное сравнение
целых моделей. В ходе обучения меняются также последующие пороги и веса деревьев.</p>
<h2>Как меняется ответ в четырёх ячейках</h2>
<p>Выберите, от чего зависят остатки. Первая матрица содержит суммы отрицательных градиентов,
остальные показывают рассчитанный шаг в каждой ячейке до общего множителя и учёта потомков.</p>
<div class="chooser" role="group" aria-label="Структура сигнала">{buttons}{examples}</div>
<p class="note">Учебные примеры с суммой гессианов 6 в каждой ячейке. У pure сумма по любой строке
и любому столбцу равна нулю. У full нулю равна сумма по всей таблице. Чем выше log B, тем больше вес
локальной поправки при прочих равных. Фактический выбор зависит также от потомков и других разрезов.</p>
<h2>От одного узла к ансамблю</h2>
<div class="scroll"><table><thead><tr><th>Режим</th><th>Log loss ↓</th><th>ROC AUC ↑</th>
<th>Brier ↓</th><th>Таблиц</th><th>Пар на дерево</th><th>Пара в корне</th><th>Вес пути</th>
</tr></thead><tbody>{panels()}</tbody></table></div>
<p class="note">Первые три показателя относятся ко всему ансамблю. Далее указаны число таблиц
на четвёртом пути за 216 подгонок, ожидаемое количество совместных переходов на таблицу, средняя
вероятность такого перехода в корне и средний вес этого пути. Пять остальных путей общие до смешивания.</p>
<details><summary>Посмотреть все 108 задач</summary>
<p>По каждой задаче показана средняя потеря pure и четыре разности «pure минус соперник».
Номер панели обозначает количество задач в ней.</p>
<div class="scroll"><table><thead><tr><th>Задача</th><th>Панель</th><th>pure</th><th>Δ bridge</th>
<th>Δ main</th><th>Δ full</th><th>Δ blend</th></tr></thead><tbody>{task_rows(tasks,panel)}</tbody></table></div></details>
<p class="note">Обе панели уже использовались в серии. Результаты помогают понять устройство модели.
Внешняя проверка на новых данных и сравнение при равном времени обучения остаются открытыми задачами.</p>
</main></body></html>
""".encode()


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("No arguments expected")
    report = OUT/"Contrast.html"
    data = render()
    if not report.exists():
        with report.open("xb") as f:
            f.write(data)
    if report.read_bytes()!=data:
        raise ValueError("Archived HTML differs")
    print("Bridge gain / pure gain against order, overall, panels, deletion extremes",retention())
    print("232 verified Contrast.html",len(data),"bytes")
