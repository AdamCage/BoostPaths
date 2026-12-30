"""Static, offline comparison of five paired contrasts. No browser scripts."""
from csv import DictReader
from html import escape
from pathlib import Path
from statistics import median, mean
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.peel229.report import num

OUT = Path(__file__).resolve().parents[2]/"results/230"
NAMES = dict(scaled="ScalePathBoost",catboost="CatBoost",lightgbm="LightGBM",
             xgboost="XGBoost",ridge="Старт без сглаживания")
LABEL = {**NAMES,"plain":"Константа","smooth":"MainEffectBoost"}
PANELS = {"develop":"83 задачи","transfer":"25 задач"}


def load(name):
    with (OUT/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        return list(DictReader(stream))


def compare(rival,name,tasks,panels,info):
    vals = sorted((v["smooth"]-v[rival],t) for t,v in tasks.items())
    n = len(vals)
    wins = int(info["less"])
    lost = int(info["more"])
    lo,hi = float(info["adjlow"]),float(info["adjhigh"])
    delta = float(info["delta"])
    md = median(d for d,_ in vals)
    def signed(v):
        return num(v,6,True)
    bound = max(abs(lo),abs(hi),abs(md))*1.12
    def pos(v):
        return 50.+50.*v/bound
    bar = f"""<div class="interval"><div style="left:{pos(lo):.4f}%;width:{pos(hi)-pos(lo):.4f}%"></div>
        <i style="left:{pos(delta):.4f}%"></i><b style="left:{pos(md):.4f}%"></b></div>"""
    listing = []
    for d,t in vals:
        sign = "win" if d< -1.e-12 else "lose" if d>1.e-12 else ""
        listing.append(f"""<tr><th>{escape(t)}</th><td>{PANELS[panels[t]]}</td>
        <td>{num(tasks[t]['smooth'])}</td><td>{num(tasks[t][rival])}</td><td class="{sign}">{signed(d)}</td></tr>""")
    best,worst = vals[0],vals[-1]
    return f"""<section class="{rival}">
    <h2>Разность log loss с моделью «{name}»</h2>
    <div class="facts"><div><small>Победы / равенства / поражения</small><strong>{wins} / {n-wins-lost} / {lost}</strong></div>
    <div><small>Средняя разность</small><strong>{signed(delta)}</strong></div>
    <div><small>Медиана разности</small><strong>{signed(md)}</strong></div></div>
    <div class="chart">
    <div class="scale"><span>← Лучше у MainEffectBoost</span><span>Лучше у соперника →</span></div>
    {bar}<div class="scale"><span>{signed(-bound)}</span><span>0</span><span>{signed(bound)}</span></div></div>
    <div class="legend"><span>● Среднее</span><span>◆ Медиана</span>
    <span>━ Интервал с поправкой &nbsp; [{signed(lo)} … {signed(hi)}]</span></div>
    <p>Самый большой выигрыш на <b>{escape(best[1])}</b> ({signed(best[0])}), самый большой проигрыш на
    <b>{escape(worst[1])}</b> ({signed(worst[0])}). Все источники включены в расчёт.</p>
    <details><summary>Посмотреть все 108 задач по возрастанию разности</summary>
    <div class="scroll"><table><thead><tr><th>Источник</th><th>Панель</th><th>MainEffectBoost</th>
    <th>{name}</th><th>Разность</th></tr></thead><tbody>{''.join(listing)}</tbody></table></div></details>
    </section>"""


def leaderboard():
    rows = [r for r in load("means") if r["panel"]=="all" and r["model"]!="plain"]
    text = ""
    for r in sorted(rows,key=lambda x:float(x["logloss"])):
        fields = ("logloss","auc","brier","fraction90","top3","mask_win")
        data = "".join(f"<td>{num(r[k],6 if k in ('logloss','brier') else 4)}</td>" for k in fields)
        text += f'<tr class="{r["model"]}"><th>{LABEL[r["model"]]}</th>{data}</tr>'
    return f"""<h2>Точность прогноза и характеристики вкладов</h2>
    <div class="scroll"><table><thead><tr><th>Модель</th><th>Log loss ↓</th><th>ROC AUC ↑</th>
    <th>Brier ↓</th><th>Доля 90 % ↓</th><th>Топ-3 ↑</th><th>Маска ↑</th></tr></thead>
    <tbody>{text}</tbody></table></div><p>Последние три столбца показывают, какая доля полей нужна
    для 90 % суммы абсолютных вкладов, насколько совпадают ведущие тройки и как прогноз реагирует
    на маскирование. Они не измеряют понятность для человека.</p>"""


def path_table():
    rows = load("choices")
    data = ""
    for name in ("plain","ridge","smooth"):
        sub = [r for r in rows if r["model"]==name]
        label = "Сглаженный старт" if name=="smooth" else LABEL[name]
        cells = ""
        for key,d in zip(("start_loss","path_loss","rounds","tables","weight","roughness"),
                         (6,6,1,1,4,3),strict=True):
            cells += "<td>"+num(mean(float(r[key]) for r in sub),d)+"</td>"
        data += f'<tr class="{name}"><th>{label}</th>{cells}</tr>'
    return f"""<h2>Пятая траектория до смешивания</h2>
    <div class="scroll"><table><thead><tr><th>Вариант</th><th>До деревьев</th><th>После</th>
    <th>Шагов</th><th>Таблиц старта</th><th>Вес</th><th>Разности²</th></tr></thead><tbody>{data}</tbody>
    </table></div><p>Средние по 216 подгонкам. Первые две величины — валидационная потеря этой
    траектории. Последний столбец — сумма квадратов соседних разностей эффектов при трёх и более
    интервалах. Дополнительные таблицы требуют вычислений. Время CPU не уравнивалось.</p>"""


CSS = """
*{box-sizing:border-box}body{margin:0;color:#142e45;background:#f3f5f6;font:16px/1.48 'Segoe UI',sans-serif}
header{background:#142e45;color:white;border-top:5px solid #eeac62}header>div,main{max-width:1076px;margin:auto;padding:21px 26px}
small{font-size:12px;letter-spacing:1.2px;text-transform:uppercase;font-weight:650}header small{color:#ffc580}
h1,h2,p{margin:0}h1{font-size:clamp(23px,3vw,34px);line-height:1.28;margin:5px 0}
h2{font-size:clamp(19px,2.1vw,22px);margin:18px 0 9px}p{color:#40566a;font-size:15px;margin-top:8px}
header p{color:#c6d8e6}input{position:absolute;height:1px;width:1px;opacity:0}
nav,.legend,.scale{display:flex;flex-wrap:wrap;gap:7px}nav{margin:7px 0 15px}
label{font-weight:600;cursor:pointer;background:white;border:1px solid #c5d2d8;border-radius:7px;padding:8px 17px}
label:hover{border-color:#155d85}section,.scroll{background:white;border-radius:10px;border:1px solid #d5dee4}
section{display:none;padding:17px 22px}section h2{margin:0 0 12px}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.facts div{background:#edf4f8;border-radius:7px;padding:8px 14px}.facts small{letter-spacing:.5px}
strong{font-variant-numeric:tabular-nums;display:block;font-size:28px}.chart{padding:10px 0 6px}
.scale{justify-content:space-between;font-size:13px;font-variant-numeric:tabular-nums;color:#4a6179}
.interval{position:relative;height:42px;background:linear-gradient(to right,#e9f6f1 50%,#fff5eb 50%);margin:4px 0}
.interval:after{content:'';position:absolute;left:50%;height:100%;border-left:1px dashed #344c63}
.interval>*{position:absolute;top:50%;transform:translate(-50%,-50%);z-index:1}
.interval div{height:4px;background:#31688c;transform:translateY(-50%)}
.interval i,.interval b{height:15px;width:15px;border-radius:50%;background:#134a72;box-shadow:0 0 0 1px white}
.interval b{background:#bc5c14;transform:translate(-50%,-50%) rotate(45deg);border-radius:0;height:11px;width:11px}
.legend{gap:20px;font-size:14px;color:#164f77;font-weight:600}.legend span:nth-child(2){color:#9e4a0b}
summary{font-size:15px;cursor:pointer;color:#12587e;font-weight:650;margin-top:10px}
.scroll{overflow:auto}details .scroll{max-height:340px;margin-top:8px}
table{width:100%;text-align:right;font-size:15px;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:6px 12px;border-bottom:1px solid #e6eaee}th:first-child{text-align:left}
thead{position:sticky;top:0;background:#e4edf3;font-size:14px}.smooth{color:#104c68;background:#e5f5ee;font-weight:700}
.win{color:#016c53}.lose{color:#ae3c18}footer{margin-top:19px;border-left:4px solid #155d85;padding:14px 18px;background:#e2ebf1}
@media(max-width:770px){main,header>div,section{padding:14px}.facts{grid-template-columns:1fr}.facts div{display:flex;
align-items:center;justify-content:space-between;gap:9px}.facts strong{font-size:19px;white-space:nowrap}.facts small{font-size:11px}
label{padding:6px 10px;font-size:14px}.scale{font-size:11px}.legend{gap:6px 16px}.legend span{font-size:13px}}
@media print{body{background:white;print-color-adjust:exact}nav,summary{display:none}section{display:block;break-inside:avoid}
.scroll{overflow:visible}table{font-size:11px}thead{position:static;font-size:11px}td,th{padding:4px}.facts strong{font-size:18px}}
"""


def render():
    tasks,panels = {},{}
    for r in load("tasks"):
        tasks.setdefault(r["task"],{})[r["model"]] = float(r["logloss"])
        panels[r["task"]] = r["panel"]
    effects = {r["rival"]:r for r in load("effects") if r["metric"]=="logloss" and r["panel"]=="all"}
    css, radio, nav, sections = CSS, "", "", ""
    for k,name in NAMES.items():
        css += f"#{k}:checked~section.{k}{{display:block}}"
        css += f"#{k}:checked~nav .{k}{{background:#155d85;color:white;border-color:#155d85}}"
        css += f"#{k}:focus-visible~nav .{k}{{outline:3px solid #d79a2e}}"
        radio += f'<input id="{k}" type="radio" name="rival" {"checked" if k=="scaled" else ""}>'
        nav += f'<label for="{k}" class="{k}">{name}</label>'
        sections += compare(k,name,tasks,panels,effects[k])
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BoostPaths · 230 · Аддитивный старт</title><style>{css}</style></head>
<body><header><div><small>BoostPaths &nbsp; / &nbsp; Эксперимент 230 &nbsp; / &nbsp; 108 реальных задач</small>
<h1>Что даёт аддитивный старт деревьям</h1>
<p>MainEffectBoost начинает одну из шести траекторий с суммы сглаженных одномерных эффектов.</p></div></header>
<main><small>Сравнить MainEffectBoost с другой моделью</small>
{radio}<nav aria-label="Соперник">{nav}</nav>{sections}
<p>Вычитается потеря соперника. Каждая задача имеет одинаковый вес. Парные двусторонние t-интервалы
с поправкой Бонферрони на пять сравнений при общем уровне 0,05. Масштаб оси зависит от пары.</p>
{leaderboard()}{path_table()}
<footer>У MainEffectBoost наименьшая средняя потеря из шести моделей. Все пять интервалов для её разности
включают ноль. Обе панели уже использовались в проекте. Выигрыш на новых задачах остаётся открытым вопросом.</footer>
</main></body></html>
""".encode()


if __name__=="__main__":
    target = OUT/"Start.html"
    if sys.argv[1:]==["--write"]:
        target.write_bytes(render())
    if target.read_bytes()!=render():
        raise ValueError("Stale report")
    print("230 self-contained report matched.")
