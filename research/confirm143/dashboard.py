"""Build the standalone 143 report from the checked journal, or verify its bytes."""

import argparse
import json
from pathlib import Path
import subprocess


ROOT = Path("results/143")
DEST = ROOT / "Benchmark.html"
OWN = "concentrated"
LIBS = ("catboost", "lightgbm", "xgboost")
METHODS = (OWN, *LIBS)
METRICS = ("fraction90", "top3", "mask_win")
OUTERS = (143011, 143012, 143013)
SCOPES = ("a", "b", "small", "large")
TARGETS = {
    "panes": "Максимальная оценка поддержки правительства в опросе PANES",
    "sebudget": "Расходы муниципалитета через год превысили сумму собственных доходов и грантов",
    "patentnext": "Фирме выдан хотя бы один патент в следующем году",
    "grinnell": "Дом продан дешевле первоначальной цены предложения",
    "swing2013": "Взмах биты на подаче Кершоу",
    "ibkrain": "Ненулевая сумма осадков в Инсбруке",
    "hurdat24": "Появление статуса урагана в следующие 24 часа",
    "denguegeo": "Зарегистрированный случай денге в регионе за 1961–1990 годы",
    "webworm": "Обнаружен вредитель на участке свёклы",
    "pepperfield": "При осмотре участка найдены поражённые растения",
    "firstfocus": "При первом обследовании отмечено отвлечение внимания",
    "fallgpa": "Осенний средний балл GPA ниже 2,0",
    "return24": "Возврат в заключение в течение 24 месяцев",
    "wilms730": "Зарегистрированный рецидив за 730 дней",
    "fiincome": "Снижение заработка во время пандемии по ответу участника опроса",
    "acswork": "Занятость респондента American Community Survey 2012 года",
    "roaddecline": "Через год в штате снизилась смертность на милю пробега",
    "pressure": "Респондент отмечает вредное общественное давление на мужчин",
    "rarevote": "Опубликованная категория редкого или отсутствующего голосования",
    "cetastatus": "Животное числится живым в реестре китообразных на 2017 год",
    "parkminor": "Возраст пострадавшего на аттракционе менее 18 лет",
    "schoolmmr": "В таблице для школы указан ровно 100% охват MMR",
    "tourfrance": "В графе страны победителя этапа Тур де Франс указан одиночный код FRA",
    "tatebuy": "Работа из коллекции Tate приобретена за деньги",
    "lakecatch": "Промышленный улов в Великих озёрах положителен после округления",
    "weighin": "Официальная масса на взвешивании выше оценки по размеру",
    "trail100": "Дистанция забега составляет не менее 100 миль",
    "cocoascore": "Оценка шоколада выше середины шкалы 1–5",
    "aircredit": "Зачтена хотя бы часть воздушной победы",
    "yarnwash": "По данным каталога пряжу можно стирать в машине",
    "cuphome": "На чемпионате мира победила первая команда в паре",
    "plbooks": "В PLDB указано положительное число книг о языке",
    "fedawards": "Планируется более одной награды по объявлению Grants.gov",
    "swimtest": "В пробе Beachwatch зарегистрировано значение выше нуля",
}


def archive():
    # Use the same validated run records and table export as stats.py. Do not
    # consume partial CSVs, unverified predictions or any raw input records.
    from . import bench, stats

    tables = stats.tables(bench.read(), bench.locked()[0]["tasks"])
    for name, table in tables.items():
        expected = table.to_csv(index=False, lineterminator="\n").encode()
        if (ROOT / (name+".csv")).read_bytes() != expected:
            raise ValueError(f"Different table {name}")
    return tables


def payload(tables, labels):
    """Select public summary fields only. Inputs can be synthetic for tests."""
    def rows(name, columns=None):
        frame = tables[name]
        if columns:
            frame = frame[list(columns)]
        return frame.astype(object).where(frame.notna(), None).to_dict("records")

    def index(name, fields, columns=None):
        values = rows(name, columns)
        by_key = {tuple(row[k] for k in fields): row for row in values}
        if len(values) != len(by_key):
            raise ValueError(f"Duplicate key in {name}")
        return by_key

    if len(labels) != 34 or len(tables["decision"]) != 1:
        raise ValueError("Unexpected panel size or verdict")
    keys = {(task, model) for task in labels for model in METHODS}
    details = index("tasks", ("task", "model"),
                    ("task", "model", "part", "groups", "n_test", "n_train", "categorical",
                     "features", "rank", "logloss", "brier", "auc", "cpu", "prediction_us", *METRICS))
    splits = index("splits", ("task", "model", "outer"),
                   ("task", "model", "outer", "n_train", "n_test", "logloss", *METRICS))
    if (set(details) != keys or set(splits) != {(*key, s) for key in keys for s in OUTERS}
            or set(index("means", ("model",))) != {(k,) for k in METHODS}):
        raise ValueError("Incomplete paired task summaries")
    tasks = {}
    for task, model in sorted(keys):
        record = details[task, model]
        trials = [splits[task, model, s] for s in OUTERS]
        for col in ("logloss", *METRICS):
            if abs(sum(r[col] for r in trials)/3 - record[col]) > 1e-12:
                raise ValueError(f"Inconsistent task mean {task}/{model}/{col}")
        record["trials"] = trials
        tasks.setdefault(task, {})[model] = record
    if sum(t[OWN]["part"] == "a" for t in tasks.values()) != 17:
        raise ValueError("Expected 17 tasks per panel part")
    pred = index("predictive", ("rival",))
    effects = index("effects", ("rival", "metric"))
    subsets = index("strata", ("stratum", "rival"))
    if (set(pred) != {(k,) for k in LIBS} or set(effects) != {(k, m) for k in LIBS for m in METRICS}
            or set(subsets) != {(s, k) for s in SCOPES for k in LIBS}):
        raise ValueError("Incomplete comparisons")
    verdict = rows("decision")[0]
    p = sum(r["high"] < 0 and r["loo_high"] < 0 for r in pred.values())
    e = sum(r["upper"] < .03 for r in effects.values())
    expected = verdict["complete"] and p == 3 and e == 9 and verdict["max_error"] <= 1e-8
    if (verdict["tasks"] != 34 or p != verdict["predictive"] or e != verdict["explanation"]
            or expected != verdict["joint"] or len(tables["coalitions"]) != 12*34):
        raise ValueError("Contradictory 143 joint decision")
    return dict(tasks=tasks, means=rows("means"), pred=list(pred.values()),
                effects=list(effects.values()), strata=list(subsets.values()),
                decision=verdict, labels=labels, own=OWN, rivals=LIBS, seeds=OUTERS)


def render(tables, labels=TARGETS):
    data = json.dumps(payload(tables, labels), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = HTML.replace("@DATA@", data.replace("<", r"\u003c"))
    script = page.split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "--check"], input=script.encode(), check=True)
    subprocess.run(["node"], input=(STUB+script+CHECK).encode(), check=True)
    return page.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = render(archive())
    if args.build:
        DEST.write_bytes(html)
    elif not DEST.exists() or DEST.read_bytes() != html:
        raise ValueError("Benchmark.html does not match the 143 archive")
    print("143 OK: archive, 34 tasks, 4 models, 3 paired intervals, 9 limits, Node.js controls")


STUB = r"""
const assert=require("node:assert/strict"),elements={};
const document={getElementById:k=>elements[k]??={value:'',innerHTML:'',textContent:'',scrollIntoView(){}}};
"""

CHECK = r"""
const clean=()=>{for(const el of Object.values(elements))assert(!/NaN|undefined|Infinity/.test(el.innerHTML))};
const fixed=$('decision').innerHTML;
assert.equal(($('means').innerHTML.match(/<tr/g)||[]).length,4);
assert.equal(($('forest').innerHTML.match(/<tr/g)||[]).length,3);
assert.equal(($('limits').innerHTML.match(/data-upper=/g)||[]).length,9);
assert.equal(($('scopeTable').innerHTML.match(/<tr/g)||[]).length,4);
for(const value of [0,1,2,3,5]){
 $('margin').value=String(value);sensitivity();clean();
 assert.equal($('decision').innerHTML,fixed);
 assert($('sensitivity').innerHTML.includes(D.effects.filter(r=>r.upper<value/100).length+' из 9'));
}
for(const k of D.rivals)for(const m of Object.keys(metrics))for(const s of Object.keys(scopes)){
 jump(k,m,s);
 const reported=summary(k,m,s);
 assert.equal(visible.length,reported.tasks);
 assert(Math.abs(visible.reduce((a,t)=>a+t.d,0)/visible.length-reported.delta)<1e-11);
 assert.equal(($('rows').innerHTML.match(/data-task=/g)||[]).length,reported.tasks);
 for(const sort of ['delta','name','size','influence']){
  $('order').value=sort;sortRows();clean();
 }
 for(const v of visible){
  pick(v.name);
  assert($('focus').innerHTML.includes(D.labels[v.name]));
  assert.equal(($('focus').innerHTML.match(/data-model=/g)||[]).length,4);
  assert.equal(($('focus').innerHTML.match(/data-outer=/g)||[]).length,3);
 }
 clean();
}
assert.equal($('decision').innerHTML,fixed);
"""


HTML = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ConcentratedTableBoost · 34 задачи · BoostPaths 143</title>
<style>
:root{--ink:#172e3c;--dim:#516673;--line:#dce4e6;--teal:#086f62;--green:#def3eb;--red:#a23922;--sand:#f9eae1;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:var(--ink);font:15px/1.48 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,nav{max-width:1180px;padding:0 24px;margin:auto}
header{background:#182845;color:white}
nav,.flex,footer,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav{min-height:45px;font-size:13px;gap:20px}
nav strong{margin-right:auto;letter-spacing:.08em}
a{color:#305398;text-underline-offset:3px}
nav a{color:#e5f1fb;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3.2vw,40px);line-height:1.15;letter-spacing:-.04em}
h2{font-size:23px;line-height:1.26;letter-spacing:-.022em}
h3{font-size:18px}
p+p{margin-top:7px}
.hero{margin:22px 0 16px}
.hero p{font-size:16px;margin-top:8px;max-width:970px}
section,.card{background:white;border:1px solid var(--line);border-radius:13px;padding:18px 22px;margin-top:15px;scroll-margin-top:12px}
.flex{justify-content:space-between}
.small,small,th,footer{font-size:13px;color:var(--dim)}
.tag{color:var(--teal);font-weight:700;font-size:11px;letter-spacing:.11em;text-transform:uppercase;margin-bottom:3px}
.banner{display:grid;grid-template-columns:repeat(4,1fr);background:#20365a;padding:14px 0;color:#d4e5e9;font-size:14px;border-radius:12px}
.banner div{padding:0 20px}
.banner div+div{border-left:1px solid #446477}
.banner b{display:block;color:white;font:600 24px/1.4 var(--mono)}
.banner div:first-child b{color:#93eed6}
.lead{margin:7px 0 11px;color:var(--dim);font-size:14px}
.legend{display:flex;flex-wrap:wrap;justify-content:space-between;font-size:13px;color:var(--dim);margin-top:10px}
.ok{color:var(--teal)}
.bad{color:var(--red)}
.wrap{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;text-align:right}
td,th{padding:8px 10px;border-bottom:1px solid #e6ecee}
th{font-weight:600;white-space:normal;vertical-align:bottom}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border:none}
td{font-variant-numeric:tabular-nums}
td.n,.n{font:14px var(--mono)}
tr.selected td{background:#e8f6f1}
button,select{cursor:pointer;background:white;font:inherit;font-weight:600;color:var(--ink);padding:6px 10px;border:1px solid #b7c8cd;border-radius:7px;min-height:34px}
select{max-width:100%;font-size:14px}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #e59f2a;outline-offset:3px}
button:hover,select:hover{border-color:var(--teal);color:var(--teal)}
.pick{border:0;background:transparent;padding:0;min-height:20px;color:#245387;text-decoration:underline;text-underline-offset:3px;text-decoration-color:#bccadb}
.plot{width:35%;min-width:195px}
.bar{height:22px;position:relative;background:linear-gradient(to right,#f1f5f5 49.8%,#718c98 49.8%,#718c98 50.2%,#f1f5f5 50.2%);border-radius:3px}
.bar b,.bar i,.bar em{position:absolute;display:block}
.bar b{top:3px;bottom:3px;background:var(--k)}
.bar i{top:50%;height:3px;transform:translateY(-50%);background:#557885}
.bar i:before,.bar i:after{content:"";position:absolute;top:-4px;width:2px;height:11px;background:#557885}
.bar i:after{right:0}
.bar i:before{left:0}
.bar em{top:50%;height:10px;width:10px;transform:translate(-50%,-50%);border-radius:50%;background:var(--teal);outline:1px solid white}
.note{padding:11px 14px;background:#eef3f6;border-radius:8px;margin-top:11px;font-size:14px}
.note strong{white-space:nowrap}
.info{padding-top:10px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0 10px}
.stats div{border-radius:8px;padding:9px 13px;background:#f1f5f6;font-size:13px;color:var(--dim)}
.stats strong{display:block;font:600 18px/1.5 var(--mono);color:var(--ink)}
.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:18px;align-items:start}
aside{background:#f1f5f6;border-radius:10px;padding:15px;position:sticky;top:10px}
aside table{font-size:13px}
aside th,aside td{padding:6px 4px}
aside .n{font-size:13px}
aside p{font-size:14px;margin-top:10px}
.scroller{overflow:auto;max-height:535px}
.scroller thead th{position:sticky;top:0;background:white;z-index:2}
.scroller td{padding:5px 8px}
.scroller tr:hover td{background:#eef5f8}
.scroller .plot{width:53%;min-width:130px}
.scroller button{font-size:14px}
label{font-size:13px;color:var(--dim);display:flex;flex-direction:column;gap:3px}
details{border-top:1px solid var(--line);margin-top:12px;padding-top:10px}
summary{cursor:pointer;font-weight:600;color:#245387;font-size:14px}
.audit{border-top:4px solid #455d90}
.badge{font-size:12px;border-radius:5px;padding:3px 7px;background:var(--green);font-weight:600}
.badge.bad{background:var(--sand)}
footer{padding:20px 2px 38px;gap:15px}
@media(max-width:930px){
 .grid{grid-template-columns:1fr}
 aside{position:static;order:-1}
 .banner div{padding:0 12px}
 .stats strong{font-size:16px}
 .banner b{font-size:22px}
}
@media(max-width:700px){
 main,nav{padding:0 12px}
 nav{gap:8px;font-size:12px;padding-top:8px;padding-bottom:8px}
 nav strong{width:100%;margin-right:0}
 .stats strong{overflow-wrap:anywhere}
 
 .hero p{font-size:15px}
 section{padding:14px}
 .stats,.banner{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:12px}
 .banner div:nth-child(3){border:0}
 .banner{font-size:13px}
 .stats div{padding:7px}
 .stats strong{font-size:15px}
 th,td{padding:6px}
 .wrap,.scroller{margin:0 -6px}
 .wrap td:first-child,.wrap th:first-child{position:sticky;left:0;background:white;z-index:1}
 .line,label{width:100%;min-width:0}
 select{font-size:13px}
 .scroller .plot{min-width:115px}
 .scroller td{padding:5px 4px}
 .scroller .n,.scroller button{font-size:12px}
 .scroller .hide{display:none}
}

.banner div{min-width:0}
.stats div{min-width:0}
.banner b{white-space:nowrap}
.subhead{font-size:13px;font-weight:600;letter-spacing:.04em;color:#3e5385;margin-bottom:7px}
.headline strong{color:#193457}
.badge{white-space:nowrap}
.bar em.bad{background:var(--red)}

#scopeTable td:not(:first-child) button{font:14px var(--mono)}
#scopeTable td:not(:first-child) button.bad{color:var(--red)}
#scopeTable td:not(:first-child) button.ok{color:var(--teal)}
#limits td:not(:first-child) button{min-height:0;border:none;padding:0;background:transparent}
#limits td:not(:first-child) button:hover{outline:2px solid #879da8}
.outcome{font-size:14px;font-weight:600;margin:2px 0 7px}
@media(min-width:931px){.hero p{max-width:1080px}}
@media(max-width:450px){
 .banner b{font-size:17px}
 .stats strong{font-size:14px}
 .banner div{padding:0 10px}
 .stats div{padding:7px 5px}
 .banner,.stats div{font-size:12px}
}

:root{--accent:#515eae;--deep:#18264b}
header{background:#122445}
h1{font-size:clamp(23px,3.8vw,40px);overflow-wrap:anywhere}
h1 span{display:inline-block;color:#495f7e;font-weight:500;letter-spacing:-.03em}
.hero{margin-top:24px}
.hero .subhead{color:#4d588d}
.hero p{max-width:none;color:#344763}
.banner{background:linear-gradient(115deg,#18294a,#213f61);grid-template-columns:1.15fr 1fr 1fr 1fr}
.banner b{font:600 23px/1.6 var(--mono)}
.banner div:first-child b{font:600 22px/1.6 "Segoe UI",sans-serif}
.banner b.caution,.banner div:first-child b.caution{color:#ffd2af}
.banner .pass{color:#98f0dc}
.banner a{color:inherit;text-decoration:none}
.banner a:hover{text-decoration:underline}
.mini{display:inline-block;font:600 12px var(--mono);letter-spacing:.02em}
.badge{font-size:13px}
.badge.bad{background:#ffede3}
.note{background:#f0f3f9}
.primary,.audit{border-top:4px solid #58649c}
.primary{border-top-color:#247767}
.audit #limits button{min-width:135px;text-align:right}
#limits .tiny{font-weight:400;color:var(--dim);margin-right:7px}
#limits .badge{display:inline-block;min-width:74px;text-align:center}
.actions{display:flex;align-items:end;gap:8px;flex-wrap:wrap;margin-top:12px}
.actions label{flex:1}
.actions select{width:100%;min-width:136px}
.actions label:nth-child(2){flex:1.45}
.actions label:nth-child(4){flex:1.25}
.info-line{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:16px;margin-top:13px}
#sensitivity{font-size:14px}
#metrics .small{max-width:970px}
#focus p{font-size:13px}
#focus .wrap{margin:0}
#focus table{font-variant-numeric:tabular-nums}
#focus h3{display:inline-block;margin-bottom:3px}
#focus details{margin-top:10px}
#focus tbody tr.highlight td{background:#e2e8f4}
#focus td{font-size:13px}
#focus .tag{font-size:11px}
#focus .focus-score{padding:9px 10px;margin:12px 0;background:white;border-radius:8px}
#focus .focus-score strong{font:600 15px var(--mono)}
#focus .outcome{font-size:14px;margin-bottom:5px}
#focus .small a{font-size:12px}
.scroller{max-height:580px}
.scroller .plot{width:43%}
.fine{color:var(--dim);font-size:12px}
.where{min-width:0;max-width:100%}
@media(max-width:930px){
 .actions{display:grid;grid-template-columns:1fr 1fr 1fr}
 .banner b,.banner div:first-child b{font-size:19px}
 .banner div{padding:0 12px}
 .grid{grid-template-columns:1fr}
 .scroller{max-height:435px}
}
@media(max-width:700px){
 .banner{grid-template-columns:repeat(2,minmax(0,1fr))}
 .banner b,.banner div:first-child b{font-size:17px}
 .info-line{grid-template-columns:1fr;gap:6px}
 .actions{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
 .actions label:nth-child(2){grid-column:span 2;grid-row:1}
 .actions select{min-width:0;padding:5px;font-size:13px}
 aside{padding:11px}
 .wrap #focus td:first-child{position:static}
 #focus .wrap td:first-child,#focus .wrap th:first-child{background:#f1f5f6}
 #focus .wrap td,#focus .wrap th{font-size:12px}
 .scroller .plot{min-width:76px}
 .scroller .n,.scroller button{font-size:12px}
 nav{gap:12px}
 nav strong{width:auto}
}
@media(max-width:420px){
 nav{gap:8px}
 nav strong{width:100%}
 main,nav{padding-left:9px;padding-right:9px}
 .stats strong{font-size:13px}
 section{padding:12px}
 .banner div{padding:0 9px}
 .banner div:first-child b{font-size:15px}
}
</style></head>
<body>
<header><nav><strong>BOOSTPATHS &nbsp; / &nbsp; 143</strong><a href="#loss">Потери</a><a href="#audit">Объяснения</a><a href="#tasks">Задачи</a><a href="#cost">Ресурсы</a></nav></header>
<main>
<div class="hero">
<div class="subhead">ВНЕШНЯЯ ПРОВЕРКА &nbsp; · &nbsp; 34 задачи &nbsp; / &nbsp; 4 метода &nbsp; / &nbsp; 3 разбиения</div>
<h1>ConcentratedTableBoost <span>на реальных данных</span></h1>
<p class="headline" id="headline"></p>
</div>
<div class="banner" id="decision"></div>
<p class="small info">Для общего успеха нужны все 3 сравнения Log Loss, все 9 условий для объяснений, полное покрытие панели и погрешность восстановления логита не выше 10⁻⁸. Считаем по одним и тем же моделям и разбиениям.</p>
<section class="primary" id="loss">
<div class="flex"><div><div class="tag">01 · Предсказания</div><h2>Разница в Log Loss</h2></div><a class="small" href="#tasks">Открыть задачи ↓</a></div>
<p class="lead">Из потери ConcentratedTableBoost вычитаем потерю соперника. Точки показывают среднее Δ по 34 задачам, отрезки — парные интервалы Стьюдента уровня 98,33%. Центральная линия соответствует нулю.</p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Победы / поражения</th><th class="plot">← выигрыш · проигрыш →</th><th>Среднее Δ</th><th>Интервал</th><th>Макс. Δ без одной</th><th>Критерий</th></tr></thead><tbody id="forest"></tbody></table></div>
<p class="small info">Верхняя граница интервала с поправкой Бонферрони на три библиотеки и максимальное среднее Δ после удаления одной задачи должны быть строго меньше нуля. Нажмите на соперника, чтобы проверить вклад отдельных задач.</p>
<div class="note" id="risk"></div>
<details><summary>Четыре метода и величина разницы</summary>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Log Loss ↓</th><th>Brier ↓</th><th>ROC AUC ↑</th><th>Ранг ↓</th><th>CPU, с ↓</th></tr></thead><tbody id="means"></tbody></table></div>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Снижение потери</th><th>Медиана Δ</th><th>Усечённое среднее</th><th>Рост &gt; 0,01</th><th>Верхняя граница для 1%</th></tr></thead><tbody id="sizes"></tbody></table></div>
<p class="small info">Снижение равно единице минус отношение средних потерь. Для усечённого среднего убраны шесть самых больших и шесть самых маленьких разностей. Для дополнительного порога 1% из потери исследуемого метода вычитается 99% потери соперника. Верхняя граница ниже нуля поддерживает снижение более чем на 1%. Ранги присваиваются отдельно внутри задачи. Эти величины не входят в совместное решение.</p></details>
</section>
<section class="audit" id="audit">
<div class="flex"><div><div class="tag">02 · Объяснения логита</div><h2>Девять проверок неухудшения</h2></div><a class="small" href="#tasks">Разобрать разности ↓</a></div>
<p class="lead">В каждой ячейке слева среднее ухудшение, справа его односторонняя верхняя граница в процентных пунктах. Условие выполнено только при границе строго ниже +3 п. п. Выберите ячейку для просмотра задач.</p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Компактность</th><th>Устойчивость</th><th>Маскирование</th><th>Выполнено</th></tr></thead><tbody id="limits"></tbody></table></div>
<div class="note" id="bottleneck"></div>
<div class="info-line">
<label>Допуск для сценария<select id="margin" onchange="sensitivity()"><option value="0">0 п. п.</option><option value="1">1 п. п.</option><option value="2">2 п. п.</option><option value="3" selected>3 п. п. · основной</option><option value="5">5 п. п.</option></select></label>
<div id="sensitivity" aria-live="polite"></div></div>
<details id="metrics"><summary>Определения и абсолютные значения</summary>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Доля полей ↓</th><th>Совпадение троек ↑</th><th>Победы при маскировании ↑</th></tr></thead><tbody id="attrMeans"></tbody></table></div>
<p class="small info">На первых 32 тестовых строках используем общие перестановочные оценки вкладов в логит. Один игрок — исходное поле целиком со всеми индикаторами. Для четырёх обучающих опор берём по четыре порядка добавления полей и обратные им порядки, всего 32 пути. Изменение логита восстанавливается суммой приращений.</p>
<div id="explainTerms" class="small"></div>
<p class="small info">Верхняя граница равна среднему ухудшению плюс его стандартная ошибка по задачам, умноженная на квантиль Стьюдента уровня 1 − 0,05/9. Допуск в 3 п. п. соответствует 0,09 позиции из ведущей тройки. Он не калиброван по оценкам людей. Маскирование может создавать редкие сочетания признаков.</p></details>
</section>
<section id="tasks">
<div class="flex"><div><div class="tag">03 · Диагностика</div><h2>Вклад задач в среднюю разность</h2></div><a class="small" href="#loss">К основным результатам ↑</a></div>
<div class="actions">
<label>Соперник<select id="rival" onchange="selectRows()"></select></label>
<label>Показатель<select id="metric" onchange="selectRows()"></select></label>
<label>Срез<select id="scope" onchange="selectRows()"></select></label>
<label>Порядок<select id="order" onchange="sortRows()"><option value="delta">От лучших к худшим</option><option value="influence">По влиянию</option><option value="name">По названию</option><option value="size">По объёму обучения</option></select></label>
<label>Задача<select id="where" onchange="pick(this.value)"></select></label>
</div>
<div class="stats" id="stats"></div>
<p id="guide" class="lead"></p>
<div class="grid">
<div class="scroller"><table><thead><tr><th>Задача</th><th class="hide">Обучение</th><th class="plot">← лучше · хуже →</th><th>Разность</th></tr></thead><tbody id="rows"></tbody></table></div>
<aside id="focus" aria-live="polite"></aside>
</div>
<p class="small info">Число строк обучения усреднено по трём разбиениям и округлено. Влияние — абсолютное изменение среднего при исключении задачи. В карточке меняется только описательное среднее. Интервалы и совместное решение сохраняют исходный набор.</p>
<details><summary>Сравнения Log Loss по группам задач</summary>
<div class="wrap"><table><thead><tr><th>Срез</th><th>Задач</th><th>CatBoost</th><th>LightGBM</th><th>XGBoost</th></tr></thead><tbody id="scopeTable"></tbody></table></div>
<p class="small info">В столбцах показано среднее Δ. Выберите ячейку для просмотра интервала. A и B обозначают части реестра, а группы по объёму используют средний размер внешнего обучения. Срезы описательные. Выбор лучшей подгруппы после просмотра может завысить ожидаемый выигрыш.</p></details>
</section>
<section id="cost">
<div class="tag">04 · Ресурсы и точность расчёта</div><h2>Сколько заняли обучение и объяснение</h2>
<p class="lead">Процессорное время на один запуск с тремя подгонками. У каждой подгонки шесть траекторий до 768 шагов. Число траекторий одинаково, вычислительная стоимость может различаться.</p>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Обучение, с</th><th>Оценено шагов</th><th>Прогноз, мкс/стр.</th><th>Перестановки, с</th><th>Групповые вклады, с</th></tr></thead><tbody id="times"></tbody></table></div>
<p class="small info">Среднее по задачам после усреднения разбиений и запусков. В обучение входит подбор и сборка итоговой модели. Подготовка данных и прогрев исключены. Для прогноза время на весь тест делится на число строк. Короткие вызовы могут дать ноль из-за разрешения таймера. Перестановки — общий этап обработки 32 строк. Последняя колонка — четыре вызова встроенного группового объяснения, выполненные только у исследуемого метода.</p>
<div class="note" id="validation"></div>
</section>
<section>
<h3>Границы вывода</h3>
<p class="lead">Панель собрана вручную из открытых источников. Часть меток задана порогами, у некоторых задач мало независимых групп. Проверка оценивает бинарную классификацию на выбранных источниках. Совместное решение не даёт гарантии переноса на другую выборку задач.</p>
<p class="small">Все четыре модели получают общие числовые матрицы после кодирования категорий по внешнему обучению. ConcentratedTableBoost дополнительно использует группы исходных полей для сглаживания. Нативный CatBoost в основное сравнение не входит. Внешние группы задаются источником, внутреннее разбиение сохраняет одинаковые профили. Разные профили одного объекта могут пересекать границу внутреннего разбиения.</p>
<p class="small">Критерии зафиксированы локально до обучения. Усредняем качество двух запусков на каждом разбиении, затем трёх разбиений одной задачи. В общем среднем у всех 34 задач одинаковый вес. Устойчивость измеряется по двум запускам на тех же тестовых строках. Интервалы зависят от независимости задач и распределения разностей. Поправки Бонферрони применены внутри двух семейств, общего 95% покрытия всех 12 параметров не заявляем.</p>
</section>
<footer><a href="../../research/confirm143/plan.md">План 143</a><a href="../../research/confirm143/training.md">Измерения</a>
<a href="../../research/confirm143/sources_a.md">Источники A</a><a href="../../research/confirm143/sources_b.md">Источники B</a>
<a href="../../research/confirm143/audit_b.md">Проверка меток B</a>
<a href="tasks.csv">Задачи</a><a href="predictive.csv">Интервалы</a><a href="effects.csv">Границы</a><a href="decision.csv">Решение</a></footer>
</main>
<script>
'use strict';
const D=@DATA@;
const own=D.own, rivals=D.rivals;
const model={concentrated:'ConcentratedTableBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost'};
const short=k=>k===own?'Concentrated':model[k];
const metrics={logloss:'Log Loss',fraction90:'Компактность',top3:'Устойчивость',mask_win:'Маскирование'};
const attr=Object.keys(metrics).slice(1);
const scopes={all:'Все задачи',a:'Часть A',b:'Часть B',small:'≤ 2 000 строк',large:'> 2 000 строк'};
const terms={
 logloss:'Натуральный логарифм. Из потери ConcentratedTableBoost вычитаем потерю соперника.',
 fraction90:'Минимальная доля исходных полей для 90% суммы абсолютных вкладов. При нулевой массе доля равна 1. Меньше — лучше.',
 top3:'Совпадение ведущих троек между запусками, делённое на три. Пустая позиция не даёт совпадения. Больше — лучше.',
 mask_win:'Доля побед ведущей тройки над 16 случайными по модулю изменения логита, для каждой из четырёх резервных строк. Ничья даёт половину балла. Больше — лучше.'
};
const $=id=>document.getElementById(id);
const show=(id,v)=>$(id).innerHTML=v;
const fmt=(v,n=6)=>v.toFixed(n).replace('.',',').replace('-','−');
const sig=(v,n=6)=>(v>0?'+':'')+fmt(v,n);
const sci=x=>x.toExponential(2).replace('.',',').replace('e-',' × 10⁻').replace(/10⁻(\d+)$/,(_,n)=>'10⁻'+[...n].map(c=>'⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join(''));
const pct=x=>fmt(100*x,2)+' %';
const gap=(m,v)=>m==='logloss'?sig(v):sig(100*v,2)+' п. п.';
const score=(m,v)=>m==='logloss'?fmt(v):pct(v);
const orient=m=>['logloss','fraction90'].includes(m)?1:-1;
const cls=x=>x<0?'ok':x>0?'bad':'';
const td=(v,css='')=>'<td class="n '+css+'">'+v+'</td>';
const badge=(s,ok)=>'<span class="badge '+(ok?'ok':'bad')+'">'+s+'</span>';
const pair=r=>r.wins+' / '+r.losses+(r.ties?' · '+r.ties+' нич.':'');
const CI=r=>'['+sig(r.low)+'…'+sig(r.high)+']';
const stat=(key,v)=>'<div>'+key+'<strong>'+v+'</strong></div>';
const opt=(k,v)=>'<option value="'+k+'">'+v+'</option>';
const options=o=>Object.entries(o).map(([k,v])=>opt(k,v)).join('');
const go=(k,m,s='all')=>'jump(\''+k+'\',\''+m+'\',\''+s+'\')';
const link=(v,k,m,s='all',c='')=>'<button class="pick '+c+'" onclick="'+go(k,m,s)+'">'+v+'</button>';
const inScope=(v,s)=>s==='all'||s===v.part||(s==='small'?v.n_train<=2000:s==='large'&&v.n_train>2000);
let visible=[],chosen='',metric='logloss',rival=rivals[0],scope='all';

function summary(k,m,s){
 if(s==='all')return m==='logloss'?D.pred.find(p=>p.rival===k):D.effects.find(e=>e.rival===k&&e.metric===m);
 const r=D.strata.find(a=>a.rival===k&&a.stratum===s);
 return m==='logloss'?r:{tasks:r.tasks,delta:r[m+'_delta'],upper:r[m+'_upper']};
}
function overview(){
 const v=D.decision;
 const status=(pass,y,n)=>'<b class="'+(pass?'pass':'caution')+'">'+(pass?y:n)+'</b>';
 const title=v.joint?'Все условия совместной проверки выполнены.':'Совместный критерий не выполнен.';
 const reason=[];
 if(v.predictive<3)reason.push('преимущество по Log Loss над всеми тремя библиотеками');
 if(v.explanation<9)reason.push('неухудшение объяснений по всем девяти условиям');
 if(!v.complete||v.max_error>1e-8)reason.push('полное прохождение численных проверок');
 const message=reason.length?' Не удалось подтвердить '+reason.join(' и ')+'.':' Вывод относится к этой панели, общим числовым входам и выбранным процедурам подбора.';
 show('headline','<strong>'+title+'</strong>'+message+(v.joint?'':' Это не доказывает превосходства конкурентов.'));
 show('decision','<div>Совместное решение'+status(v.joint,'Выполнено','Не выполнено')+'</div>'+
  '<div><a href="#loss">Преимущество ↓</a>'+status(v.predictive===3,v.predictive+' из 3',v.predictive+' из 3')+'</div>'+
  '<div><a href="#audit">Неухудшение ↓</a>'+status(v.explanation===9,v.explanation+' из 9',v.explanation+' из 9')+'</div>'+
  '<div><a href="#cost">Ошибка логита ↓</a>'+status(v.max_error<=1e-8,sci(v.max_error),sci(v.max_error))+'</div>');
 const peak=1.09*Math.max(1e-12,...D.pred.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]));
 const pos=d=>50+50*d/peak;
 show('forest',D.pred.map(r=>'<tr><td>'+link(model[r.rival],r.rival,'logloss')+'</td><td>'+pair(r)+'</td><td class="plot">'+
  '<div class="bar"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><em class="'+cls(r.delta)+'" style="left:'+pos(r.delta)+'%"></em></div></td>'+
  td(sig(r.delta),cls(r.delta))+td(CI(r))+td(sig(r.loo_high))+'<td>'+badge(r.passed?'Да':'Нет',r.passed)+'</td></tr>').join(''));
 const sorted=D.means.slice().sort((a,b)=>a.logloss-b.logloss);
 const main=sorted.find(r=>r.model===own);
 const failed=D.pred.filter(r=>!r.passed).map(r=>model[r.rival]+' ('+[r.high>=0?'верхняя граница ≥ 0':'',r.loo_high>=0?'среднее без одной задачи ≥ 0':''].filter(Boolean).join(', ')+')');
 show('risk','Средняя Log Loss у ConcentratedTableBoost равна <strong>'+fmt(main.logloss)+'</strong>, средний ранг — '+fmt(main.rank,2)+' из 4. '+
  (failed.length?'Преимущество не подтверждено в сравнении с '+failed.join(', ')+'.':'Для всех трёх библиотек верхняя граница и максимальное среднее без одной задачи ниже нуля.'));
 const methodRow=(r,cells)=>'<tr'+(r.model===own?' class="selected"':'')+'><td><strong>'+model[r.model]+'</strong></td>'+cells+'</tr>';
 show('means',sorted.map(r=>methodRow(r,td(fmt(r.logloss))+td(fmt(r.brier))+td(fmt(r.auc))+td(fmt(r.rank,2))+td(fmt(r.cpu,3)))).join(''));
 show('sizes',D.pred.map(r=>'<tr><td>'+model[r.rival]+'</td>'+td(pct(r.reduction))+td(sig(r.median))+td(sig(r.trimmed20))+td(r.harm_01)+td(sig(r.upper_1pct))+'</tr>').join(''));
 show('times',sorted.map(r=>methodRow(r,td(fmt(r.cpu,3))+td(fmt(r.steps,1))+td(fmt(r.prediction_us,2))+td(fmt(r.permutation_cpu,3))+td(r.model===own?fmt(r.exact_cpu,3):'—'))).join(''));
 show('attrMeans',sorted.map(r=>methodRow(r,attr.map(m=>td(pct(r[m]))).join(''))).join(''));
 show('validation',(v.complete?'Покрытие полное. ':'Есть неполные данные. ')+'Наибольшая абсолютная ошибка восстановления логита равна '+sci(v.max_error)+
  '. Встроенное объяснение ConcentratedTableBoost сверили с полным перебором коалиций в '+v.oracle_checks+' из 408 случаев для полей и столбцов, где менялось не более 10 игроков. Максимальное расхождение '+sci(v.oracle_error)+'. Аддитивность вкладов сама по себе не гарантирует устойчивости ведущих полей.');
 show('limits',rivals.map(k=>{
  const rows=attr.map(m=>summary(k,m,'all'));
  return '<tr><td>'+model[k]+'</td>'+rows.map(r=>'<td><button data-upper="'+r.upper+'" onclick="'+go(k,r.metric)+'"><span class="tiny">'+sig(r.delta*100,2)+'</span>'+badge(sig(r.upper*100,2),r.passed)+'</button></td>').join('')+'<td><b>'+rows.filter(r=>r.passed).length+' / 3</b></td></tr>';
 }).join(''));
 const worst=D.effects.reduce((a,b)=>a.upper>b.upper?a:b);
 show('bottleneck','Самая высокая граница — <strong>'+gap('top3',worst.upper)+'</strong> для показателя «'+metrics[worst.metric]+'» в сравнении с '+model[worst.rival]+'. '+(worst.passed?'Все границы ниже выбранного допуска.':'При этой неопределённости нельзя подтвердить неухудшение по всем показателям.'));
 show('explainTerms',attr.map(m=>'<p class="info"><b>'+metrics[m]+'</b> · '+terms[m]+'</p>').join(''));
 show('scopeTable',Object.keys(scopes).slice(1).map(s=>'<tr><td>'+scopes[s]+'</td><td>'+summary(rivals[0],'logloss',s).tasks+'</td>'+
  rivals.map(k=>{const r=summary(k,'logloss',s);return '<td>'+link(sig(r.delta),k,'logloss',s,cls(r.delta))+'</td>'}).join('')+'</tr>').join(''));
 show('rival',rivals.map(k=>opt(k,model[k])).join(''));
 show('metric',options(metrics));show('scope',options(scopes));
 $('margin').value='3';sensitivity();
 $('rival').value=rivals[0];$('scope').value='all';$('metric').value='logloss';$('order').value='delta';
 selectRows();
}
function sensitivity(){
 const v=Number($('margin').value);
 const count=D.effects.filter(r=>r['below_'+v+'pp']).length;
 show('sensitivity','При допуске '+v+' п. п. пройдено <strong>'+count+' из 9</strong> условий. '+
  (v===3?'Это исходный порог.':'Это дополнительный сценарий.')+' Основная матрица и совместное решение всегда используют 3 п. п.');
}
function jump(k,m,s){
 $('rival').value=k;$('metric').value=m;$('scope').value=s;
 selectRows();$('tasks').scrollIntoView({block:'start'});
}
function selectRows(){
 rival=$('rival').value;metric=$('metric').value;scope=$('scope').value;
 const base=summary(rival,metric,scope);
 const ll=metric==='logloss';
 visible=Object.entries(D.tasks).filter(([_,t])=>inScope(t[own],scope)).map(([name,t])=>{
  const a=t[own],b=t[rival];
  const d=orient(metric)*(a[metric]-b[metric]);
  const loo=(base.tasks*base.delta-d)/(base.tasks-1);
  return {name,a,b,d,impact:Math.abs(loo-base.delta),loo};
 });
 const win=visible.filter(v=>v.d < -1e-12).length;
 const lose=visible.filter(v=>v.d > 1e-12).length;
 const neutral=visible.length-win-lose;
 show('stats',stat('Среднее Δ',gap(metric,base.delta))+stat('Верхняя граница',gap(metric,ll?base.high:base.upper))+
  stat('Лучше / хуже / равно',win+' / '+lose+' / '+neutral)+stat('Задачи',base.tasks));
 const level=ll?'Интервал 98,33% <b>'+CI(base)+'</b>.':'Граница с поправкой на 9 условий. Разности в процентных пунктах.';
 const from=orient(metric)>0?'ConcentratedTableBoost − '+model[rival]:model[rival]+' − ConcentratedTableBoost';
 show('guide',(scope==='all'?'Вся панель. ':'Описательный срез. ')+level+' '+from+'. <b>Отрицательное Δ лучше для ConcentratedTableBoost.</b> '+(ll?'':terms[metric]));
 show('where',visible.map(r=>r.name).sort().map(k=>opt(k,k)).join(''));
 if(!visible.some(v=>v.name===chosen))chosen=visible.reduce((a,b)=>a.impact>b.impact?a:b).name;
 sortRows();
}
function sortRows(){
 const orders={name:(a,b)=>a.name.localeCompare(b.name),delta:(a,b)=>a.d-b.d,
  size:(a,b)=>b.a.n_train-a.a.n_train,influence:(a,b)=>b.impact-a.impact};
 visible.sort(orders[$('order').value]);pick(chosen);
}
function pick(name){
 chosen=name;$('where').value=name;
 const peak=Math.max(1e-12,...visible.map(r=>Math.abs(r.d)));
 const plot=d=>'<div class="bar"><b style="width:'+(50*Math.abs(d)/peak)+'%;'+(d<0?'right:50%;--k:#086f62':'left:50%;--k:#b65335')+'"></b></div>';
 show('rows',visible.map(r=>'<tr data-task="'+r.name+'"'+(r.name===name?' class="selected"':'')+'><td><button class="pick" aria-pressed="'+(r.name===name)+'" onclick="pick(\''+r.name+'\')">'+r.name+'</button></td>'+
  '<td class="hide">'+Math.round(r.a.n_train)+'</td><td class="plot">'+plot(r.d)+'</td>'+td(metric==='logloss'?sig(r.d):sig(100*r.d,2),cls(r.d))+'</tr>').join(''));
 const r=visible.find(v=>v.name===name);
 const list=Object.values(D.tasks[name]).sort((a,b)=>orient(metric)*(a[metric]-b[metric]));
 const lines=list.map(t=>'<tr data-model="'+t.model+'" class="'+(t.model===own?'selected':t.model===rival?'highlight':'')+'"><td>'+short(t.model)+'</td>'+
  td(score(metric,t[metric]))+td(fmt(t.cpu,2))+'</tr>').join('');
 const splits=D.seeds.map((s,i)=>{
  const a=r.a.trials[i],b=r.b.trials[i],d=orient(metric)*(a[metric]-b[metric]);
  return '<tr data-outer="'+s+'"><td>'+s+'</td>'+td(a.n_test)+td(metric==='logloss'?sig(d):sig(100*d,2)+' п. п.',cls(d))+'</tr>';
 }).join('');
 const indicator=metric==='logloss'?'Log Loss':metrics[metric];
 show('focus','<div class="tag">Часть '+r.a.part.toUpperCase()+' · '+indicator+'</div><h3>'+name+'</h3>'+
  '<div class="outcome">'+D.labels[name]+'</div><div class="small">'+r.a.groups+' исходных полей · '+r.a.categorical+' категориальных · '+Math.round(r.a.n_test)+' тестовых строк в среднем</div>'+
  '<div class="focus-score">На задаче <strong class="'+cls(r.d)+'">'+gap(metric,r.d)+'</strong><br>Среднее без неё <strong>'+gap(metric,r.loo)+'</strong></div>'+
  '<div class="wrap"><table><thead><tr><th>Метод</th><th>'+indicator+(orient(metric)>0?' ↓':' ↑')+'</th><th>CPU, с</th></tr></thead><tbody>'+lines+'</tbody></table></div>'+
  '<p>По разбиениям в сравнении с '+model[rival]+'</p><table><thead><tr><th>Семя</th><th>Тест</th><th>Δ</th></tr></thead><tbody>'+splits+'</tbody></table>'+
  '<p class="small">Три разбиения зависимы. В CPU учтена подгонка всех трёх составляющих. <a href="../../research/confirm143/sources_'+r.a.part+'.md">Описание задачи</a></p>');
}
overview();
</script></body></html>"""


if __name__ == "__main__":
    main()
