"""Offline review of source-level comparisons in study 247."""
import argparse
import json
from math import comb, fsum
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.guarded247 import ledger


OUTPUT = ledger.OUT / "Review.html"
EPS = 1e-12


def _validate(panel):
    """Keep the public page independent of row-level predictions and timing logs."""
    require = ledger.require
    require(type(panel) is dict and panel, "Empty panel")
    for task, row in panel.items():
        require(type(task) is str and task.isascii() and task.replace("_", "").isalnum()
                and task not in ("__proto__", "constructor"), "Invalid source ID")
        require(type(row) is dict and set(row) == {"n", "width", "fields", "models"}
                and type(row["width"]) is int and type(row["fields"]) is int
                and 0 < row["fields"] <= row["width"], "Source metadata")
        require(len(row["n"]) == 3 and all(len(part) == 3 and
                all(type(n) is int and n > 0 for n in part) for part in row["n"]), "Partition")
        require(set(row["models"]) == set(ledger.MODES), "Methods")
        for model in ledger.MODES:
            runs = row["models"][model]
            require(len(runs) == 3, "Replications")
            for run in runs:
                require(set(run) == {"k", "pools", "display"} and type(run["k"]) is int
                        and run["k"] >= 0, "Exchange budget")
                require(set(run["pools"]) == set(ledger.RULES) and
                        set(run["display"]) == set(ledger.DISPLAY), "Rules")
                for pool in run["pools"].values():
                    metrics = ("loss", "brier", "auc", "clean", "worst")
                    require(set(pool) == {*metrics, "weights"}
                            and all(ledger.finite(pool[m]) for m in metrics)
                            and pool["loss"] >= 0 and pool["worst"] + 1e-9 >= pool["clean"]
                            and all(0 <= pool[m] <= 1 + EPS for m in ("auc", "brier")), "Metrics")
                    w = pool["weights"]
                    require(len(w) == 3 and all(ledger.finite(x) and 0 <= x <= 1 for x in w)
                            and abs(fsum(w) - 1) < 1e-10, "Weights")
                for obj in run["display"].values():
                    require(set(obj) == {"frac", "fixed10"} and
                            all(ledger.finite(x) and 0 <= x <= 1 for x in obj.values()), "Display")


def _pair(data, left, method, right):
    """Average within each source before the sign test and the equal-source mean."""
    diff = []
    for item in data.values():
        def loss(m, rule):
            return fsum(r["pools"][rule]["loss"] for r in item["models"][m]) / 3
        diff.append(loss("flat", left) - loss(method, right))
    wins = sum(d < -EPS for d in diff)
    losses = sum(d > EPS for d in diff)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(model=method, rule=right, delta=fsum(diff) / len(diff),
                wins=wins, ties=len(diff)-n, losses=losses, p=p, median=median(diff))


def _family(data, left, rivals):
    rows = [_pair(data, left, *rival) for rival in rivals]
    bound = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        bound = max(bound, min(1., row["p"] * (len(rows)-i)))
        row["holm"] = bound
    return rows


def _explanations(data):
    def average(method, rule, metric):
        return fsum(fsum(r["display"][rule][metric] for r in task["models"][method]) / 3
                    for task in data.values()) / len(data)
    return {rule: {m: {metric: average(m, rule, metric) for metric in ("frac", "fixed10")}
                   for m in ledger.MODES} for rule in ledger.DISPLAY}


def render(data=None):
    if data is None:
        from research.guarded247.tables import interactive
        data = interactive()
    _validate(data)
    main = _family(data, "first", [(m, "first") for m in ledger.LIBS])
    secondary = _family(data, "guard", [(m, rule) for rule in ("guard", "best")
                                      for m in ledger.LIBS] + [("flat", "first"), ("flat", "best")])
    payload = dict(panel=data, methods=ledger.MODES, rules=ledger.RULES, display=ledger.DISPLAY,
                   main=main, secondary=secondary, explanations=_explanations(data), eps=EPS)
    packed = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", packed.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Flat и три библиотеки бустинга · BoostPaths 247</title>
<style>
:root{--ink:#172e42;--soft:#516475;--rule:#d6e0e3;--green:#00695e;--red:#a83927;--wash:#edf4f3;--blue:#245ba1}
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}button,select{font:inherit;color:inherit;background:white;cursor:pointer;border:1px solid #becdd3;border-radius:8px;padding:8px 11px}button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #df922d;outline-offset:3px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-.043em;font-weight:680;max-width:900px;margin:12px 0}
h2{font-size:25px;line-height:1.23;letter-spacing:-.025em}h3{font-size:18px}strong,b{font-weight:650}p{max-width:900px}
.wrap{width:min(1200px,93%);margin:auto}header{background:#122c40;color:#fff;padding:19px 0 53px}header p{color:#d7e5ed;font-size:16px}
nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{border-bottom:1px solid #365064;padding-bottom:15px;margin-bottom:26px;font-size:14px}nav b{font-size:17px}
nav a{margin-left:17px;color:#dcf6ef}.logo{display:flex;gap:10px;align-items:center}.logo svg{width:26px;height:26px}
.tag{font-size:12px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--green)}header .tag{color:#96e6d4}
main.wrap{margin-top:-26px;margin-bottom:44px}.paper{background:white;border:1px solid var(--rule);border-radius:16px;padding:22px;box-shadow:0 3px 6px #19344a05}
section{margin-bottom:20px;scroll-margin-top:12px}.small,small{font-size:13px;color:var(--soft)}.small{margin-top:7px}.good{color:var(--green)}.bad{color:var(--red)}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right}td,th{padding:9px 5px;border-bottom:1px solid #e3eaec;white-space:nowrap}th{font-size:12px;color:var(--soft);font-weight:550}td:first-child,th:first-child{text-align:left;padding-left:0}tr:last-child td{border-bottom:0}
.band{display:flex;border-radius:3px;overflow:hidden;height:9px;min-width:76px;background:#d7e0e6;margin:4px auto}.win{background:#078477}.lose{background:#cf634c}
.stat{margin:12px 0}.scroll{overflow:auto}.stat td:first-child{font-weight:650}.note{border-left:3px solid var(--blue);background:#f1f5fa;padding:12px 15px;font-size:14px;margin:11px 0 6px}
details{padding-top:12px;margin-top:12px;border-top:1px solid var(--rule)}summary{cursor:pointer;color:var(--blue);font-weight:600}details p{margin:10px 0}
.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0 9px}label{font-size:13px;color:var(--soft)}
select{display:block;width:100%;margin-top:4px;color:var(--ink);font-size:14px;min-height:39px}
.quick{display:flex;gap:7px;flex-wrap:wrap}.quick button{font-size:13px;padding:6px 9px}
.methods{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin:16px 0 5px}.methods button{padding:12px;text-align:left;background:#f8fafb;border-color:#dbe4e6}
.methods button[aria-pressed=true]{border-color:#284e65;box-shadow:inset 0 0 0 1px #284e65;background:#edf5fa}
.methods strong{font-size:22px;display:block;margin:4px 0}.methods small{display:block}
.two{display:grid;grid-template-columns:1fr 1.08fr;gap:16px;align-items:start}.two>*{min-width:0}
.chart{margin:12px 0 3px}.chart button,.key{display:grid;grid-template-columns:95px minmax(0,1fr) 83px;gap:6px;align-items:center;width:100%;padding:6px 8px;line-height:1.4;border-radius:6px;border:1px solid transparent;text-align:left;font-size:13px}
.chart button:hover{background:#f0f5f7}.chart button[aria-pressed=true]{background:#e8f0f7;border-color:#cddde9}.chart button span:first-child{overflow:hidden;text-overflow:ellipsis}.chart b,.key span:last-child{text-align:right}
.key{color:var(--soft);font-size:12px;padding-bottom:3px;margin-top:11px}.track{height:13px;position:relative;background:linear-gradient(to right,transparent 49.65%,#9fb1bf 49.65%,#9fb1bf 50.35%,transparent 50.35%)}
.track i{position:absolute;height:9px;top:2px;border-radius:2px}.key div{display:flex;justify-content:space-between}
.detail{scroll-margin-top:10px}.detail h2{overflow-wrap:anywhere}.detail table{font-size:13px}.detail td,.detail th{padding:7px 4px}.detail table td:first-child{padding-left:0}
.focus{background:#f0f6f7}.detail h3{margin:17px 0 6px}.weights{display:flex;gap:12px;margin-bottom:9px;flex-wrap:wrap}.weights span:before{content:"";display:inline-block;width:10px;height:10px;background:var(--c);border-radius:2px;margin-right:5px}
.mix{margin-top:7px;padding:11px;background:#f7f9fa;border-radius:8px}.mix .band{margin:6px 0 1px;height:8px}.mix .row{font-size:13px}.back{display:none}.muted{color:var(--soft)}
ul{padding-left:20px;margin-bottom:0}li{margin:5px 0}.rules strong{color:var(--ink)}.rules{columns:2;column-gap:30px}.rules p{break-inside:avoid}
@media(min-width:1000px) and (min-height:910px){.detail{position:sticky;top:10px}}
@media(max-width:930px){.two{grid-template-columns:1fr}.back{display:inline}.methods{grid-template-columns:repeat(3,1fr)}.controls{grid-template-columns:1fr 1fr}.chart{margin-top:3px}.chart button{min-height:38px}}
@media(max-width:660px){body{font-size:14px}.paper{padding:15px;border-radius:12px}nav a{margin:0 14px 0 0}.methods{grid-template-columns:1fr 1fr}.methods button{padding:9px}.methods strong{font-size:18px}.methods small{font-size:12px}.controls{gap:9px}.controls label{min-width:0}
select{padding:7px 6px;font-size:13px}.stat td,.stat th{font-size:12px;padding:7px 3px}.stat .hide{display:none}.stat td:first-child{white-space:normal}.band{min-width:52px}.rulecell{display:block}
h2{font-size:21px}.key,.chart button{grid-template-columns:80px minmax(0,1fr) 69px;gap:4px;padding:6px 3px;font-size:12px}.key{font-size:11px}.rules{columns:1}.detail td,.detail th{padding:7px 3px;font-size:12px}.detail small{font-size:12px}.two{gap:12px}.mix{padding:8px}.row{gap:7px}.mix .row{font-size:12px}}
@media(max-width:600px){
.mix table,.mix tbody,.mix td{display:block;width:100%}.mix thead{display:none}.mix tbody tr{display:grid;grid-template-columns:repeat(3,1fr);margin:7px 0;border-top:1px solid var(--rule)}
.mix tbody td{border:0}.mix tbody td:nth-child(2){grid-column:2/-1}
.mix tbody td:first-child::before{content:"Разрез "}.mix tbody td:first-child{font-weight:600}
.mix tbody td[data-name]{text-align:left;padding-top:1px}.mix tbody td[data-name]::before{content:attr(data-name);display:block;color:var(--soft);font-size:11px}
.contrast td,.contrast th{font-size:12px;padding:7px 2px}.contrast th{white-space:normal}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="logo"><svg viewBox="0 0 30 30" aria-hidden="true"><path d="M5 25V5M5 10H17V4M17 10v7h9M5 20h7v5" fill="none" stroke="#90e5d2" stroke-width="3"/></svg><b>BoostPaths</b> / 247</div>
<div><a href="#primary">Главный итог</a><a href="#explore">Разбор</a><a href="#limits">Методика</a></div></nav>
<span class="tag" id="stamp"></span>
<h1>Flat и три библиотеки бустинга</h1>
<p>Как часто Flat точнее при одной попытке? Что даёт смешивание трёх моделей?</p>
</div></header>
<main class="wrap">
<noscript>Включите JavaScript для просмотра локальных таблиц. Подключение к сети не требуется.</noscript>
<section class="paper" id="primary">
<div class="row"><h2>Первая конфигурация каждого метода</h2><span class="tag">Основная проверка</span></div>
<p class="small">Δ Log Loss = Flat − соперник. Меньше нуля выгодно Flat. У каждого источника один голос после усреднения трёх разрезов.</p>
<div id="result"></div>
<p class="small">В / Н / П — выигрыши, ничьи и поражения Flat. Нужны отрицательная средняя Δ и строгие победы более чем на половине источников против каждой библиотеки. Для статистического подтверждения также нужны все три p ≤ 0,05 после поправки Холма. Знаковый тест двусторонний, без ничьих.</p>
<details><summary>Отдельная проверка GuardBoost · восемь сравнений</summary>
<p>Слева всегда Flat с защищённой смесью. Справа указаны метод и правило. Поправка Холма применяется внутри этой семьи из восьми пар. Результат не меняет основную проверку.</p>
<div id="secondary"></div></details>
<details><summary>Объяснения · размер и устойчивость</summary>
<p>Средние доли по источникам. Для каждого правила отдельно проверяем, требует ли Flat в среднем не больше полей для 90 % абсолютного вклада и сохраняет ли знаковую тройку не реже, чем каждая из трёх библиотек. Устойчивость оценивается при переносе до 10 % массы с неизменным базовым логитом.</p>
<div id="contrast"></div><p class="small">Jump приведён для сравнения. Проверка описательная. В разборе ниже можно перейти к отдельным разрезам и источникам.</p></details></section>
<section class="paper" id="explore">
<div class="row"><h2>Сравнить методы</h2><div class="quick">
<button id="reset">Первая против первой</button><button id="protect">Guard против лучшей</button></div></div>
<div class="controls">
<label>Метрика<select id="metric">
<option value="loss">Log Loss ↓</option><option value="auc">AUC ↑</option><option value="brier">Brier ↓</option>
<option value="frac">Поля для 90 % ↓</option><option value="fixed10">Устойчивые тройки ↑</option></select></label>
<label>Правило Flat<select id="left"></select></label><label>Правило соперника<select id="right"></select></label>
<label>Разрезы<select id="rep"><option value="all">Среднее трёх</option><option value="0">Разрез 0</option><option value="1">Разрез 1</option><option value="2">Разрез 2</option></select></label></div>
<p class="small" id="direction"></p>
<div class="methods" id="methods" aria-label="Выбор соперника"></div>
<p class="small">Выберите карточку соперника для разбора. На карточке указаны средняя разность, число побед, ничьих и поражений Flat. Для проверки смешивания внутри Flat выберите карточку Flat.</p>
<div id="ruleinfo" class="note"></div>
</section>
<section class="two">
<article class="paper" id="sources"><div class="row"><h2>По источникам</h2><label>Упорядочить
<select id="sort"><option value="delta">От побед к поражениям</option><option value="size">По модулю Δ</option><option value="id" selected>По названию</option></select></label></div>
<div id="chartinfo" class="small"></div>
<div class="key"><span>Источник</span><div><span class="good">Лучше</span><span>0</span><span class="bad">Хуже</span></div><span>Δ</span></div>
<div id="chart" class="chart"></div>
<p class="small">Общая линейная шкала для видимых строк. Выберите строку, чтобы увидеть исходные оценки и веса моделей. Цвет отражает направление разности, а не её значимость.</p></article>
<article class="paper detail" id="detail" aria-live="polite"></article>
</section>
<section class="paper" id="limits">
<h2>Как читать результаты</h2>
<ul>
<li>Один источник даёт одно наблюдение. Разрезы могут использовать один и тот же внешний тест или пересекающиеся тесты. Показатели каждого разреза усредняются с равными весами, без объединения строк.</li>
<li>Flat сопоставляет порог по одному полю с парными условиями и платит штраф за выбор пары. Jump допускает только одиночные пороги. Одна попытка включает выбор числа деревьев на валидации. Другие правила используют три попытки с той же валидацией. Лимит каждой траектории — 1536 шагов, остановка после 50 шагов без улучшения. Равное число проб не означает равное время процессора.</li>
<li>Защита относится к выбранным логитам на валидации. Она допускает до k обменов меток между объектами разных классов, сохраняя их частоты. Модели при этом фиксированы. Гарантия не охватывает повторный выбор длины и качество на тесте.</li>
<li>Объяснения оцениваются на 32 объектах каждого теста. «Поля для 90 %» — средняя доля исходных полей, покрывающих 90 % абсолютного вклада в логит. «Устойчивые тройки» — доля объектов, где тройка ведущих полей и их знаки сохраняются при переносе до 10 % массы между восемью опорами с неизменным базовым логитом. Эти две диагностики не измеряют понимание людьми.</li>
<li>Источники не отбирались случайно из всех возможных таблиц. Знаковый тест предполагает независимые, равновероятные при нулевой гипотезе знаки. Ничья означает |Δ| ≤ 10⁻¹². Все переключатели относятся только к описательному разбору.</li></ul>
<details><summary>Справочник правил смешивания</summary><div id="glossary" class="rules"></div></details></section>
<div class="row small"><span>BoostPaths · 247 · Локальные агрегаты без исходных записей</span><a href="#primary">К главному итогу ↑</a></div>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {panel,methods,rules,display,main,secondary,explanations,eps}=JSON.parse($('payload').textContent);
const tasks=Object.keys(panel).sort(), all=[0,1,2], n=tasks.length;
const labels={catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',jump:'Jump',flat:'Flat'};
const names={first:'Первая',best:'Лучшая',mean:'Поровну',stack:'Оптимум',guard:'Guard',hard:'Одна с защитой',double:'Двойная защита',free:'Без баланса'};
const info={
 first:'Одна заранее заданная конфигурация.',
 best:'Одна из трёх по минимуму валидационной Log Loss.',
 mean:'Среднее трёх логитов с равными весами.',
 stack:'Смесь с минимумом Log Loss на неизменённой валидации.',
 guard:'Смесь с минимальным худшим отставанием от первой при обмене до k пар меток.',
 hard:'Одна из трёх по тому же критерию защиты, что и Guard.',
 double:'Смесь с защитой до 2k обменов пар в пределах размера меньшего класса.',
 free:'Смесь с защитой до 2k замен отдельных меток без сохранения частот классов.'
};
const descriptions={
 bundes:'Бундеслига',birdwatch:'Зимние учёты птиц',pwtfall:'Динамика ВВП на душу населения',
 esflow:'Денежный поток предприятий',beantrade:'Импорт кофе',biketime:'Длительность велопоездки',
 rain5city:'Осадки в пяти городах',ricefarm:'Рисовые хозяйства',
 anuran:'Записи голосов лягушек',avila:'Рукописи Авилы',seoulbias:'Температура в Сеуле',
 brumpark:'Парковки Бирмингема',tetouan:'Энергопотребление Тетуана',cobot:'Промышленный робот',
 roomcount:'Заполненность помещения',wifiloc:'Локализация по Wi-Fi',glove:'Положение кисти',
 swissmetro:'Swissmetro',optima:'Транспортный опрос Optima',hillstrom:'Рассылка Hillstrom',
 ranked10:'Игровые матчи',tafeng:'Покупки в Ta Feng',moocweek:'Онлайн-курс',ml1m:'Оценки MovieLens'
};
const colors=['#2559a5','#db8427','#227969'], mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const num=(x,d=5)=>x.toFixed(d).replace('.',',').replace('-','−');
function sig(x){
 if(Math.abs(x)<=eps)return '0';
 const m=Math.abs(x);
 return (x<0?'−':'+')+(m<.000005?m.toExponential(2).replace('.',','):num(m));
}
const pval=x=>x<.0001?'&lt;0,0001':num(x,4);
const cls=x=>x < -eps?'good':x>eps?'bad':'muted';
let rival='catboost', task=null, left, right, metric, reps, explanation, sign, rows;
function stat(items,showRule){
 const result=items.map(x=>`<tr><td>${labels[x.model]}${showRule?` <small class="rulecell">${names[x.rule]}</small>`:''}</td>
 <td class="${cls(x.delta)}"><b>${sig(x.delta)}</b></td><td class="hide">${sig(x.median)}</td>
 <td class="hide"><div class="band"><div class="win" style="width:${100*x.wins/n}%"></div><div style="width:${100*x.ties/n}%"></div><div class="lose" style="width:${100*x.losses/n}%"></div></div></td>
 <td><span class="good">${x.wins}</span> / ${x.ties} / <span class="bad">${x.losses}</span></td>
 <td class="hide">${pval(x.p)}</td><td>${pval(x.holm)}</td></tr>`).join('');
 return `<div class="scroll"><table class="stat"><thead><tr><th>Соперник</th><th>Средняя Δ</th><th class="hide">Медиана Δ</th><th class="hide"></th>
 <th><abbr title="Победы, ничьи, поражения">В / Н / П</abbr></th><th class="hide">p</th><th>p Холма</th></tr></thead><tbody>${result}</tbody></table></div>`;
}
function verdict(items){
 const hits=items.filter(x=>x.delta<0 && x.wins>n/2).length;
 return hits===items.length?'Описательный критерий выполнен':'Описательный критерий не выполнен';
}
function headline(){
 $('stamp').textContent=`Источников — ${n}   ·   Разрезов на каждый — 3`;
 const confirmed=main.every(x=>x.delta<0 && x.wins>n/2 && x.holm<=.05);
 $('result').innerHTML=stat(main,false)+`<div class="note"><strong>${verdict(main)}.</strong> ${confirmed?'Статистический критерий также выполнен.':'Общее статистическое подтверждение по трём сравнениям не получено.'}</div>`;
 $('secondary').innerHTML=stat(secondary,true)+`<p>${verdict(secondary.filter(x=>x.model==='flat'))} в сравнении GuardBoost с первой и лучшей моделями Flat.</p>`;
 const outcome=display.map(rule=>{
   const result=explanations[rule], flat=result.flat;
   const passed=main.every(({model:m})=>flat.frac<=result[m].frac && flat.fixed10>=result[m].fixed10);
   return `<b>${names[rule]}</b> · описательный критерий ${passed?'выполнен':'не выполнен'}`;
 });
 const cells=methods.map(m=>`<tr><td>${labels[m]}</td>${display.map(rule=>{
   const sample=explanations[rule][m];
   return `<td>${num(sample.frac,4)}</td><td>${num(sample.fixed10,4)}</td>`;
 }).join('')}</tr>`).join('');
 $('contrast').innerHTML=`<div class="scroll"><table class="contrast"><thead><tr><th>Метод</th>
 ${display.map(rule=>`<th colspan="2">${names[rule]}</th>`).join('')}</tr>
 <tr><th></th><th>Поля ↓</th><th>Тройки ↑</th><th>Поля ↓</th><th>Тройки ↑</th></tr></thead>
 <tbody>${cells}</tbody></table></div><div class="note">${outcome.join('<br>')}</div>`;
 $('glossary').innerHTML=rules.map(r=>`<p><strong>${names[r]} (${r})</strong>. ${info[r]}</p>`).join('');
}
function choices(){
 const a=display.includes($('left').value)?$('left').value:'first';
 const b=display.includes($('right').value)?$('right').value:'first';
 const pick=['frac','fixed10'].includes($('metric').value)?display:rules;
 for(const [which,prior] of [['left',a],['right',b]]){
   const old=$(which).value;
   $(which).innerHTML=pick.map(r=>`<option value="${r}">${names[r]}</option>`).join('');
   $(which).value=pick.includes(old)?old:prior;
 }
}
const run=(t,m,i)=>panel[t].models[m][i];
const score=(r,rule)=>(explanation?r.display:r.pools)[rule][metric];
const value=(t,m,rule)=>mean(reps.map(i=>score(run(t,m,i),rule)));
function comparison(m){
 const samples=tasks.map(t=>{
   const x=value(t,'flat',left), y=value(t,m,right);
   return {t,x,y,d:x-y};
 });
 const ds=samples.map(s=>s.d), avg=mean(ds);
 const w=ds.filter(d=>d*sign < -eps).length,l=ds.filter(d=>d*sign>eps).length;
 return {samples,avg,w,l};
}
function update(){
 left=$('left').value;right=$('right').value;metric=$('metric').value;
 reps=$('rep').value==='all'?all:[Number($('rep').value)];
 explanation=['frac','fixed10'].includes(metric);
 sign=['auc','fixed10'].includes(metric)?-1:1;
 $('direction').textContent=`Δ = Flat − соперник. Лучше для Flat, когда Δ ${sign===1?'ниже':'выше'} нуля. ${explanation?'Доли от 0 до 1. Объяснения доступны только для первой модели и Guard.':''}`;
 $('ruleinfo').innerHTML=left===right?`<b>Обе стороны · ${names[left]}.</b> ${info[left]}`:
 `<b>Flat · ${names[left]}.</b> ${info[left]}<br><b>Соперник · ${names[right]}.</b> ${info[right]}`;
 $('methods').innerHTML=methods.map(m=>{
   const {samples,avg,w,l}=comparison(m);
   if(m===rival)rows=samples;
   return `<button data-id="${m}" aria-pressed="${m===rival}"><b>${labels[m]}</b>
     <strong class="${cls(avg*sign)}">${sig(avg)}</strong><small>${w} / ${n-w-l} / ${l} · В / Н / П</small></button>`;
 }).join('');
 draw();
}
function draw(){
 const order=$('sort').value;
 rows.sort((a,b)=>(order==='size'?Math.abs(b.d)-Math.abs(a.d):order==='delta'?(a.d-b.d)*sign:0)||a.t.localeCompare(b.t,'en'));
 if(!task)task=rows[0].t;
 const max=Math.max(eps,...rows.map(v=>Math.abs(v.d)));
 const avg=mean(rows.map(v=>v.d)),direction=d=>cls(d*sign);
 const ordered=rows.map(v=>v.d).sort((a,b)=>a-b);
 const med=(ordered[(n-1)>>1]+ordered[n>>1])/2;
 const loo=n>1?` Без одного источника средняя Δ от ${sig((avg*n-ordered[n-1])/(n-1))} до ${sig((avg*n-ordered[0])/(n-1))}.`:'';
 const a=mean(rows.map(v=>v.x)), b=mean(rows.map(v=>v.y));
 $('chartinfo').innerHTML=`<b>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</b><br>
 Flat (${names[left]}) ${num(a)} − ${labels[rival]} (${names[right]}) ${num(b)}<br>
 Средняя Δ <b class="${direction(avg)}">${sig(avg)}</b>, медиана ${sig(med)}.${loo}`;
 $('chart').innerHTML=rows.map(({t,d})=>{
   const c=direction(d), width=50*Math.abs(d)/max;
   const bar=c==='muted'?'':`<i class="${c==='good'?'win':'lose'}" style="${c==='good'?'right':'left'}:50%;width:${width}%"></i>`;
   return `<button data-id="${t}" aria-pressed="${t===task}" title="${descriptions[t]||t}"><span>${t}</span>
     <span class="track">${bar}</span><b class="${c}">${sig(d)}</b></button>`;
 }).join('');
 details();
}
const f=x=>num(x,5);
function mix(m,rule){
 const samples=run.bind(null,task,m);
 const text=all.map(i=>{
   const row=samples(i),pool=row.pools[rule],w=pool.weights;
   const band=w.map((v,j)=>`<i style="width:${100*v}%;background:${colors[j]}"></i>`).join('');
   const weights=w.map(v=>num(v*100,1)+' %').join(' · ');
   return `<tr class="${reps.includes(i)?'focus':''}"><td>${i}</td><td><div>${weights}</div><div class="band">${band}</div></td>
   <td data-name="Чистая">${sig(pool.clean)}</td><td data-name="Худшая">${sig(pool.worst)}</td><td data-name="Тест">${sig(pool.loss-row.pools.first.loss)}</td></tr>`;
 }).join('');
 return `<div class="mix"><b>${labels[m]} · ${names[rule]}</b><div class="scroll"><table><thead>
 <tr><th>№</th><th>Веса по порядку</th><th>Чистая</th><th>Худшая</th><th>Тест</th></tr></thead><tbody>${text}</tbody></table></div></div>`;
}
function details(){
 const item=panel[task], name=labels[rival], selected=rows.find(v=>v.t===task);
 const metricLabel=$('metric').selectedOptions[0].textContent;
 function pairRow(label,x,y,focus){
   return `<tr class="${focus?'focus':''}"><td>${label}</td><td>${f(x)}</td><td>${f(y)}</td>
   <td class="${cls(sign*(x-y))}"><b>${sig(x-y)}</b></td></tr>`;
 }
 const splits=all.map(i=>pairRow('Разрез '+i,score(run(task,'flat',i),left),score(run(task,rival,i),right),reps.length===1 && reps.includes(i))).join('');
 const avg=pairRow('Среднее',mean(all.map(i=>score(run(task,'flat',i),left))),mean(all.map(i=>score(run(task,rival,i),right))),reps.length===3);
 const sets=item.n.map((s,i)=>`<tr><td>${i}</td>${s.map(v=>`<td>${v.toLocaleString('ru-RU')}</td>`).join('')}<td>${run(task,'flat',i).k}</td></tr>`).join('');
 const allRules=(explanation?display:rules).map(r=>`<tr><td>${names[r]}</td>${methods.map(m=>`<td>${f(value(task,m,r))}</td>`).join('')}</tr>`).join('');
 $('detail').innerHTML=`<div class="row"><span class="tag">${task}</span><a class="back small" href="#sources">К списку ↑</a></div>
 <h2>${descriptions[task]||task}</h2><p class="small">Исходных полей — ${item.fields}, числовых столбцов — ${item.width}.</p>
 <h3>${metricLabel} · <span class="${cls(sign*selected.d)}">Δ ${sig(selected.d)}</span></h3>
 <p class="small">Flat (${names[left]}) − ${name} (${names[right]})</p>
 <div class="scroll"><table><thead><tr><th>Внешний тест</th><th>Flat</th><th>${name}</th><th>Δ</th></tr></thead>
 <tbody>${splits}${avg}</tbody></table></div>
 <h3>Веса и влияние смешивания</h3>
 <p class="small">Все три Δ ниже — изменения Log Loss относительно первой модели своего метода. Отрицательные значения означают улучшение. Чистая и худшая (до k обменов) относятся к валидации, последняя — к внешнему тесту.</p>
 <div class="weights small">${colors.map((c,i)=>`<span style="--c:${c}">Модель ${i+1}</span>`).join('')}</div>
 ${mix('flat',left)}${mix(rival,right)}
 <details><summary>Размеры выборок и бюджет обменов</summary>
 <div class="scroll"><table><thead><tr><th>№</th><th>Обучение</th><th>Валидация</th><th>Тест</th><th>k</th></tr></thead><tbody>${sets}</tbody></table></div>
 <p class="small">k равно целой части четверти квадратного корня из числа валидационных строк, с ограничением по размеру меньшего класса.</p></details>
 <details><summary>Все методы и правила для ${task}</summary><p class="small">${metricLabel} · ${$('rep').selectedOptions[0].textContent}</p><div class="scroll">
 <table><thead><tr><th>Правило</th>${methods.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead><tbody>${allRules}</tbody></table></div></details>`;
}
function preset(a,b){
 $('metric').value='loss';choices();$('left').value=a;$('right').value=b;$('rep').value='all';
 if(rival==='flat' && a===b)rival='catboost';
 update();
}
$('reset').onclick=()=>preset('first','first');
$('protect').onclick=()=>preset('guard','best');
$('metric').onchange=()=>{choices();update()};
for(const name of ['left','right','rep'])$(name).onchange=update;
$('sort').onchange=draw;
$('methods').onclick=e=>{
 const b=e.target.closest('button');
 if(b){rival=b.dataset.id;update();$('methods').querySelector('[aria-pressed=true]').focus({preventScroll:true})}
};
$('chart').onclick=e=>{
 const b=e.target.closest('button');
 if(!b)return;
 task=b.dataset.id;
 for(const row of $('chart').children)row.setAttribute('aria-pressed',String(row===b));
 details();
 const box=$('detail').getBoundingClientRect();
 if(matchMedia('(max-width:930px)').matches || box.top < -40 || box.top>innerHeight-200)$('detail').scrollIntoView();
};
headline();preset('first','first');
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Review.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as f:
            f.write(html)
        print("Created", OUTPUT.name)
    else:
        ledger.require(OUTPUT.read_bytes() == html, "Review.html differs from archive")
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
