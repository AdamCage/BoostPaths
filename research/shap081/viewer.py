"""Static, offline PulseBoost report. Only Python's standard library is needed."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / "results"
OUTPUT = ROOT / "081/PulseBoost.html"
METRICS = ("logloss", "auc", "brier", "cpu")


def read(path):
    def value(x):
        if not x:
            return None
        try:
            number = float(x)
        except ValueError:
            return x
        if not isfinite(number):
            raise ValueError(f"{path}: nonfinite value")
        return number

    with (ROOT / path).open(encoding="utf-8-sig", newline="") as src:
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(src)]


def panel(series, stage, count, methods):
    effects = {r["model"]: r for r in read(f"{series}/effects.csv") if r["stage"] == stage}
    tasks = {}
    for r in read(f"{series}/tasks.csv"):
        if r["stage"] != stage:
            continue
        size = round(r["n_train"] + r["n_test"])
        row = tasks.setdefault(r["task"], {"n": size, "m": {}})
        if r["splits"] != 3 or size != row["n"] or r["model"] in row["m"]:
            raise ValueError(f"Unpaired measurements in {series}/{stage}")
        row["m"][r["model"]] = [r[k] for k in METRICS]
    if len(tasks) != count or len(effects) != methods:
        raise ValueError(f"Incomplete panel {series}/{stage}")
    for m, info in effects.items():
        scores = []
        diff = []
        for t in tasks.values():
            if t["m"].keys() != effects.keys():
                raise ValueError("Missing or extra model")
            scores.append(t["m"][m])
            diff.append(t["m"]["pulse"][0] - t["m"][m][0])
        for j, k in enumerate(METRICS):
            if not isclose(mean(a[j] for a in scores), info[k], abs_tol=1e-9):
                raise ValueError(f"Summary mismatch {stage}/{m}/{k}")
        if m != "pulse" and not (
            info["tasks"] == count and info["low"] <= info["delta"] <= info["high"]
            and isclose(mean(diff), info["delta"], abs_tol=1e-9)
            and info["wins"] == sum(d < -1e-12 for d in diff)
            and info["losses"] == sum(d > 1e-12 for d in diff)
        ):
            raise ValueError(f"Mismatch in paired effects {stage}/{m}")
    return {"effects": effects, "tasks": tasks}


def render():
    data = {
        "first": panel("078", "first", 22, 5),
        "ensemble": panel("078", "ensemble", 22, 5),
        "transfer": panel("077", "transfer", 56, 13),
        "cost": read("078/cost.csv"),
        "laws": read("077/mechanisms.csv"),
        "common": read("079/summary.csv"),
        "native": read("079/retinopathy.csv"),
        "scale": read("080/summary.csv"),
        "shap": read("081/summary.csv"),
    }
    for k, expected in (("cost", 5), ("laws", 8), ("common", 5), ("native", 2),
                        ("scale", 15), ("shap", 10)):
        if len(data[k]) != expected:
            raise ValueError(f"Incomplete section {k}")
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return TEMPLATE.replace("__DATA__", blob.replace("<", r"\u003c")).encode()


TEMPLATE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PulseBoost · Качество прогноза и объяснений</title>
<style>
:root{--ink:#152939;--muted:#526678;--paper:#f6f7f5;--border:#dae2e3;--gain:#007763;--loss:#aa411f;--blue:#2549af}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.53 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:4px}
a:hover{text-decoration-thickness:2px}
main,header>div,footer{max-width:1180px;width:94%;margin:auto}
header{background:#142c3c;color:white;border-bottom:5px solid #61d7b4}
nav,.row,.controls,.brand,.links{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
nav,.row{justify-content:space-between}
nav{padding:21px 0;border-bottom:1px solid #47606e;font-size:14px}
nav a{color:#d7e8ef;text-decoration:none}
.brand,.kicker{font-size:12px;letter-spacing:1.55px;font-weight:700;text-transform:uppercase}
.brand{color:#95ecd2}.brand svg{width:63px;height:26px}
.hero{padding:34px 0 42px;display:grid;grid-template-columns:1.55fr 1fr;gap:6%;align-items:center}
h1,h2,h3,p{margin:0}h1{font-size:clamp(44px,6vw,78px);letter-spacing:-.05em;line-height:1.05}
.hero p{margin-top:13px;font-size:clamp(16px,1.65vw,20px);color:#e2eef3;max-width:650px}
.hero aside{padding:4px 0 4px 26px;border-left:1px solid #73919a;font-size:16px;color:#cddde4}
.hero strong{color:#9df2d5;display:block;font-size:22px;margin-bottom:8px}
section{margin:37px 0 50px;scroll-margin-top:12px}
h2{font-size:clamp(24px,3vw,34px);line-height:1.16;letter-spacing:-.025em}
h3{font-size:20px;letter-spacing:-.01em}
.kicker{color:var(--gain);margin-bottom:6px}
p{margin-top:10px;max-width:94ch}
small,.note{font-size:14px;color:var(--muted)}
.box{background:white;border:1px solid var(--border);border-radius:16px;margin-top:18px;padding:24px;box-shadow:0 3px 6px #19395704}
.controls{margin:0 0 15px;align-items:flex-end}
label{display:grid;gap:6px;font-size:13px;font-weight:600;min-width:0}
select,input,button{font:inherit;color:var(--ink);border:1px solid #b8c6ce;border-radius:8px;padding:9px 12px;background:white;max-width:100%}
select,button{cursor:pointer}select,input{font-size:15px}
button:hover,select:hover{border-color:var(--gain)}
:focus-visible{outline:3px solid #6487df;outline-offset:3px}
#panel,#against{min-width:min(100%,240px)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}
.tile{border-left:3px solid #b9c9d1;padding:4px 14px}
.tile:first-child{border-color:var(--gain)}.tile b{display:block;font-size:clamp(22px,2.4vw,32px);line-height:1.32;letter-spacing:-.03em}
.tile small{display:block}
#verdict{border-radius:8px;background:#eef2f8;padding:12px 16px;margin:14px 0 20px;font-size:15px}
.scroll{overflow:auto;max-width:100%;margin-top:12px}
table{width:100%;border-spacing:0;border-collapse:separate;white-space:nowrap;font-size:14px}
td,th{text-align:right;padding:10px 12px;border-bottom:1px solid #e4e9eb}
th{color:var(--muted);background:#f3f6f7;font-size:13px;position:sticky;z-index:2;top:0}
td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#f5f8fa}
.selected,.selected:hover{background:#e4f6ef;font-weight:600}
th:first-child{border-top-left-radius:7px}th:last-child{border-top-right-radius:7px}
td button{color:var(--blue);font-weight:600;background:none;padding:2px 0;border:none;text-decoration:underline;text-underline-offset:3px}
td button[aria-pressed=true]{color:var(--gain)}
#tasks{max-height:520px;overscroll-behavior:auto}
#tasks table{font-size:13px}
#tasks td:first-child{font-weight:600}
.viz{min-width:215px;width:100%}
.plot{position:relative;display:block;height:19px;color:var(--gain);
background:linear-gradient(to right,transparent calc(50% - .5px),#768c9a calc(50% - .5px),#768c9a calc(50% + .5px),transparent calc(50% + .5px))}
.band,.bar{position:absolute;background:currentColor;top:8px;height:3px}
.band:before,.band:after{content:'';position:absolute;top:-3px;height:9px;width:1px;background:currentColor}
.band:before{left:0}.band:after{right:0}
.dot{position:absolute;top:4px;width:11px;height:11px;border:1px solid white;transform:translateX(-50%);border-radius:50%;background:currentColor}
.bar{top:5px;height:9px;border-radius:2px;min-width:1px}
.gain{color:var(--gain)}.loss{color:var(--loss)}
.legend{display:flex;justify-content:space-between;align-items:center;font-size:12px;gap:12px}
.legend span{font-weight:600}
.split{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:12px 0}
.split>*{min-width:0;font-size:14px;padding:12px 14px;border:1px solid var(--border);border-radius:8px}
.split b{display:block;font-size:16px}
.split b span{font-weight:500;float:right}
.subtitle{margin-top:24px;padding-top:22px;border-top:1px solid var(--border)}
details{margin-top:14px}summary{font-weight:600;color:var(--blue);cursor:pointer}
footer{padding:23px 0 42px;border-top:1px solid var(--border);font-size:14px}
@media(max-width:820px){
.hero,.split{display:block}.hero aside{margin-top:22px;padding-left:16px}.box{padding:16px}
.tiles{grid-template-columns:1fr 1fr;row-gap:16px}.tile{padding-left:9px}
section{margin:27px 0 38px}.links{gap:10px}.row{gap:8px}
td,th{padding:9px 8px}#tasks td:first-child,#forest td:first-child{position:sticky;left:0;background:#f1f5f6;z-index:1}
#tasks th:first-child,#forest th:first-child{left:0;z-index:3}
}
@media(max-width:520px){label{width:100%}nav{padding:15px 0}.hero{padding:24px 0}.box{padding:13px}small,.note{font-size:13px}.tile{padding-right:0}.tile b{font-size:21px}.links{font-size:13px}.split>*{margin-bottom:8px}}
@media print{body{background:white;font-size:12px}.scroll,#tasks{max-height:none;overflow:visible}.box{padding:6px}table,#tasks table,th{font-size:9px}td,th{padding:3px}.viz{min-width:120px}.controls,nav{display:none}tr{break-inside:avoid}*{print-color-adjust:exact}}
</style></head>
<body>
<header><div>
<nav><div class="brand"><svg viewBox="0 0 66 28" aria-hidden="true"><path d="M1 15h13l6-9 7 19 9-22 8 18 5-6h16" stroke="#7ee7c3" fill="none" stroke-width="3" stroke-linejoin="round"/></svg>BoostPaths · 077–081</div>
<div class="links"><a href="#quality">Качество</a><a href="#mechanism">Механизм</a><a href="#explain">Объяснения</a><a href="#scale">Масштаб</a></div></nav>
<div class="hero"><div><h1>PulseBoost</h1>
<p>На 22 новых таблицах у PulseBoost самая низкая средняя Log Loss среди пяти методов. Для всех трёх библиотек интервал разности включает ноль.</p></div>
<aside><strong>Что удалось подтвердить</strong>В основном опыте 078 гибридный путь снизил потерю относительно собственного древесного контроля. При общем лимите CPU этот вывод уже не подтверждается.</aside></div>
</div></header>
<noscript>Для интерактивного отчёта включите JavaScript. Подключение к сети не требуется.</noscript>
<main>
<section id="quality">
<div class="kicker">Сравнение на таблицах</div><div class="row"><h2>Качество и неопределённость</h2><a id="report" href="../../research/078.md">Отчёт 078</a></div>
<div class="box">
<div class="controls">
<label>Панель и режим<select id="panel"><option value="first">078 · Первичная проверка</option><option value="ensemble">078 · Общий лимит CPU</option><option value="transfer">077 · Ретроспектива</option></select></label>
<label>Соперник PulseBoost<select id="against"></select></label>
</div>
<p class="note" id="scope"></p>
<div aria-live="polite"><div class="tiles" id="summary"></div><div id="verdict"></div></div>
<h3>Разность Log Loss</h3>
<p class="note">Из потери PulseBoost вычитаем потерю соперника. Точка отмечает среднее по задачам, отрезок показывает парный t-интервал, вертикаль соответствует нулю. Выберите строку по названию метода.</p>
<div class="scroll" id="forest"></div>
<p class="note" id="intervals"></p>
<div class="split" id="impact"></div>
<details><summary>Все метрики и расход CPU</summary><div id="all" class="scroll"></div><p class="note" id="costnote"></p></details>
</div>
<div class="box">
<div class="row"><div><h3 id="tasktitle"></h3><small id="count"></small></div>
<div class="controls"><label>Сортировка<select id="sort"><option value="delta">Сначала выигрыши</option><option value="worst">Сначала проигрыши</option><option value="abs">По модулю разности</option><option value="n">По размеру задачи</option><option value="name">По названию</option></select></label>
<label>Название задачи<input id="search" type="search" placeholder="Все задачи"></label></div></div>
<div class="scroll" id="tasks" tabindex="0" aria-label="Задачи панели"></div>
<p class="note">Размер — число строк после отбора. Все оценки усреднены по трём разбиениям. Поиск меняет только видимый список. В средней потере каждый источник имеет одинаковый вес.</p>
</div>
</section>
<section id="mechanism"><div class="kicker">077 · Синтетические законы</div>
<div class="row"><h2>Где помогают разные поправки</h2><a href="../../research/077.md">Отчёт 077</a></div>
<div class="box"><p>При взаимодействии четырёх знаков (xor4) отключение произведений резко увеличивает потерю. При повёрнутой границе (rotated2) особенно важны проекции. На shifted3 лучше сработал Soft, вариант PathContrastBoost с более слабым штрафом.</p>
<p>На 56 знакомых таблицах 077 лучшая средняя потеря у варианта без истории. PulseBoost быстрее поиска на каждом шаге на 39% по CPU. Влияние отдельных изменений на этих таблицах можно посмотреть в панели «077 · Ретроспектива».</p>
<div id="laws" class="scroll"></div>
<p class="note">Ожидаемая Log Loss по истинной вероятности, восемь повторов на закон. Меньше лучше. Цвет выделяет минимум в строке среди показанных вариантов. Эти задачи не входят в оценки на реальных таблицах.</p></div>
</section>
<section id="explain"><div class="kicker">079 и 081 · Вклад признаков в логит</div>
<div class="row"><h2>Устойчивость и точность объяснений</h2><div class="links"><a href="../../research/079.md">Отчёт 079</a><a href="../../research/081.md">Отчёт 081</a></div></div>
<div class="box"><h3>079 · Общая проверка пяти методов</h3>
<p>На 20 знакомых задачах по 32 объекта. Для всех моделей использованы одни и те же четыре опоры и 32 порядка подстановки признаков. Сравниваем тройки ведущих признаков после повторного обучения и долю признаков для 90% суммы абсолютных вкладов.</p>
<div class="scroll" id="common"></div>
<p class="note">Последняя колонка показывает, как часто замена ведущей тройки меняла логит сильнее замены случайной тройки. За ничью дано полбалла. У PulseBoost для 90% вкладов требуется больше признаков, чем у LightGBM и XGBoost. Равная понятность для человека не установлена.</p>
<h3 class="subtitle">081 · Проверка по точным значениям Шепли</h3>
<p id="native"></p>
<div id="shap" class="scroll"></div><p id="shapResult"></p>
<p class="note">Средние по двум обучениям на 32 объектах retinopathy. Для каждого из четырёх опорных объектов взяты пары прямых и обратных перестановок. Раздельный расчёт выделяет часть с точным решением и оценивает остаток. Для каждой группировки эталон получен полным перебором. Шесть связанных признаков во второй игре меняются вместе, поэтому смысл вкладов меняется. Задача выбрана по аномальной ошибке в 079.</p>
</div></section>
<section id="scale"><div class="kicker">080 · Вычислительная стоимость</div>
<div class="row"><h2>Одна траектория PulsePath</h2><a href="../../research/080.md">Отчёт 080</a></div>
<div class="box"><div class="row"><h3>64 шага на синтетических данных</h3><label>Обучающих строк<select id="size"><option value="10000">10 000</option><option value="100000">100 000</option><option selected value="1000000">1 000 000</option></select></label></div>
<p>Один путь без подбора, второго пути и переобучения полного PulseBoost. Закон на 16 признаках содержит линейное направление, пороги и тройное взаимодействие из словаря модели. Эти результаты показывают стоимость на конкретном примере.</p>
<div class="scroll" id="scaleTable"></div><p class="note" id="latency"></p></div>
</section>
</main><footer><div class="row"><b>BoostPaths · Локальный отчёт</b><div class="links">
<a href="../074/BoostPaths-071-074.html">Серии 071–074</a><a href="../../research/076.md">Настройка 076</a><a href="../../research/validation078/plan.md">План 078</a><a href="../../research/validation078/sources.md">Источники</a><a href="../078/effects.csv">Данные 078</a>
</div></div><p class="note">Для просмотра достаточно этого HTML. Ссылки на исходные материалы работают в каталоге проекта.</p></footer>
<script>
'use strict';
const data=__DATA__;
const $=id=>document.getElementById(id);
const names={pulse:'PulseBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',trees:'Trees',
  sparse:'Sparse',soft:'Soft',fixed:'Через два шага',every:'На каждом шаге',add:'Только добавка',
  line:'Замена по прямой',no_history:'Без истории',no_product:'Без произведений',no_projection:'Без проекций'};
const descriptions={
 first:'Основная проверка · 22 новые для проекта таблицы, по одному экземпляру каждого метода. Два пути, общая процедура выбора их длин и весов, одинаковые числовые признаки.',
 ensemble:'Дополнительный опыт · Те же 22 таблицы. В каждом разбиении задан общий потолок CPU для принятых моделей. Усредняются логиты. Состав ансамбля зависит от измеренного времени.',
 transfer:'Ретроспектива · 56 знакомых таблиц серии 072 после исключения 28 задач настройки 076. Контроли частично взяты из архива 072. Эту панель оцениваем отдельно от новых данных 078.'
};
const formats=new Map();
function f(v,d=6){
 if(!formats.has(d))formats.set(d,new Intl.NumberFormat('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d}));
 return formats.get(d).format(v).replace('-', '−');
}
const signed=(v,d=6)=>(v>0?'+':'')+f(v,d);
const pct=v=>f(v*100,2)+'%';
const tone=v=>v< -1e-12?'gain':v>1e-12?'loss':'';
const signCell=v=>'<span class="'+tone(v)+'">'+signed(v)+'</span>';
const selected=()=>data[$('panel').value];
const vs=()=>$('against').value;
const models=()=>Object.keys(names).filter(k=>k!=='pulse'&&selected().effects[k]);
const frame=(headers,rows,highlight=-1)=>'<table><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+
 '</tr></thead><tbody>'+rows.map((r,i)=>'<tr'+(i===highlight?' class="selected"':'')+'>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const bounds=(a,b)=>'['+signed(a)+' … '+signed(b)+']';
const card=(label,number,foot)=>'<div class="tile"><small>'+label+'</small><b>'+number+'</b><small>'+foot+'</small></div>';
const legend='<div class="legend"><span class="gain">← PulseBoost</span>0<span class="loss">Соперник →</span></div>';
function plot(d,max,lo,hi){
 const x=v=>50+47*v/max;
 const left=Math.min(50,x(d));
 const style=(l,w)=>'style="left:'+l+'%;width:'+w+'%"';
 const body=lo===undefined?
   (tone(d)?'<i class="bar" '+style(left,Math.abs(50-x(d)))+'></i>':''):
   '<i class="band" '+style(x(lo),x(hi)-x(lo))+'></i><i class="dot" style="left:'+x(d)+'%"></i>';
 return '<div class="viz"><span class="plot '+tone(d)+'" aria-hidden="true">'+body+'</span></div>';
}
function changePanel(){
 const options=models(), previous=vs();
 $('against').innerHTML=options.map(m=>'<option value="'+m+'">'+names[m]+'</option>').join('');
 $('against').value=options.includes(previous)?previous:'catboost';
 $('search').value='';
 draw();
}
function draw(){
 const stage=$('panel').value,m=vs(),info=selected().effects,r=info[m],p=info.pulse,others=models();
 const series=stage==='transfer'?'077':'078';
 $('report').href='../../research/'+series+'.md';
 $('report').textContent='Отчёт '+series;
 $('scope').textContent=descriptions[stage];
 const ties=r.tasks-r.wins-r.losses;
 $('summary').innerHTML=card('PulseBoost',f(p.logloss),'Средняя Log Loss')+
  card(names[m],f(r.logloss),'Средняя Log Loss')+
  card('Средняя разность',signed(r.delta),'Интервал '+pct(r.level))+
  card('Победы PulseBoost',r.wins+' / '+r.tasks,'Поражения '+r.losses+(ties?' · Ничьи '+ties:''));
 const test=r.low<=0&&r.high>=0?'Интервал включает ноль. Направление различия не установлено.':
   (r.high<0?'Интервал целиком ниже нуля, в пользу PulseBoost.':'Интервал целиком выше нуля, в пользу соперника.');
 const change=r.delta<0?'ниже':'выше';
 $('verdict').textContent='Потеря PulseBoost '+change+' на '+pct(Math.abs(r.reduction))+'. '+test+
    (stage==='first'?'':' Сравнение описательное.');
 const impact=(title,key)=>{
   const task=selected().tasks[key],d=task.m.pulse[0]-task.m[m][0];
   return '<div><small>'+title+'</small><b>'+key+signCell(d)+'</b>'+
     'Средняя Δ без этой задачи '+signed((r.tasks*r.delta-d)/(r.tasks-1))+'</div>';
 };
 $('impact').innerHTML=impact('Лучший результат относительно соперника',r.best)+
   impact('Худший результат относительно соперника',r.worst);
 const max=Math.max(...others.flatMap(k=>[Math.abs(info[k].low),Math.abs(info[k].high)]));
 $('forest').innerHTML=frame(['Соперник','Средняя Δ',legend,'Границы интервала','Победы'],others.map(k=>{
    const z=info[k];
    return ['<button type="button" aria-pressed="'+(k===m)+'" data-pick="'+k+'">'+names[k]+'</button>',
      signCell(z.delta),plot(z.delta,max,z.low,z.high),bounds(z.low,z.high),z.wins+' / '+z.tasks];
 }),others.indexOf(m));
 $('intervals').textContent='Для трёх библиотек уровень 98,33% с поправкой Бонферрони, для '+
   (stage==='transfer'?'девяти других вариантов 99,44%.':'контроля Trees 95%.')+
   ' Для выбранной пары при удалении одной задачи средняя Δ лежит в пределах '+bounds(r.loo_low,r.loo_high)+'.';
 const ensemble=stage==='ensemble';
 const head=['Метод','Log Loss ↓','AUC ↑','Brier ↓','CPU, с'];
 if(ensemble)head.push('Принято','Исключено, с','Итого CPU, с');
 $('all').innerHTML=frame(head,['pulse',...others].map(k=>{
   const z=info[k],cells=[names[k],f(z.logloss),f(z.auc,5),f(z.brier),f(z.cpu,3)];
   if(ensemble){
     const c=data.cost.find(v=>v.model===k);
     cells.push(f(c.members,2),f(c.excluded_cpu,3),f(c.total_cpu,3));
   }
   return cells;
 }),0);
 $('costnote').textContent=ensemble?'Средний потолок '+f(data.cost[0].limit,3)+' с CPU. Стоимость последней отброшенной попытки включена только в итог. У CatBoost принят ровно один экземпляр на каждом разбиении.':
  'CPU на одну подгонку с внутренним подбором, без загрузки данных, прогрева и прогноза.'+
   (stage==='transfer'?' Время измерялось в разных запусках на одной машине.':' По средней AUC лидирует CatBoost. AUC оценивает порядок объектов, Log Loss зависит от значений вероятностей.');
 drawTasks();
}
function drawTasks(){
 const m=vs(), rows=Object.entries(selected().tasks).map(([name,t])=>{
   const a=t.m.pulse[0], b=t.m[m][0];
   return {name,n:t.n,a,b,d:a-b};
 });
 const order={delta:(a,b)=>a.d-b.d,worst:(a,b)=>b.d-a.d,abs:(a,b)=>Math.abs(b.d)-Math.abs(a.d),
   n:(a,b)=>b.n-a.n,name:(a,b)=>a.name.localeCompare(b.name,'en')};
 const shown=rows.filter(q=>q.name.toLowerCase().includes($('search').value.trim().toLowerCase())).sort(order[$('sort').value]);
 const max=Math.max(...rows.map(q=>Math.abs(q.d)));
 $('tasktitle').textContent='По задачам · PulseBoost и '+names[m];
 $('count').textContent='Показано '+shown.length+' из '+rows.length+' · Log Loss';
 $('tasks').innerHTML=shown.length?frame(['Задача','Строк','PulseBoost',names[m],'Δ',legend],
  shown.map(q=>[q.name,f(q.n,0),f(q.a),f(q.b),signCell(q.d),plot(q.d,max)])):'Совпадений нет. Очистите поиск.';
 $('tasks').scrollTop=0;
}
function explain(){
 const methods=['pulse','trees','no_product','no_projection','no_history','soft'];
 $('laws').innerHTML=frame(['Закон',...methods.map(m=>names[m])],data.laws.map(r=>{
   const best=Math.min(...methods.map(m=>r[m]));
   return [r.law,...methods.map(m=>r[m]===best?'<b class="gain">'+f(r[m],5)+'</b>':f(r[m],5))];
 }));
 $('common').innerHTML=frame(['Метод','Доля для 90% ↓','Совпадение топ-3 ↑','После замены топ-3 ↑'],
   data.common.map(r=>[names[r.model],pct(r.fraction90),pct(r.top3),pct(r.mask_win)]),0);
 $('native').textContent='На retinopathy сумма встроенных вкладов в 079 совпала с разностью логитов объекта и фона. При этом относительное L1-расхождение отдельных вкладов с точными значениями Шепли составило '+
   data.native.map(r=>pct(r.native_error)).join(' и ')+'. В 081 измерили ошибку другого способа расчёта на тех же двух моделях.';
 $('shap').innerHTML=frame(['Игра','Расчёт','Пар на опору','Ошибка L1 ↓','Совпадение топ-3 ↑','CPU, с'],
   data.shap.map(r=>[r.game==='exact'?'17 признаков':'12 групп',
     r.approach==='direct'?'Прямой':r.pairs?'Раздельный':'Раздельный, перебор',
     r.pairs||'Все коалиции',r.relative_l1<1e-14?'&lt; 10⁻¹² %':pct(r.relative_l1),pct(r.top3),f(r.cpu,3)]));
 const full=data.shap.find(r=>r.game==='exact'&&r.pairs===64&&r.approach==='split');
 const direct=data.shap.find(r=>r.game==='exact'&&r.pairs===64&&r.approach==='direct');
 $('shapResult').textContent='Для 17 признаков при 64 парах раздельный расчёт дал ошибку '+
   pct(full.relative_l1)+' против '+pct(direct.relative_l1)+' при прямом расчёте. Затраты CPU уменьшились на '+
   pct(1-full.cpu/direct.cpu)+'.';
}
function scale(){
 const rows=data.scale.filter(r=>r.n_train===Number($('size').value));
 const pulse=rows.find(r=>r.method==='pulse'), cat=rows.find(r=>r.method==='catboost');
 $('scaleTable').innerHTML=frame(['Путь','CPU обучения, с','Прошло, с','Пик RSS, МиБ','Прогноз, мс','Log Loss'],
   rows.map(r=>[r.method==='pulse'?'PulsePath':names[r.method],f(r.cpu,3),f(r.wall,3),f(r.fit_peak_mib,1),
   f(1000*r.predict_wall,1),f(r.logloss)]),rows.indexOf(pulse));
 $('latency').textContent='Прогноз на 100 тысяч строк у PulsePath занял в '+f(pulse.predict_wall/cat.predict_wall,1)+
   ' раза больше времени, чем у CatBoost. По трём повторам показаны медианы затрат и средняя ожидаемая Log Loss. Пик памяти процесса измерен до конца обучения.';
}
$('panel').onchange=changePanel;
$('against').onchange=draw;
$('sort').onchange=drawTasks;
$('search').oninput=drawTasks;
$('size').onchange=scale;
$('forest').onclick=e=>{
 const m=e.target.dataset.pick;
 if(m){$('against').value=m;draw();$('forest').querySelector('[data-pick="'+m+'"]').focus({preventScroll:true});}
};
changePanel();explain();scale();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Write the offline report")
    mode.add_argument("--check", action="store_true", help="Rebuild in memory and verify saved bytes")
    args = parser.parse_args()
    html = render()
    if args.build:
        OUTPUT.write_bytes(html)
        print(f"Built {OUTPUT.name} ({len(html)} bytes)")
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != html:
        parser.error("Missing or outdated PulseBoost.html. Run --build.")
    else:
        print("PulseBoost.html matches the source tables.")


if __name__ == "__main__":
    main()
