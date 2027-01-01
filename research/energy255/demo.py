"""Generate the offline, source-level comparison for experiment 255."""

import csv
import json
import math
from pathlib import Path
import re


OUT = Path(__file__).resolve().parents[2] / "results/255"
METRICS = "loss auc brier mass90 fixed10 free10 fields trees cpu".split()
RULES = ("mean", "first", "best", "cpu", "cpu_best")
DESIGN = {
    **dict.fromkeys(("energy", "catboost", "lightgbm", "xgboost"), RULES),
    "subspace": RULES[:3],
    **dict.fromkeys(("axis", "dense", "fee", "fresh"), ("first",)),
}


def _read():
    panel = {}
    with (OUT / "by_task.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            task, method, rule = (row[k] for k in ("task", "method", "rule"))
            if not re.fullmatch("[a-z][a-z0-9_-]*", task) or rule not in DESIGN.get(method, ()):
                raise ValueError(f"Unexpected result key {(task, method, rule)}")
            entries = panel.setdefault(task, {}).setdefault(method, {})
            values = {k: float(row[k]) for k in METRICS}
            if rule in entries or not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError(f"Invalid or duplicate result {(task, method, rule)}")
            entries[rule] = values
    expected = {(m, r) for m in DESIGN for r in DESIGN[m]}
    if len(panel) != 18 or any({(m, r) for m in rows for r in rows[m]} != expected
                               for rows in panel.values()):
        raise ValueError("Incomplete task comparison")
    return panel


def render() -> str:
    data = json.dumps(_read(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("__PANEL__", data.replace("<", r"\u003c"))


PAGE = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EnergyBoost · Эксперимент 255</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e3d;--muted:#516877;--teal:#007769;--rust:#ae4924;--line:#d6e0e0;--paper:#f3f6f5}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.48 "Segoe UI",Arial,sans-serif;
 font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:auto;padding:28px 32px}
header,.top,.head,.between{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{border-bottom:1px solid #bdcdcd;padding-bottom:15px;font-size:13px;font-weight:600;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;font-size:16px;letter-spacing:-.3px}
.brand span{color:var(--muted);font-weight:400;border-left:1px solid #bdcdcd;padding-left:10px}
svg{vertical-align:middle}
h1,h2,p{margin:0}
.top{padding:27px 0 24px;align-items:flex-end;flex-wrap:wrap}
h1{font-size:clamp(38px,5vw,58px);letter-spacing:-.055em;line-height:1.04}
.lead{font-size:16px;margin-top:12px;max-width:740px}
a{color:var(--teal);font-weight:600;text-underline-offset:4px}
.grid{display:grid;grid-template-columns:minmax(0,1.98fr) minmax(325px,1fr);gap:18px;align-items:start}
section{padding:23px;background:white;border-radius:16px;border:1px solid var(--line);min-width:0}
h2{font-size:21px;letter-spacing:-.6px;line-height:1.2}
.kicker{color:var(--teal);font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:700;margin-bottom:7px}
.controls{display:grid;grid-template-columns:1fr 1.22fr 1fr;gap:10px;margin:17px 0}
label,small,.notes,footer{font-size:13px;color:var(--muted)}
label{display:block;font-weight:600;min-width:0}
select,button{font:inherit;color:var(--ink);background:white;cursor:pointer}
select{display:block;width:100%;margin-top:5px;border:1px solid #b8caca;padding:9px 5px;
 border-radius:7px;font-size:14px;font-weight:500}
button{font-size:13px;border:1px solid var(--line);border-radius:7px;padding:6px 10px}
:focus-visible{outline:3px solid #2e7fb0;outline-offset:3px}
button:hover,select:hover{background:#edf5f4}
.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;padding:15px 16px;
 background:#edf4f3;border-radius:10px;margin-bottom:12px}
.summary b{display:block;font-size:clamp(17px,1.7vw,22px);letter-spacing:-.6px}
.summary small{display:block;font-size:12px}
.good{color:var(--teal)}.bad{color:var(--rust)}
.legend{font-size:12px;display:flex;gap:8px 18px;flex-wrap:wrap;margin:15px 0 6px}
.legend b:before{content:"";display:inline-block;width:9px;height:9px;border-radius:50%;
 background:currentColor;margin-right:6px}
.chart{width:100%;border-spacing:0;border-collapse:collapse;font-size:13px;table-layout:fixed}
.chart th,.chart td{text-align:right;font-weight:400;height:30px;padding:0 3px;border-bottom:1px solid #edf1f1}
.chart th:first-child{text-align:left;padding-left:0}
.chart thead th{color:var(--muted);font-size:12px;border-color:var(--line)}
.chart thead th:nth-child(2){text-align:center}
.chart tbody tr:hover{background:#f1f7f6}
.chart td:last-child{font-weight:600;padding-right:0}
.chart .plot{position:relative;padding:0}
.plot:before{content:"";position:absolute;left:50%;top:0;bottom:0;background:#b9c9c8;width:1px}
.bar{position:absolute;height:8px;top:calc(50% - 4px);border-radius:3px;background:currentColor}
.task{width:111px}.score{width:84px}.diff{width:98px}
.notes{margin-top:13px}
aside{display:grid;gap:18px;min-width:0}
.methods{margin:15px 0}
.overview{display:grid;grid-template-columns:1fr 78px 67px;align-items:center;text-align:right;gap:4px;
 width:100%;padding:8px 6px;border:0;border-radius:5px;font-size:14px}
.overview span:first-child{text-align:left}
.overview small{line-height:1.2;font-size:12px}
.overview.main{background:#e5f3ef;color:#006054;font-weight:700}
.overview[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--teal)}
.overview:not(button){cursor:default}
.control{border-top:1px solid var(--line);margin-top:4px;border-radius:0}
#how{background:#142f40;border-color:#142f40;color:white;scroll-margin:20px}
#how .kicker{color:#8cdcca}
#how .notes,#how label{color:#c1d5df}
#how .between{margin-top:17px}
output{color:white;font-weight:600}
input{display:block;width:100%;accent-color:#66cfb9;margin:6px 0 0;cursor:pointer}
.meter{background:#3d5665;border-radius:4px;height:9px;margin:6px 0 0;overflow:hidden}
.meter i{height:100%;display:block;background:#7de0c9}
#freshBar{background:#c9dbe5}
.rule{border-top:1px solid #476272;margin-top:19px;padding-top:1px;font-size:14px}
footer{padding:20px 2px 6px;max-width:980px}
@media(max-width:980px){
 main{padding:20px}.grid{grid-template-columns:100%}aside{grid-template-columns:1fr 1fr}
 .top{align-items:flex-start;flex-direction:column}.summary b{font-size:21px}
}
@media(max-width:680px){
 main{padding:14px 10px}section{padding:16px 12px}.top{padding:20px 3px}
 aside{grid-template-columns:100%}.controls,.summary{grid-template-columns:repeat(2,minmax(0,1fr))}
 .controls label:nth-child(2){grid-column:span 2;grid-row:1}
 .legend{display:grid;gap:3px}.score,.chart .raw{display:none}.task{width:98px}.diff{width:85px}
 .chart,.chart thead th{font-size:12px}.summary b{font-size:19px}
 .head{align-items:flex-start;flex-wrap:wrap}.brand{font-size:14px}
}
</style>
<main>
<header>
 <div class="brand">
 <svg width="26" height="24" viewBox="0 0 26 24" aria-hidden="true">
 <path d="M2 12H10V4H23M10 12V20H23M10 12H19" fill="none" stroke="#007769" stroke-width="2.6"/>
 <circle cx="23" cy="4" r="3" fill="#007769"/><circle cx="23" cy="20" r="3" fill="#007769"/>
 </svg>BoostPaths <span>Эксперимент 255</span></div>
 <div>TabArena · 18 задач · 3 фолда на задачу</div>
</header>
<div class="top">
 <div><h1>EnergyBoost</h1>
 <p class="lead">Модель выбирает один порог на весь уровень дерева. Чем больше поле уже меняло
 прогноз, тем меньше штраф за его повторное использование.</p></div>
 <a href="#how">Как работает штраф ↓</a>
</div>
<div class="grid">
<section>
 <div class="head"><div><div class="kicker">Сравнение по задачам</div><h2 id="title"></h2></div>
 <button type="button" id="sort">По алфавиту</button></div>
 <div class="controls">
  <label>Соперник<select id="rival"></select></label>
  <label>Настройки<select id="rule">
    <option value="mean">Среднее шести</option><option value="first">Первая</option>
    <option value="best">Лучшая из шести</option><option value="cpu">Среднее в лимите CPU</option>
    <option value="cpu_best">Лучшая в лимите CPU</option>
  </select></label>
  <label>Метрика<select id="metric"></select></label>
 </div>
 <div class="summary" id="summary" aria-live="polite"></div>
 <p class="notes" id="hint"></p>
 <div class="legend"><b class="good">Лучше EnergyBoost</b><b class="bad" id="other"></b></div>
 <table class="chart" aria-labelledby="title">
  <colgroup><col class="task"><col><col class="score"><col class="score"><col class="diff"></colgroup>
  <thead><tr><th>Задача</th><th>0</th><th class="raw">EnergyBoost</th>
  <th class="raw" id="competitor"></th><th id="difference"></th></tr></thead>
  <tbody id="rows"></tbody>
 </table>
 <p id="context" class="notes"></p>
</section>
<aside>
 <section>
  <div class="kicker">Основное сравнение</div><h2>Средняя Log Loss</h2>
  <p class="notes">У каждого метода усредняем логиты шести настроек. Выберите строку, чтобы увидеть разности на графике.</p>
  <div id="bench" class="methods"></div>
  <p class="notes">Победы засчитаны EnergyBoost. Вариант без штрафа использует те же случайные наборы полей. Меньшая потеря лучше.</p>
 </section>
 <section id="how">
  <div class="kicker">Пример · 20 полей</div><h2>Что меняет история поля</h2>
  <p class="notes">Все столбцы одного поля делят общую историю E. Она растёт с каждым выбранным
  разбиением на сумму взвешенных квадратов скачков логита до применения темпа обучения.</p>
  <label><span class="between">Сила сигнала √Q <output id="sig"></output></span>
   <input type="range" id="signal" min="0.05" max="3" step="0.05" value="0.9"></label>
  <label><span class="between">Накопленная величина E <output id="past"></output></span>
   <input type="range" id="history" min="0" max="25" step="0.25" value="4"></label>
  <div class="rule">
   <p class="notes">Доля исходного скачка после штрафа</p>
   <div class="between">Первое применение <output id="fresh"></output></div>
   <div class="meter"><i id="freshBar"></i></div>
   <div class="between">С учётом истории <output id="kept"></output></div>
   <div class="meter"><i id="keptBar"></i></div>
  </div>
  <p class="notes">Здесь Q — выигрыш до группового штрафа. Для первого применения
  √Q должен превышать порог около 0,979. При E &gt; 0 может пройти и более слабый сигнал.
  Это расчёт для одного кандидата. За уровень конкурируют несколько порогов.</p>
 </section>
</aside>
</div>
<footer>Новые разбиения знакомых данных из эксперимента 252. У каждого источника один голос.
На графике показаны средние по трём фолдам. Общая числовая кодировка одинакова для всех методов.
Счёт побед сам по себе не устанавливает статистического превосходства. Метрики объяснений описывают
вклады Шепли в логит по исходным полям на 32 объектах каждого фолда.</footer>
</main>
<script>
"use strict";
const data=__PANEL__;
const tasks=Object.keys(data), el=id=>document.getElementById(id);
const names={energy:"EnergyBoost",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost",
 subspace:"Без штрафа",axis:"Все поля без штрафа",dense:"Все поля со штрафом",fee:"Разовая плата",fresh:"Без истории"};
const info={
 loss:["Log Loss",6,false,"Логарифмическая потеря на тесте, натуральный логарифм."],
 auc:["ROC AUC",5,true,"Вероятность верно упорядочить пару объектов разных классов с половиной веса за ничью."],
 brier:["Brier",6,false,"Средний квадрат ошибки предсказанной вероятности."],
 mass90:["Компактность",2,false,"Доля полей, покрывающих 90 % суммы абсолютных вкладов."],
 fixed10:["Стабильность",2,true,"Доля объектов, где тройка ведущих полей со знаками сохраняется при любом переносе до 10 % веса опор с сохранением базового логита."],
 free10:["Свободная база",2,true,"Та же проверка устойчивости тройки при переносе до 10 % веса опор без ограничения на базовый логит."],
 trees:["Число деревьев",1,false,"Среднее число деревьев в итоговом прогнозе на фолд."],
 cpu:["Время CPU, с",3,false,"Время поиска на фолд в секундах CPU. Включает обучение и валидацию после прогрева."]};
const rules={
 mean:"Среднее логитов всех шести настроек.",first:"Первая конфигурация с остановкой по валидации.",
 best:"Минимальная потеря на валидации из шести настроек.",
 cpu:"Среднее логитов всех попыток в общем лимите CPU.",cpu_best:"Лучшая по валидации попытка в общем лимите CPU."};
const controls={
 subspace:"Та же случайная выборка полей на каждом уровне (80 % с округлением вверх), без группового штрафа.",
 axis:"Все поля на каждом уровне, без группового штрафа.",dense:"Все поля на каждом уровне с групповым штрафом.",
 fee:"Фиксированная плата только за первое использование поля, без уменьшения скачков.",
 fresh:"При каждом применении поля его история обнуляется."};
const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const fmt=(x,n)=>x.toFixed(n).replace(".",",").replace("-","−");
const compare=(method,rule,metric)=>tasks.map(task=>{
 const a=data[task].energy[rule], b=data[task][method][rule];
 return {task,fields:a.fields,x:a[metric],y:b[metric],d:a[metric]-b[metric]};
});
const rival=el("rival"), rule=el("rule"), metric=el("metric");
let alphabetical=false;
for(const [id,[label]] of Object.entries(info)) metric.add(new Option(label,id));
function options(preferred){
 rival.replaceChildren();
 for(const [id,label] of Object.entries(names)){
   if(id!=="energy" && data[tasks[0]][id][rule.value]) rival.add(new Option(label,id));
 }
 rival.value=Array.from(rival.options).some(o=>o.value===preferred)?preferred:"catboost";
}
function overview(){
 const box=el("bench");
 box.innerHTML='<div class="overview"><small>Модель</small><small>Потеря</small><small>Победы</small></div>';
 for(const id of ["energy","catboost","lightgbm","xgboost","subspace"]){
   const pairs=compare(id,"mean","loss"), main=id==="energy";
   const row=document.createElement(main?"div":"button");
   row.className="overview"+(main?" main":id==="subspace"?" control":"");
   const wins=main?"—":pairs.filter(r=>r.d < -1e-12).length+" / "+tasks.length;
   row.innerHTML='<span>'+names[id]+'</span><span>'+fmt(avg(pairs.map(r=>r.y)),6)+'</span><span>'+wins+'</span>';
   if(!main){
     row.setAttribute("aria-pressed",id===rival.value && rule.value==="mean" && metric.value==="loss");
     row.onclick=()=>{rule.value="mean";metric.value="loss";options(id);draw();
       el("title").scrollIntoView({block:"nearest"});};
   }
   box.append(row);
 }
}
function draw(){
 const id=rival.value,key=metric.value,[label,n,up,desc]=info[key],name=names[id];
 const pairs=compare(id,rule.value,key);
 const pct=["mass90","fixed10","free10"].includes(key);
 const val=x=>fmt(x*(pct?100:1),n)+(pct?" %":"");
 const delta=x=>{
   if(Math.abs(x)<=1e-12) return "0";
   const v=Math.abs(x)*(pct?100:1);
   return (x>0?"+":"−")+(v<10**(-n)?v.toExponential(1).replace(".",","):fmt(v,n));
 };
 const side=d=>Math.abs(d)<=1e-12?"":(d>0)===up?"good":"bad";
 const wins=pairs.filter(r=>side(r.d)==="good").length;
 const diff=avg(pairs.map(r=>r.d)),unit=pct?", п. п.":"";
 const stats=[["EnergyBoost",val(avg(pairs.map(r=>r.x)))],[name,val(avg(pairs.map(r=>r.y)))],
   ["Разность"+unit,delta(diff),side(diff)],["Победы EnergyBoost",wins+" из "+pairs.length]];
 el("summary").innerHTML=stats.map(([a,b,c])=>'<div><small>'+a+'</small><b class="'+(c||"")+'">'+b+'</b></div>').join("");
 el("title").textContent=label+" · "+(up?"чем больше, тем лучше":"чем меньше, тем лучше");
 el("hint").textContent=desc+" Разность равна значению EnergyBoost минус значение соперника.";
 el("other").textContent="Лучше "+name;
 el("competitor").textContent=controls[id]?"Контроль":name;
 el("difference").textContent="Δ"+unit;
 el("sort").textContent=alphabetical?"По разности":"По алфавиту";
 if(!alphabetical) pairs.sort((a,b)=>a.d-b.d);
 const scale=Math.max(1e-12,...pairs.map(r=>Math.abs(r.d)));
 el("rows").innerHTML=pairs.map(({task,fields,x,y,d})=>{
   const cls=side(d),w=cls?Math.max(.5,49*Math.abs(d)/scale):0;
   const tooltip=task+" · "+fields+" полей · EnergyBoost "+val(x)+" · "+name+" "+val(y);
   return '<tr title="'+tooltip+'"><th scope="row">'+task+'</th><td class="plot">'+
    '<i class="bar '+cls+'" style="width:'+w+'%;'+(d<0?"right":"left")+':50%"></i></td>'+
    '<td class="raw">'+val(x)+'</td><td class="raw">'+val(y)+'</td><td class="'+cls+'">'+delta(d)+'</td></tr>';
 }).join("");
 el("context").textContent=rules[rule.value]+" "+(controls[id]||"")+
   (rule.value.startsWith("cpu")?" Лимит на каждом фолде равен максимальному времени первых двух попыток среди четырёх основных методов.":"")+
   " Каждая шкала симметрична относительно нуля и подстроена под наибольшую разность.";
 overview();
}
function mechanism(){
 const a=Number(el("signal").value),e=Number(el("history").value),tau=.4*Math.sqrt(2*Math.log(20));
 const fresh=Math.max(0,a-tau);
 let lo=fresh,hi=a;
 for(let i=0;i<48;i++){
   const r=(lo+hi)/2;
   if(r+tau*r/Math.sqrt(e+r*r)<a) lo=r; else hi=r;
 }
 el("sig").textContent=fmt(a,2);
 el("past").textContent=fmt(e,2);
 for(const [id,value] of [["fresh",fresh],["kept",e===0?fresh:lo]]){
   const pct=100*value/a;
   el(id).textContent=fmt(pct,1)+" %";
   el(id+"Bar").style.width=pct+"%";
 }
}
rule.onchange=()=>{options(rival.value);draw();};
rival.onchange=metric.onchange=draw;
el("sort").onclick=()=>{alphabetical=!alphabetical;draw();};
el("signal").oninput=el("history").oninput=mechanism;
options("catboost");draw();mechanism();
</script>
</html>
"""

if __name__ == "__main__":
    (OUT / "Review.html").write_text(render(), encoding="utf-8", newline="\n")
