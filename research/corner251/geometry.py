"""An offline, editable CornerVote example. Only synthetic log losses enter the page."""
import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/251/Transfer.html"


ENGINE = r"""
"use strict";
const examples={
  trio:{
    y:[0,0,0,0,0,0,1,1],
    loss:[[1.70,.92,.53],[.20,1.63,1.75],[1.15,.32,1.62],[.95,1.45,.35],
          [.60,.75,2],[.80,1.05,1.43],[1.4,.48,2.28],[.4,1.56,.28]],
    phi:[[10,9,7],[-5,-4,-3],[1,1,1],[0,6,-3]],u:.46
  },
  sharp:{
    y:[0,0,1,1],loss:[[2,1],[2,3],[2,2.5],[2,2.5]],
    phi:[[10,9],[-5,-4],[1,1],[0,6]],u:.75
  }
};
const sum=xs=>xs.reduce((s,x)=>s+x,0);
const dot=(a,b)=>sum(a.map((x,j)=>x*b[j]));
const best=a=>a.indexOf(Math.min(...a));
const logloss=f=>Math.max(0,f)+Math.log1p(Math.exp(-Math.abs(f)));
const amplitude=(n,d)=>Math.min(d,Math.sqrt(3*n*d/(d+1)));
function envelope(avg,slope,scale=1){
  // Intersection of half intervals. Identical functions go to the earlier index.
  const parts=[];
  for(let j=0;j<avg.length;j++){
    let lo=0,hi=1;
    for(let k=0;k<avg.length;k++){
      if(j===k)continue;
      const offset=avg[k]-avg[j],d=slope[j]-slope[k];
      if(d>0)hi=Math.min(hi,offset/d/scale);
      else if(d<0)lo=Math.max(lo,offset/d/scale);
      else if(offset<0||offset===0&&k<j)hi=0;
    }
    if(hi>lo)parts.push({j,lo,hi,width:hi-lo});
  }
  return parts.sort((a,b)=>a.lo-b.lo);
}
function integrate(loss,y){
  const n=loss.length,k=loss[0].length;
  const counts=[0,1].map(c=>y.filter(t=>t===c).length);
  // Keep the table's hundredths integral through comparisons of coincident lines.
  const unit=loss.every(r=>r.every(x=>Math.round(x*100)/100===x))?100:1;
  const data=unit===100?loss.map(r=>r.map(x=>Math.round(x*100))):loss;
  const total=rows=>data[0].map((_,j)=>sum(rows.map(r=>r[j])));
  const intercept=total(data);
  const avg=intercept.map(t=>t/(unit*n));
  const byClass=counts.map((_,c)=>total(data.filter((r,i)=>y[i]===c)));
  const capacity=counts.map(d=>amplitude(n,d));
  const factor=y.map(c=>capacity[c]/counts[c]);
  const tilt=data.map((r,i)=>r.map((v,j)=>counts[y[i]]*v-byClass[y[i]][j]));
  const slopes=tilt.map((r,i)=>r.map(v=>factor[i]*v/(unit*n)));
  const weights=Array(k).fill(0);
  let bound=0,switches=0,identity=0;
  const intervals=slopes.map((slope,i)=>{
    const parts=envelope(intercept,tilt[i],factor[i]);
    if(Math.abs(sum(parts.map(p=>p.width))-1)>1e-10)throw Error("Неполное разбиение");
    for(let h=0;h<parts.length;h++){
      const segment=parts[h];
      weights[segment.j]+=segment.width/n;
      if(h){
        const t=segment.lo,gap=slope[parts[h-1].j]-slope[segment.j];
        identity+=t*(1-t)*gap/n;
        bound+=gap/(4*n);
        switches++;
      }
    }
    return parts;
  });
  const min=Math.min(...avg);
  const expected=dot(weights,avg);
  const regret=dot(weights,avg.map(x=>x-min));
  // The margin (1-2y)*f is the inverse softplus of the positive log loss.
  const logits=loss.map((r,i)=>r.map(x=>(1-2*y[i])*Math.log(Math.expm1(x))));
  const mixture=sum(logits.map((f,i)=>logloss((1-2*y[i])*dot(weights,f))))/n;
  if(Math.abs(identity-regret)>1e-10||regret>bound+1e-10||mixture>expected+1e-10)
    throw Error("Нарушена граница");
  return {avg,counts,capacity,intercept,tilt,factor,slopes,intervals,weights,min,expected,regret,mixture,
          bound,identity,switches,logits};
}
function at(v,y,i,u){
  const c=y[i],d=v.counts[c],mass=u*v.capacity[c];
  const rows=y.map((t,r)=>t!==c?1:1-mass/d+(r===i?mass:0));
  const values=v.avg.map((a,j)=>a+u*v.slopes[i][j]);
  const winner=best(v.intercept.map((a,j)=>a+u*v.factor[i]*v.tilt[i][j]));
  return {rows,values,mass,winner};
}
// A distribution of u can approach an interval endpoint from either side.
// At mean 1/2 the optimum of each row is on a chord through at most two endpoints.
function lower(v,coef){
  const rows=v.intervals.map(parts=>{
    const ends=parts.flatMap(s=>[[s.lo,coef[s.j]],[s.hi,coef[s.j]]]);
    let minimum=Infinity;
    for(const [a,x] of ends){
      if(a===.5)minimum=Math.min(minimum,x);
      for(const [b,z] of ends){
        if(a<.5&&b>.5)minimum=Math.min(minimum,x+(z-x)*(.5-a)/(b-a));
      }
    }
    return minimum;
  });
  return sum(rows)/rows.length;
}
function stability(v,phi){
  const means=phi.map(row=>dot(v.weights,row));
  const ids=means.map((_,i)=>i).sort((a,b)=>Math.abs(means[b])-Math.abs(means[a])||a-b);
  const checks=[];
  for(const a of ids.slice(0,3))for(const b of ids.slice(3))for(const sign of [-1,1]){
    const contrast=phi[a].map((x,j)=>Math.sign(means[a])*x-sign*phi[b][j]);
    const nominal=dot(v.weights,contrast),worst=lower(v,contrast);
    const radius=nominal<=0?0:worst>0?Infinity:nominal/(nominal-worst);
    checks.push({a,b,sign,nominal,worst,radius});
  }
  const radius=Math.min(...checks.map(t=>t.radius));
  return {means,ids,checks,radius};
}
"""

PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CornerVote · Из чего складывается вес модели</title>
<style>
:root{color-scheme:light;--text:#142f3e;--muted:#4b6470;--stroke:#d7e2e5;--teal:#006d67;--amber:#a94610;--violet:#6546a7;--paper:#f2f6f7}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:var(--paper);font:14px/1.48 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
nav,main{max-width:1218px;margin:auto;padding-inline:clamp(12px,3vw,34px)}
header{background:#102e40;color:white}
nav,.line,.brand,.intro,.modes,.legend,.total,.head,.slider,.tools,.links,.rankrow,.meter{display:flex;align-items:center}
nav,.line,.intro,.total,.head,.slider,.tools,.rankrow{justify-content:space-between}
nav{min-height:51px;gap:12px}
.brand{font-size:17px;font-weight:650;letter-spacing:-.3px;gap:10px}
nav a{font-size:13px;color:#dcf4f4;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(27px,3.2vw,38px);font-weight:655;letter-spacing:-.045em;line-height:1.13}
h2{font-size:19px;font-weight:650;letter-spacing:-.025em;line-height:1.25}
h3{font-size:15px}
p,small,summary span{color:var(--muted)}
.intro{gap:16px;margin:21px 0 15px}
.intro p{max-width:750px;margin-top:8px;font-size:15px}
button,input,summary{font:inherit;color:inherit}
button,summary,input[type=range]{cursor:pointer}
button{border:1px solid #bfd0d5;background:#fff;border-radius:8px;padding:7px 11px;font-size:13px;font-weight:600;line-height:1.3}
button:hover{border-color:var(--text);background:#f1f7fa}
:focus-visible{outline:3px solid #67a8f4;outline-offset:2px}
.modes{border:1px solid #c9d6dd;background:white;border-radius:12px;padding:4px;flex-shrink:0}
.modes button{border:0;white-space:nowrap;line-height:1.6}
.modes button[aria-pressed=true]{color:white;background:#14364b}
.top,.duo{display:grid;grid-template-columns:380px minmax(0,1fr);gap:14px}
.box{background:white;border:1px solid var(--stroke);border-radius:16px;box-shadow:0 2px 3px #15344504;min-width:0;padding:17px 19px}
input[type=range]{accent-color:var(--teal);height:22px;min-width:40px}
small{font-size:12px;line-height:1.4}
.head{gap:10px;flex-wrap:wrap}
.head b,.kicker{color:#2e6478;font-size:11.5px;text-transform:uppercase;letter-spacing:.08em;font-weight:650}
.head .reset{border:none;background:none;text-decoration:underline;text-underline-offset:3px;padding:2px;font-weight:500;font-size:13px}
.table p{font-size:13px;margin:5px 0 7px}
table{width:100%;border-spacing:0;border-collapse:collapse;font-size:13px;text-align:center}
td,th{padding:3px 4px;white-space:nowrap}
thead{color:var(--muted)}
thead th{font-weight:570}
tbody tr{border-top:1px solid #e8edef}
tbody td{position:relative}
tbody tr.selected{background:#e2f5ef}
tbody tr.next{border-top:2px solid #b0c6ce}
td input{max-width:68px;width:100%;min-width:0;padding:4px 3px 4px 5px;text-align:center;
  border:1px solid #d5e0e5;border-radius:6px;background:#fff;font-size:13px;appearance:textfield;-moz-appearance:textfield}
td input::-webkit-outer-spin-button,td input::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}
td input:invalid{border-color:#b3440b}
td input:hover{border-color:#7cabb7}
tbody th button{border:1px solid #bfd0d5;border-radius:7px;color:var(--text);font-size:12px;padding:4px 6px;min-width:29px}
tr.selected button{background:var(--teal);border-color:var(--teal);color:white}
td.mass{width:55px;min-width:51px}
td.mass b{position:relative;color:#125f58;font-weight:600}
td.mass:after{content:"";background:#50aa9b;height:3px;width:var(--size);max-width:90%;position:absolute;bottom:2px;left:4px;border-radius:2px}
tfoot{font-weight:650;border-top:1px solid #b6c8cf}
tfoot td,tfoot th{padding-top:6px}
#balance{font-size:12.5px;color:var(--muted);margin-top:7px}
.slots{min-width:0}
.chip{display:inline-block;font-size:12px;padding:3px 8px;background:#edf3f5;border-radius:7px;line-height:1.5;color:#465965;font-weight:600}
.slider{gap:15px;margin-top:12px}
.slider label{font-weight:600}
.slider input{width:100%;flex:1}
output{font-size:17px;min-width:42px;text-align:right;font-weight:650;color:var(--teal)}
#how{font-size:13px;margin:3px 0 8px}
.legend{gap:8px;flex-wrap:wrap}
.legend span{font-size:13px;padding:4px 9px;border-radius:7px;background:#f2f5f7;line-height:1.1}
.legend .winning{color:white;background:var(--ink);font-weight:600}
#plot{display:block;width:100%;height:198px;touch-action:pan-y;cursor:crosshair;margin-top:5px}
.strip{display:flex;margin-top:7px;min-height:25px;border-radius:7px;overflow:hidden}
.strip button,.stack i{display:flex;align-items:center;justify-content:center;min-width:0;overflow:hidden;border:0;border-radius:0;color:white;background:var(--ink);padding:0;box-shadow:1px 0 0 #fff inset}
.strip button:first-child,.stack i:first-child{box-shadow:none}
.strip button:hover{opacity:.87}
.strip button:focus-visible{outline:3px solid #85d9ff;outline-offset:-3px}
#spans{font-size:13px;margin-top:8px;line-height:1.55}
.duo{margin-top:14px}
.stack{display:flex;overflow:hidden;height:10px;border-radius:4px}
.mini{display:grid;grid-template-columns:24px minmax(0,1fr);align-items:center;margin:5px 0;text-align:center;color:#597080;font-size:12px}
.mini.picked{font-weight:650;color:var(--teal)}
#mini{margin:11px 0}
#votes{display:flex;gap:8px}
#votes>div{flex:1;background:#f2f6f7;border-radius:8px;padding:7px 10px}
#votes strong{font-size:21px;font-weight:650;line-height:1.24;display:block}
#votes b{font-size:13px}
.focus p{margin:9px 0 0;font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0}
.metric{padding:11px 12px;border-radius:10px;background:#f1f5f7}
.metric:last-child{background:#e9f5f2}
.metric small{font-size:13px}
.metric strong{display:block;font-size:24px;font-weight:650;line-height:1.4;letter-spacing:-.04em}
#ineq{font-size:16px;font-weight:620;letter-spacing:-.025em}
#comment{font-size:13px;margin:8px 0}
.meter{height:8px;background:#d9e7ea;margin:9px 0;border-radius:6px;overflow:hidden}
.meter i{background:var(--teal);height:100%;width:0}
details{margin-top:14px}
summary{font-size:16px;font-weight:620}
summary span{font-weight:400;font-size:13px}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:12px}
.notes p+p{margin-top:8px}
.notes strong{color:var(--text)}
#rank th:first-child{text-align:left}
#rank td,#rank th{padding:5px}
#rank td:last-child{font-weight:650;background:#eff5f5}
#rankmsg{margin-top:10px}
footer{padding:16px 2px 22px;color:var(--muted);font-size:13px}
@media(max-width:980px){
.top,.duo{grid-template-columns:330px minmax(0,1fr)}
.box{padding:14px}
.intro{align-items:flex-start;flex-direction:column;gap:10px}
.modes button{font-size:12px}
.metrics{gap:5px}
.metric{padding:10px 8px}
.metric strong{font-size:20px}
#votes strong{font-size:18px}
}
@media(max-width:760px){
.top,.duo,.notes{grid-template-columns:minmax(0,1fr)}
.intro{margin:17px 0 12px}
.intro p{font-size:14px}
#plot{height:210px}
.notes{gap:12px}
.metrics{margin:12px 0}
.metric small{font-size:12px}
.mini{margin:4px 0}
}
@media(max-width:500px){
nav a{font-size:12px}
.brand{font-size:15px}
h2{font-size:17px}
.chartHead{gap:8px}
.slider{gap:8px}
td,th{padding:4px 2px}
td input{width:55px}
.modes{width:100%}
.modes button{flex:1}
.metrics{gap:5px}
.metric{padding:8px 6px}
.metric strong{font-size:19px}
.metric small{display:block;min-height:32px}
#ineq{font-size:15px}
.legend span{font-size:12px;padding:4px 7px}
}
@media(max-width:350px){
.brand svg{display:none}
td input{width:45px;padding-inline:2px}
.box{padding:12px}
.metric strong{font-size:16px}
#votes strong{font-size:16px}
}
</style></head>
<body><header><nav>
<div class="brand"><svg aria-hidden="true" width="27" height="27" viewBox="0 0 28 28"><path d="M3 4 11 11 18 15 25 16" fill="none" stroke="#90e6d7" stroke-width="2.4"/><g fill="#90e6d7"><circle cx="3" cy="4" r="2.7"/><circle cx="11" cy="11" r="2.7"/><circle cx="18" cy="15" r="2.7"/><circle cx="25" cy="16" r="2.7"/></g></svg>BoostPaths <span style="font-weight:400;color:#bed3dd">/ 251</span></div>
<a href="#math">Как это устроено ↓</a></nav></header>
<main>
<div class="intro"><div><h1>Из чего складывается вес модели?</h1>
<p>CornerVote переносит часть веса внутри класса на одну строку валидации. Вес модели равен доле случаев, когда её средняя потеря оказалась наименьшей. Здесь все числа синтетические.</p></div>
<div class="modes" aria-label="Пример">
<button id="trio">Три модели</button><button id="sharp">Точная граница</button></div></div>
<section class="top">
<div class="box table">
<div class="head"><h2>Потери на строках</h2><button class="reset" id="reset">Сбросить</button></div>
<p>Выберите строку по номеру или измените её потери от 0,01 до 6.</p>
<table id="matrix" aria-label="Исходные логарифмические потери и текущая масса каждой строки"></table>
<div id="balance"></div></div>
<div class="box slots">
<div class="head"><h2>Кто выигрывает при переносе</h2><span class="chip" id="selected"></span></div>
<div class="slider"><label for="u">Доля u</label><input id="u" type="range" min="0" max="1" value=".46" step=".001">
<output id="portion" for="u"></output></div>
<p id="how"></p>
<div class="legend" id="current" aria-live="polite"></div>
<svg id="plot" role="img" aria-label="Потери моделей и нижняя огибающая вдоль выбранного переноса"></svg>
<div class="strip" id="bar" aria-label="Выбрать середину интервала победы"></div>
<p id="spans"></p>
</div></section>
<section class="duo">
<div class="box"><div class="head"><h2>Вес каждой модели</h2><span class="chip" id="rays"></span></div>
<div id="mini" aria-label="Интервалы победы для каждой строки"></div>
<div id="votes"></div>
<p style="margin-top:9px;font-size:13px">Для каждой строки усредняем по всем u от 0 до 1. Затем берём среднее по строкам. Ползунок показывает один случай и сохраняет итоговые веса.</p>
</div>
<div class="box focus">
<div class="head"><h2>Проверка границы</h2><span class="chip">Исходная валидация</span></div>
<div class="metrics">
<div class="metric"><small>Лучшая модель</small><strong id="best"></strong></div>
<div class="metric"><small>Среднее по весам</small><strong id="expected"></strong></div>
<div class="metric"><small>Смесь логитов</small><strong id="mixture"></strong></div>
</div>
<div id="ineq"></div>
<div class="meter" aria-hidden="true"><i id="fill"></i></div>
<p id="comment"></p>
<p>Среднее по весам — ожидаемая потеря случайно выбранной модели. Для прогноза складываем логиты с этими же весами. Из выпуклости логарифмической потери следует, что потеря смеси не превышает среднего по весам.</p>
</div>
</section>
<details class="box" id="math"><summary>Формулы <span> · масса, смена победителя и граница</span></summary>
<div class="notes"><div><p>Пусть n строк, из них d в классе выбранной строки i. Исходная масса каждой строки равна 1. Положим <strong>T = min(d, √(3nd/(d+1)))</strong>. У всех d строк класса забираем по uT/d, затем передаём uT строке i. Оба класса сохраняют свои суммы. Выбираем номер строки равновероятно, u равномерно от 0 до 1 независимо от строки.</p>
<p>В среднем каждая строка получает 1. Ковариация совпадает с ковариацией весов стратифицированного байесовского бутстрэпа, если в каждом классе умножить доли Дирихле на d и задать одинаковый параметр α = max(1, 3n/d² − 1/d). Полные распределения весов могут различаться.</p></div>
<div><p>Каждая линия равна L + su. Здесь L — исходная средняя потеря модели, а s — разность потерь строки i и среднего её класса, умноженная на T/n. Жирной линией выделен минимум. При совпадении прямых побеждает первая модель.</p>
<p>На смене победителя в точке t наклон убывает на Δs. Вклад этой смены в разницу между средним по весам и минимумом равен <strong>t(1−t)Δs/n</strong>. Суммируем по всем сменам всех строк. Из t(1−t) ≤ ¼ получается граница <strong>B = ΣΔs/(4n)</strong>.</p>
<p id="identity"></p></div></div></details>
<details class="box" id="robust"><summary>Если амплитуда распределена иначе <span> · потеря и устойчивость трёх ведущих вкладов</span></summary>
<div class="notes"><div>
<p>Пусть для каждой строки распределение u можно менять, сохраняя среднее ½ и отсутствие точечных масс. Для линейного показателя берём нижнюю выпуклую огибающую его значений на интервалах победы в точке ½. Предельные значения учитывают приближение к границам с каждой стороны.</p>
<p id="worst"></p>
<p>Для иллюстрации взяты условные вклады четырёх полей в логит отдельного объекта при общей опоре. Ищем наименьшую примесь изменённого распределения u к равномерному, при которой ведущая тройка по модулю может потерять строгий отрыв или знак. Порядок внутри тройки свободен. Сравнение проводится в пределе с нулевым допуском.</p>
</div><div>
<table id="rank" aria-label="Условные вклады полей"></table>
<p id="rankmsg"></p><p id="witness"></p>
</div></div></details>
<footer>Для каждой модели момент ранней остановки уже выбран и зафиксирован. Граница относится к этой валидации. Она не даёт оценки ошибки на новых данных и после переобучения.</footer>
</main>
<script>__ENGINE__
const get=id=>document.getElementById(id);
const fmt=(x,n=3)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",");
const pct=x=>fmt(100*x,1)+" %";
const names=["A","B","C"],colors=["#006d67","#a94610","#6546a7"];
const tag=(i,s=names[i])=>'<b style="color:'+colors[i]+'">'+s+'</b>';
let demo,loss,y,phi,u,selected,vote,point,frame,risk,rank;
function table(){
  const columns=loss[0].map((x,j)=>'<th>'+tag(j)+'</th>').join("");
  const numbers=loss[0].map((x,j)=>'<td id="avg'+j+'"></td>').join("");
  const rows=loss.map((row,i)=>{
    const inputs=row.map((x,j)=>'<td><input type="number" step="0.01" min="0.01" max="6" required value="'+
      x.toFixed(2)+'" aria-label="Строка '+(i+1)+', потеря '+names[j]+'" data-row="'+i+'" data-j="'+j+'"></td>').join("");
    return '<tr id="row'+i+'" class="'+(i&&y[i]!==y[i-1]?'next':'')+'">'+
      '<th><button class="pick" data-row="'+i+'" aria-label="Перенести вес на строку '+(i+1)+'">'+(i+1)+'</button></th>'+
      '<td>'+y[i]+'</td>'+inputs+'<td class="mass" id="mass'+i+'"></td></tr>';
  }).join("");
  get("matrix").innerHTML='<thead><tr><th>№</th><th>Класс</th>'+columns+'<th>Масса</th></tr></thead>'+
    '<tbody>'+rows+'</tbody><tfoot><tr><th colspan="2">Средняя</th>'+numbers+'<td>'+y.length+'</td></tr></tfoot>';
  for(const field of get("matrix").querySelectorAll("input")){
    const i=+field.dataset.row,j=+field.dataset.j;
    field.onfocus=()=>select(i);
    field.oninput=()=>{
      if(field.validity.valid)setLoss(i,j,field.valueAsNumber,false);
    };
    field.onchange=field.onblur=()=>{field.value=loss[i][j].toFixed(2)};
  }
  for(const b of get("matrix").querySelectorAll("button"))b.onclick=()=>select(+b.dataset.row);
}
function plot(){
  const svg=get("plot"),w=Math.max(210,svg.clientWidth),h=svg.clientHeight;
  const left=44,right=w-12,up=20,down=h-35;
  frame={left,right,w};
  const {avg}=vote,m=vote.slopes[selected];
  const end=avg.map((a,j)=>a+m[j]),lo=Math.min(...avg,...end),hi=Math.max(...avg,...end);
  const pad=Math.max((hi-lo)*.085,.025),low=Math.max(0,lo-pad),high=hi+pad;
  const X=t=>left+(right-left)*t,Y=q=>down-(q-low)*(down-up)/(high-low);
  const coord=(j,t)=>avg[j]+m[j]*t;
  const line=(x,y,a,b,color,width,dash="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+
    '" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>';
  const note=(x,y,label,align="middle",color="#4b6470")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+
    '" font-size="12" fill="'+color+'">'+label+'</text>';
  let fig=note(left,12,"средняя потеря","start");
  for(let i=0;i<5;i++){
    const p=low+i*(high-low)/4;
    fig+=line(left,Y(p),right,Y(p),"#e2eaed",1)+note(left-8,Y(p)+4,fmt(p,pad<.05?3:2),"end");
  }
  for(let i=0;i<=4;i++)fig+=note(X(i*.25),down+17,i===0||i===4?i/4:fmt(i/4,2));
  fig+=note((left+right)/2,h-4,"доля u");
  avg.forEach((a,j)=>{
    fig+=line(left,Y(a),right,Y(end[j]),colors[j],1.7,"4 3");
  });
  const pieces=vote.intervals[selected];
  for(const {j,lo:a,hi:b} of pieces){
    fig+=line(X(a),Y(coord(j,a)),X(b),Y(coord(j,b)),colors[j],4.7);
  }
  for(const {j,lo:a} of pieces.slice(1)){
    fig+='<circle cx="'+X(a)+'" cy="'+Y(coord(j,a))+'" r="4" fill="white" stroke="#142f3e" stroke-width="1.5"/>';
  }
  fig+=line(X(u),up,X(u),down,"#172f3e",1.3,"3 3");
  point.values.forEach((p,j)=>{
    if(j!==point.winner)fig+='<circle cx="'+X(u)+'" cy="'+Y(p)+'" r="3.1" fill="'+colors[j]+'"/>';
  });
  fig+='<circle cx="'+X(u)+'" cy="'+Y(point.values[point.winner])+'" r="6.3" fill="'+colors[point.winner]+
      '" stroke="white" stroke-width="2"/>';
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  svg.innerHTML=fig;
  get("bar").style.marginLeft=left+"px";
  get("bar").style.marginRight=(w-right)+"px";
}
function band(pieces,button=false){
  return pieces.map(s=>{
    const title=names[s.j]+" от "+fmt(s.lo)+" до "+fmt(s.hi);
    const attrs=' style="width:'+(s.width*100)+'%;--ink:'+colors[s.j]+'" title="'+title+'"';
    return button?'<button'+attrs+' aria-label="'+title+'">'+(s.width>.07?names[s.j]:"")+'</button>':
      '<i'+attrs+'></i>';
  }).join("");
}
function inspect(){
  point=at(vote,y,selected,u);
  const c=y[selected],d=vote.counts[c],cap=vote.capacity[c];
  get("u").value=u;
  get("portion").textContent=fmt(u);
  get("selected").textContent="Строка "+(selected+1)+" · класс "+c;
  get("how").textContent="Из каждой строки класса "+c+" вычтем "+fmt(point.mass/d)+
      ". Строке "+(selected+1)+" передадим "+fmt(point.mass)+" из возможных "+fmt(cap)+".";
  get("current").innerHTML=point.values.map((p,j)=>{
    return '<span class="'+(point.winner===j?'winning':'')+'" style="--ink:'+colors[j]+'">'+
      (point.winner===j?'Лидер ':'')+names[j]+" · "+fmt(p)+'</span>';
  }).join("");
  for(let i=0;i<y.length;i++){
    const row=get("row"+i),cell=get("mass"+i);
    row.classList.toggle("selected",selected===i);
    row.querySelector("button").setAttribute("aria-pressed",selected===i);
    get("ray"+i).classList.toggle("picked",i===selected);
    cell.innerHTML="<b>"+fmt(point.rows[i],2)+"</b>";
    cell.style.setProperty("--size",(90*point.rows[i]/Math.max(...vote.counts))+"%");
  }
  const totals=[0,1].map(z=>sum(point.rows.filter((_,i)=>y[i]===z)));
  get("balance").textContent="Сумма масс класса 0 равна "+fmt(totals[0],0)+", класса 1 — "+fmt(totals[1],0)+".";
  plot();
}
function select(i){
  selected=i;
  const pieces=vote.intervals[i];
  get("bar").innerHTML=band(pieces,true);
  Array.from(get("bar").children).forEach((b,k)=>b.onclick=()=>setU((pieces[k].lo+pieces[k].hi)/2));
  get("spans").innerHTML="Длина победных интервалов для строки "+(i+1)+" — "+
      pieces.map(s=>tag(s.j)+" "+pct(s.width)).join(", ")+".";
  inspect();
}
function robustness(){
  rank=stability(vote,phi);
  risk=-lower(vote,vote.avg.map(a=>-a))-vote.min;
  get("worst").innerHTML="Худшее превышение среднего по весам над минимумом равно <strong>"+
      fmt(risk,5)+"</strong>. Удвоенная граница 2B равна <strong>"+fmt(2*vote.bound,5)+"</strong>.";
  get("rank").innerHTML='<thead><tr><th>Поле</th>'+vote.avg.map((_,j)=>'<th>'+tag(j)+'</th>').join("")+
      '<th>Смесь</th></tr></thead><tbody>'+phi.map((r,i)=>'<tr><th>X'+(i+1)+'</th>'+r.map(a=>
      '<td>'+a+'</td>').join("")+'<td>'+fmt(rank.means[i])+'</td></tr>').join("")+'</tbody>';
  const ids=rank.ids.slice(0,3).map(i=>(rank.means[i]<0?"−":"+")+"X"+(i+1));
  const lead="Тройка по исходным весам — "+ids.join(", ")+". ";
  get("rankmsg").textContent=lead+(rank.radius===0?"Строгого отрыва уже нет.":isFinite(rank.radius)?
    "Предельная доля примеси "+pct(rank.radius)+".":"Тройка с её знаками сохраняется при любой допустимой примеси.");
  const tight=rank.checks.find(c=>c.radius===rank.radius);
  get("witness").textContent=isFinite(rank.radius)?
    "У пары X"+(tight.a+1)+" и X"+(tight.b+1)+" знаковый зазор меняется с "+fmt(tight.nominal)+" до "+
    fmt(tight.worst)+" при наиболее неблагоприятном выборе распределений.":"";
}
function update(){
  vote=integrate(loss,y);
  vote.avg.forEach((x,j)=>get("avg"+j).textContent=fmt(x));
  get("rays").textContent=y.length+" строк"+(y.length===4?"и":"");
  get("mini").innerHTML=vote.intervals.map((parts,i)=>'<div id="ray'+i+'" class="mini"><b>'+(i+1)+
    '</b><div class="stack">'+band(parts)+'</div></div>').join("");
  get("votes").innerHTML=vote.weights.map((w,j)=>'<div>'+tag(j)+'<strong>'+pct(w)+'</strong></div>').join("");
  get("best").textContent=fmt(vote.min,4);
  get("expected").textContent=fmt(vote.expected,4);
  get("mixture").textContent=fmt(vote.mixture,4);
  get("ineq").textContent="Разница "+fmt(vote.regret,5)+" ≤ "+fmt(vote.bound,5)+" = B";
  get("fill").style.width=(vote.bound>0?Math.min(100,vote.regret/vote.bound*100):0)+"%";
  get("comment").textContent=vote.bound<=1e-14?"Победители не меняются вдоль интервалов. Обе величины равны нулю.":
    Math.abs(vote.regret-vote.bound)<1e-12?"Достигнуто равенство. Все смены лидера происходят при u = ½.":
    "Разница составляет "+pct(vote.regret/vote.bound)+" от границы. Чем ближе точка смены лидера к u = ½, тем точнее оценка этого слагаемого.";
  get("identity").textContent="Всего смен победителя — "+vote.switches+". Сумма вкладов равна "+fmt(vote.identity,5)+".";
  robustness();
  select(selected);
}
function setU(fraction){
  if(!(fraction>=0&&fraction<=1))throw RangeError("Недопустимая доля");
  u=fraction;inspect();
}
function setLoss(i,j,x,redraw=true){
  if(!Number.isFinite(x)||x<.01||x>6)throw RangeError("Недопустимая потеря");
  loss[i][j]=x;selected=i;
  if(redraw)table();
  update();
}
function setCase(which){
  demo=which;
  const v=examples[demo];
  y=v.y.slice();phi=v.phi.map(r=>r.slice());loss=v.loss.map(r=>r.slice());
  selected=0;u=v.u;
  for(const key of Object.keys(examples))get(key).setAttribute("aria-pressed",key===demo);
  table();update();
}
for(const key of Object.keys(examples))get(key).onclick=()=>setCase(key);
get("reset").onclick=()=>setCase(demo);
get("u").oninput=e=>setU(+e.target.value);
get("plot").onpointerdown=e=>{
  const rect=get("plot").getBoundingClientRect(),{left,right,w}=frame;
  const t=((e.clientX-rect.left)*w/rect.width-left)/(right-left);
  setU(Math.round(1000*Math.max(0,Math.min(1,t)))/1000);
};
document.querySelector("nav a").onclick=()=>{get("math").open=true};
window.addEventListener("resize",plot);
window.TransferDemo={examples,integrate,at,lower,stability,select,setCase,setU,setLoss,
  snapshot:()=>({demo,y,loss,u,selected,vote,point,rank,risk})};
setCase("trio");
</script></body></html>
"""


def render() -> bytes:
    return PAGE.replace("__ENGINE__", ENGINE).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Transfer.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as target:
            target.write(html)
        print("Created", OUTPUT.name)
    elif OUTPUT.read_bytes() != html:
        raise ValueError("Transfer.html differs from its generator")
    else:
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
