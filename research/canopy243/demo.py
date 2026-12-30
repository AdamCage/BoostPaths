"""Reproduce the standalone, Russian-language four-cell bound explorer."""
import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/243/Envelope.html"

PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Семь разрезов · Граница для четырёх ячеек</title>
<style>
:root{--ink:#152f39;--muted:#51656a;--teal:#086c62;--a:#d7eee6;--copper:#a3471e;--b:#f9e3d2;--paper:#f4f4ef;--line:#d5deda;--white:#fff;--blue:#354c95}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.48 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1228px;margin:auto;padding:0 40px 32px}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{background:none;border:0;padding:0}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #5185d2;outline-offset:3px}
h1,h2,h3,p{margin:0}
h1{font:normal clamp(32px,3.8vw,48px)/1.07 Georgia,serif;letter-spacing:-.034em;margin-bottom:10px}
h2{font-size:20px;letter-spacing:-.025em;font-weight:650}
h3{font-size:15px;margin-bottom:5px}
header,.brand,.label,.sectionTitle,.ends,.items,.cellTop,.chartLegend,.branch,.foot{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{padding:18px 0 15px;border-bottom:1px solid #c8d0ca}
.brand{justify-content:flex-start;font-weight:680;letter-spacing:.015em}
.over{font-size:11px;font-weight:650;letter-spacing:.11em;text-transform:uppercase;color:var(--muted)}
.icon,.tile{display:grid;grid-template-columns:repeat(2,1fr);gap:2px;flex-shrink:0}
.icon{width:24px;height:24px;transform:rotate(-6deg)}
.icon i,.tile i{background:var(--teal);border-radius:2px}
.icon i:nth-child(2),.icon i:nth-child(3){background:var(--copper)}
#reset{display:flex;align-items:center;gap:7px;font-size:13px;font-weight:600;color:var(--muted)}
#reset:hover{color:var(--teal)}
.hero{display:grid;grid-template-columns:1fr 240px;gap:28px;align-items:center;padding:25px 0 22px}
#explain{max-width:810px;color:#334d54;font-size:16px;min-height:47px}
.big{border-left:1px solid #bfcdc6;padding-left:28px}
.big strong{display:block;color:var(--teal);font-size:41px;line-height:1.13;font-weight:570;letter-spacing:-.035em}
.big span:last-child{font-size:13px;color:var(--muted)}
.card{background:var(--white);border:1px solid var(--line);border-radius:16px;padding:21px 23px}
.control{display:grid;grid-template-columns:1.15fr 1fr 1fr;gap:35px;align-items:center;padding:15px 23px}
.label{font-size:14px;font-weight:600;line-height:1.25}
output{color:var(--teal);font-size:17px}
input[type=range]{width:100%;margin:9px 0 0;accent-color:var(--teal);display:block;height:16px}
.ends,.small,.muted{color:var(--muted)}
.ends{font-size:11px;margin-top:1px}
.small{font-size:13px;line-height:1.42}
.tabs{display:grid;grid-template-columns:1fr 1.18fr;background:#edf1ef;border-radius:10px;padding:3px;margin-top:7px}
.tabs button{border-radius:8px;font-size:14px;font-weight:600;min-height:38px;line-height:1.16;padding:7px 5px}
.tabs button[aria-pressed=true]{color:white;background:var(--teal)}
.tabs button:disabled{cursor:default;color:#657479;opacity:.72}
body[data-mode=hidden] .tabs button[aria-pressed=true]{background:var(--copper)}
body[data-mode=hidden] .big strong{color:var(--copper)}
.theatre{display:grid;grid-template-columns:4fr 5fr;gap:15px;margin-top:15px}
.theatre>section{min-width:0}
.math{font:italic 18px/1.35 Georgia,serif;letter-spacing:.01em}
sub,sup{line-height:0;font-size:.73em}
.sectionTitle{margin-bottom:5px}
.step{font-size:12px;font-weight:670;color:var(--teal);margin-right:9px;vertical-align:2px;letter-spacing:.06em}
.cells{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin:17px 0 13px}
.cell{min-width:0;color:#155548;background:var(--a);border:1px solid transparent;text-align:left;border-radius:11px;padding:11px 15px 13px}
.cell.b{color:#883914;background:var(--b)}
.cell:hover{border-color:currentColor}
.cellTop{font-size:12px;font-weight:600;letter-spacing:.02em}
.id{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;background:var(--teal);color:white;font-size:13px}
.b .id{background:var(--copper)}
.cellVal{display:block;margin:4px 0 1px;color:var(--ink);font-size:24px;font-weight:600;letter-spacing:-.025em;white-space:nowrap}
.cellVal i{font:italic 16px Georgia,serif;vertical-align:2px;opacity:.8;margin-right:6px}
.mass{display:flex;align-items:center;gap:10px;justify-content:space-between;font-size:13px;font-weight:600}
.rail{height:5px;background:#ffffffa8;flex:1;overflow:hidden;border-radius:8px}
.rail span,.length{height:100%;display:block;background:currentColor;border-radius:8px}
.branch{font-size:13px;flex-wrap:wrap;gap:6px 16px;margin:0 0 12px}
.branch i{font-style:normal;padding-right:4px;font-weight:700}
.branch span:first-child{color:var(--teal)}
.branch span:nth-child(2){color:var(--copper)}
.formula{background:#f4f6f5;padding:11px 14px;border-radius:10px;font-size:13px;line-height:1.6}
.formula strong{display:block;font-weight:620;font-size:15px;line-height:1.4;margin-bottom:2px}
.row{display:grid;grid-template-columns:minmax(131px,1.15fr) minmax(52px,1fr) 63px 75px;width:100%;gap:13px;align-items:center;text-align:right;font-size:14px;padding:8px 11px;border:1px solid transparent;border-radius:9px}
.head{font-size:12px;color:var(--muted);margin:10px 0 2px;padding-bottom:5px}
.row>span:first-child{text-align:left}
.head>span:nth-child(2){text-align:center}
.row .which{display:flex;align-items:center;gap:10px;font-size:14px;line-height:1.25}
.row[aria-pressed=true]{background:#e8f4f1;border-color:#86bab4}
button.row:hover{background:#f0f5f4;border-color:#bbcfca}
.tile{width:26px;height:26px}
.tile i.warm{background:#bf6338}
.bar{height:8px;background:#e8eeed;border-radius:10px}
.length{color:#9eafba}
.winner .length{color:var(--teal)}
.winner .score{font-weight:680}
.delta{color:#566a72}
.positive{color:var(--teal);font-weight:600}
.negative{color:var(--copper)}
.divider{margin-top:5px;padding-top:5px;border-top:1px solid #e6ece9}
.legendText{font-size:12px;color:var(--muted);margin-top:10px;padding-left:2px}
.legendText b{color:var(--teal)}
.plot{margin-top:15px}
.plotHead{display:flex;justify-content:space-between;gap:14px;align-items:baseline}
.chartLegend{justify-content:flex-start;font-size:13px;gap:18px;flex-wrap:wrap}
.chartLegend span:before{content:"";width:21px;display:inline-block;border-top:3px solid var(--teal);margin:0 7px 3px 0}
.chartLegend span+span:before{border-color:var(--copper);border-top-style:dashed}
.graphArea{display:grid;grid-template-columns:minmax(0,1fr) 252px;gap:29px;align-items:center;margin-top:14px}
#graph{width:100%;height:auto;display:block;cursor:crosshair;touch-action:pan-y}
.readout{border-left:1px solid var(--line);padding-left:22px}
.items{padding:5px 0;color:var(--muted);font-size:14px;gap:7px}
.items b{font-size:18px;font-weight:620}
.green{color:var(--teal)}
.orange{color:var(--copper)}
#note{margin-top:10px}
details{border-bottom:1px solid #cbd6d1}
summary{font-weight:600;padding:17px 3px;list-style:none}
summary::-webkit-details-marker{display:none}
summary:after{content:"+";float:right;font-size:23px;font-weight:400;line-height:1}
details[open] summary:after{content:"−"}
.text{display:grid;grid-template-columns:1fr 1fr;gap:24px;color:#29474f;font-size:14px;padding:0 3px 22px}
.text p+p{margin-top:9px}
.text .math{font-size:17px;display:block;margin-top:10px;color:var(--teal)}
.foot{font-size:12px;color:var(--muted);padding:17px 0 0;align-items:flex-start}
@media(max-width:980px){
main{padding:0 22px 24px}.card{padding:17px}.control{gap:20px}.row{gap:9px;padding:7px 6px;grid-template-columns:123px minmax(34px,1fr) 57px 65px}
.row .which{gap:7px;font-size:13px}.cell{padding:10px}.hero{grid-template-columns:1fr 178px;gap:18px}.big{padding-left:18px}
.theatre{grid-template-columns:1fr 1.15fr}.graphArea{grid-template-columns:minmax(0,1fr) 195px;gap:14px}.readout{padding-left:12px}
}
@media(max-width:804px){
.control{grid-template-columns:1fr 1fr}.control>div:first-child{grid-column:1/-1}.theatre{grid-template-columns:1fr}.graphArea,.text{grid-template-columns:1fr}
.plotHead{display:grid;gap:6px}.readout{border-left:0;border-top:1px solid var(--line);padding:12px 0 0}.text{gap:14px}
.graphArea{gap:5px}.hero{grid-template-columns:1fr;padding:20px 0 16px;gap:12px}.big{border:0;border-top:1px solid #cbd6d1;display:flex;gap:10px;padding:10px 0 0;align-items:center;flex-wrap:wrap}
.big strong{font-size:26px}.big span:last-child{margin-left:auto}#explain{min-height:0}.foot{display:block}
}
@media(max-width:500px){
main{padding:0 11px 18px}.card{padding:13px 12px;border-radius:12px}.control{gap:13px}.label{font-size:13px}.theatre{gap:11px;margin-top:11px}
.brand{font-size:14px;gap:8px}.brand .over{font-size:10px}h2{font-size:18px}#explain{font-size:14px}.cell{padding:9px}
.cellVal{font-size:21px}.cellTop,.mass{font-size:12px}.cellTop{gap:3px}.big{gap:5px 9px}.big span:last-child{font-size:12px}
.row{font-size:12px;gap:6px;padding:8px 4px;grid-template-columns:108px minmax(18px,1fr) 46px 55px}.tile{height:21px;width:21px;gap:1px}.row .which{gap:5px;font-size:12px}
.head{font-size:10px}.head span:nth-child(2){font-size:0}.head span:nth-child(2):after{content:"доля";font-size:10px}
.card .math{font-size:15px}.hero h1{font-size:33px}.chartLegend{gap:5px 15px;font-size:12px}.plot{margin-top:11px}
}
@media(max-width:365px){.brand .over{display:none}.row{grid-template-columns:98px minmax(10px,1fr) 46px 54px}.cellVal{font-size:19px}}
@media print{body{background:white}main{padding:0}.card{break-inside:avoid}*{print-color-adjust:exact}#reset{display:none}}
</style>
</head>
<body>
<main>
<header>
 <div class="brand"><span class="icon" aria-hidden="true"><i></i><i></i><i></i><i></i></span>CanopyBoost <span class="over">Исследование 243</span></div>
 <button id="reset"><svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 4v6h6M3.3 10a9 9 0 1 1 1 7"/></svg>Сбросить</button>
</header>
<section class="hero">
 <div><h1>Что упускает бинарный разрез?</h1><p id="explain" aria-live="polite"></p></div>
 <div class="big"><span class="over">Точная граница C</span><strong id="bound"></strong><span>На примере E / M = C</span></div>
</section>
<section class="control card" aria-label="Параметры экстремального примера">
 <div><span class="label">Средний отклик узла</span>
 <div class="tabs" role="group" aria-label="Режим">
 <button id="zero" aria-pressed="true">Центр · μ = 0</button>
 <button id="hidden" aria-pressed="false">Скрытый сигнал</button>
 </div></div>
 <div><label class="label" for="a">Мин. масса α <output id="alphaValue" for="a"></output></label>
 <input type="range" min="2" max="50" value="20" id="a" aria-label="Минимальная масса ячейки">
 <div class="ends"><span>1 %</span><span>25 %</span></div></div>
 <div><label class="label" for="r">Штраф ρ <output id="rhoValue" for="r"></output></label>
 <input type="range" min="0" max="200" value="20" id="r" aria-label="Относительный штраф">
 <div class="ends"><span>0</span><span>1</span></div></div>
</section>
<div class="theatre">
 <section class="card">
  <div class="sectionTitle"><h2><span class="step">01</span>Четыре ячейки</h2><span class="math" id="mu"></span></div>
  <p class="small">Два признака с двумя уровнями. В каждой ячейке показаны средний отклик y и доля массы p.</p>
  <div class="cells" id="cells"></div>
  <div class="branch" id="branch"></div>
  <div class="formula" id="calc"></div>
 </section>
 <section class="card">
  <div class="sectionTitle"><h2><span class="step">02</span>Семь разбиений</h2><span class="math" id="parent"></span></div>
  <p class="small">Выберите строку, чтобы увидеть две ветви. Последний столбец показывает выигрыш над константой.</p>
  <div class="row head"><span>Разбиение</span><span>Доля M</span><span>Балл Q</span><span>Q − Q₀</span></div>
  <div id="rows"></div>
  <p class="legendText" id="legend"></p>
 </section>
</div>
<section class="card plot">
 <div class="plotHead">
  <h2><span class="step">03</span>Как влияет минимальная масса</h2>
  <div class="chartLegend"><span>μ = 0</span><span>Произвольное μ</span></div>
 </div>
 <div class="graphArea">
  <div><svg id="graph" role="img" aria-label="Граница C в зависимости от минимальной массы"></svg>
  <p class="small">По вертикали — логарифмическая шкала C. Нажмите на график, чтобы изменить α.</p></div>
  <div class="readout"><h3 id="chartLabel"></h3>
   <div class="items"><span>При μ = 0</span><b class="green" id="centerC"></b></div>
   <div class="items"><span>При любом μ</span><b class="orange" id="freeC"></b></div>
   <p class="small" id="note"></p>
  </div>
 </div>
</section>
<details>
 <summary>Как читать границу E ≤ C · M</summary>
 <div class="text">
  <div><h3>От узла к четырём числам</h3>
   <p>Пусть H — суммарная кривизна потери в узле. Масса pᵢ равна доле H в ячейке, а yᵢ — сумме отрицательных градиентов ячейки, делённой на её кривизну. Эти отклики могут выходить за пределы от 0 до 1. Положительные массы дают в сумме единицу, каждая не меньше α.</p>
   <p>Энергия E показывает разброс средних откликов. Штраф на ответ каждого листа нормирован как ρ = λ / H. Все баллы поделены на H.</p>
   <span class="math">μ = Σ pᵢ yᵢ &nbsp; · &nbsp; E = Σ pᵢ (yᵢ − μ)²</span>
  </div>
  <div><h3>С чем сравниваются разрезы</h3>
   <p>Для ветви А обозначим её массу через t, сумму pᵢ yᵢ через s. Ветвь Б получает остаток. Константа сохраняет узел целым. В L берётся максимум среди неё и всех семи разбиений.</p>
   <span class="math">Q = s² / (t + ρ) + (μ − s)² / (1 − t + ρ)</span>
   <span class="math">Q₀ = μ² / (1 + ρ) &nbsp; · &nbsp; L = max(Q₀, max Q)</span>
   <span class="math">M = L − μ² / (1 + 2ρ)</span>
   <p>Здесь отклики подобраны так, что M = 1 и E = C. Для любой допустимой таблицы при M &gt; 0 отношение E / M не больше C. Если M = 0, то E = 0, а отношение не определено.</p>
  </div>
 </div>
</details>
<details>
 <summary>Почему возможна ничья с константой</summary>
 <div class="text">
  <div><h3>Нулевое среднее</h3>
   <p>При μ = 0 балл константы равен нулю, M совпадает с лучшим баллом разбиения. Отсюда следует гарантия max Q ≥ E / C. Без штрафа, при ρ = 0, такой же вывод о выигрыше max Q − Q₀ верен и при ненулевом среднем.</p>
   <p>В примере ячейки упорядочены по отклику. Три разреза подряд отделяют первую, первые две и первые три ячейки. Каждый достигает L. Для произвольной исходной таблицы таких ничьих может не быть.</p>
  </div>
  <div><h3>Любое среднее, положительный штраф</h3>
   <p>Наихудший допустимый случай достигается при L = Q₀. Режим «Скрытый сигнал» выбирает положительное μ = √((1 + ρ)(1 + 2ρ) / ρ). При этом M = 1, хотя выигрыш лучшего разреза над константой равен нулю. Требование строгого улучшения остановит разбиение при положительном разбросе E.</p>
   <p>Изменение α или ρ заново строит экстремальный пример для четырёх ячеек. Эта граница предполагает полный перебор бинарных группировок и не оценивает точность обученной модели на внешних данных.</p>
  </div>
 </div>
</details>
<footer class="foot"><span>CanopyBoost · 243 &nbsp; / &nbsp; Теоретическая иллюстрация</span>
<span>Расчёт в браузере · Значения округлены после сравнения</span></footer>
</main>
<script>
"use strict";
// Unordered cuts, represented by the displayed branch A.
const CUTS=[[3,"По строкам"],[5,"По столбцам"],[9,"Диагональ"],
            [1,"Ячейка 1"],[2,"Ячейка 2"],[4,"Ячейка 3"],[8,"Ячейка 4"]];
function sharp4(a,r,hidden){
  if(!(a>0 && a<=.25 && r>=0 && Number.isFinite(r)))throw Error("Invalid parameters");
  hidden=hidden && r>0;
  const D=1+2*r,z=t=>Math.log((t+r)/(1-t+r)),t=[0,a,.5,1-a,1];
  if(hidden){
    let l=0,h=3;
    while(h-l>1){
      const start=z(t[l]),end=z(t[h]),step=(end-start)/(h-l);
      const left=z(t[l]+a)-start,right=end-z(t[h]-a);
      if(Math.max(left,right)<=step){
        for(let i=l+1;i<h;i++)t[i]=D/(1+Math.exp(-(start+(i-l)*step)))-r;
        break;
      }
      if(left>=right){t[l+1]=t[l]+a;l++}
      else{t[h-1]=t[h]-a;h--}
    }
  }
  const p=t.slice(1).map((u,i)=>u-t[i]);
  const gap=i=>Math.tanh((z(t[i])-z(t[i-1]))/4);
  const C=hidden?gap(1)+gap(2)+gap(3)+1/gap(4)-D:(1+2*r*(1+r)/a)/D+gap(2)+gap(3);
  return {p,t,C};
}
function solve(a,r,hidden){
  const {p,t,C}=sharp4(a,r,hidden),D=1+2*r;
  const mu=hidden && r>0?Math.sqrt((1+r)*D/r):0;
  const b=t.map((v,i)=>i===0||i===4?0:Math.sqrt((v+r)*(1+r-v)/D)+mu*r*(2*v-1)/D);
  const y=p.map((v,i)=>mu-(b[i+1]-b[i])/v);
  const E=p.reduce((s,v,i)=>s+v*(y[i]-mu)**2,0),Q0=mu*mu/(1+r),floor=mu*mu/D;
  const cuts=CUTS.map(([mask,name])=>{
    let t=0,s=0;
    p.forEach((v,i)=>{if(mask&(1<<i)){t+=v;s+=v*y[i]}});
    const A=s*s/(t+r),B=(mu-s)**2/(1-t+r);
    return {mask,name,t,s,A,B,q:A+B};
  });
  const L=Math.max(Q0,...cuts.map(x=>x.q)),M=L-floor;
  if(Math.abs(M-1)>1e-9||Math.abs(E-C)>1e-9||Math.min(...p)<a-1e-10)
    throw Error("Inconsistent witness");
  return {C,mu,E,M,p,y,cuts,Q0,floor,L};
}
// Presentation
const $=id=>document.getElementById(id);
let hidden=false,selected=3,plotX=0,plotW=0,plotView=1;
const n=(x,k=3)=>(Math.abs(x)<.5*10**(-k)?0:x).toFixed(k).replace(".",",").replace("-","−");
const pct=(x,k=1)=>n(100*x,k)+" %";
const delta=x=>(x>.0005?"+":"")+n(x);
const side=(mask,i)=>Boolean(mask&(1<<i));
const near=(x,y)=>Math.abs(x-y)<1e-9;
function build(){
  $("rows").innerHTML=CUTS.map(([mask,name],i)=>
    (i===3?'<div class="divider"></div>':'')+'<button class="row" id="cut'+mask+'">'+
    '<span class="which"><span class="tile" aria-hidden="true">'+[0,1,2,3].map(j=>
    '<i class="'+(side(mask,j)?'':'warm')+'"></i>').join('')+'</span>'+name+'</span>'+
    '<span class="bar"><span class="length"></span></span><span class="score"></span><span class="delta"></span></button>').join('');
  $("cells").innerHTML=[1,2,3,4].map(i=>'<button class="cell" id="cell'+i+'"></button>').join('');
  for(const [mask] of CUTS)$("cut"+mask).onclick=()=>pick(mask);
  for(let i=0;i<4;i++)$("cell"+(i+1)).onclick=()=>pick(1<<i);
}
function pick(mask){selected=mask;update()}
function update(){
  const a=+$("a").value/200,r=+$("r").value/200;
  if(!r)hidden=false;
  const {C,mu,E,M,p,y,cuts,Q0,L,floor}=solve(a,r,hidden),cut=cuts.find(x=>x.mask===selected);
  document.body.dataset.mode=hidden?"hidden":"zero";
  $("zero").setAttribute("aria-pressed",String(!hidden));
  $("hidden").setAttribute("aria-pressed",String(hidden));
  $("hidden").disabled=!r;
  $("hidden").title=r?"Пример, где лучший разрез равен константе":"Нужен положительный штраф ρ";
  $("alphaValue").textContent=pct(a,a*100%1===0?0:1);
  $("rhoValue").textContent=n(r,3);
  $("a").setAttribute("aria-valuetext",pct(a));
  $("r").setAttribute("aria-valuetext",n(r));
  $("bound").textContent=n(C);
  $("explain").innerHTML=hidden?
    'Разброс откликов <b>E = '+n(E)+'</b>, но ни один из семи разрезов не лучше константы. При требовании строгого улучшения узел останется целым.':
    'При нулевом среднем лучший балл составляет как минимум <b>'+pct(1/C,2)+'</b> от энергии E. В этом примере достигается ровно нижняя граница.';
  $("mu").textContent="μ = "+n(mu);
  $("parent").textContent="Q₀ = "+n(Q0);
  p.forEach((v,i)=>{
    const el=$("cell"+(i+1)),A=side(selected,i);
    el.className=A?"cell":"cell b";
    el.innerHTML='<span class="cellTop"><b class="id">'+(i+1)+'</b><span>Ветвь '+(A?"А":"Б")+'</span></span>'+
      '<span class="cellVal"><i>y</i>'+n(y[i])+'</span><span class="mass"><span class="rail"><span style="width:'+
      v*100+'%"></span></span><span>p = '+pct(v)+'</span></span>';
    el.title="Отделить ячейку "+(i+1);
  });
  $("branch").innerHTML='<span><i>А</i> Масса '+pct(cut.t)+'</span><span><i>Б</i> Масса '+pct(1-cut.t)+'</span>';
  $("calc").innerHTML='<strong>'+cut.name+' &nbsp;·&nbsp; Q = '+n(cut.A)+' + '+n(cut.B)+' ≈ '+n(cut.q)+'</strong>'+
    '<span class="muted">Вклад ветвей А и Б. '+(near(cut.q,L)?
     (hidden?'Обе ветви вместе дают ровно балл константы.':'Этот разрез достигает максимума.') :
     'До максимума не хватает '+n(L-cut.q)+'.')+'</span>';
  cuts.forEach(x=>{
    const btn=$("cut"+x.mask),win=near(x.q,L),gain=x.q-Q0;
    btn.setAttribute("aria-pressed",String(selected===x.mask));
    btn.className=win?"row winner":"row";
    const fraction=Math.min(1,Math.max(0,(x.q-floor)/M));
    btn.querySelector(".length").style.width=(fraction*100)+"%";
    btn.querySelector(".score").textContent=n(x.q);
    const out=btn.querySelector(".delta");
    out.textContent=delta(gain);
    out.className="delta"+(near(gain,0)?"":gain>0?" positive":" negative");
    btn.title=x.name+" · доля M "+pct(fraction,2)+(win?" · лучший балл":"");
  });
  $("legend").innerHTML='<b>Бирюзовым выделен максимум L = '+n(L)+'.</b> Длина полосы равна (Q − μ² / (1 + 2ρ)) / M. Во всех примерах M = 1.';
  plot(a,r);
}
function plot(a,r){
  const svg=$("graph"),W=plotView=Math.max(300,Math.round(svg.getBoundingClientRect().width)),H=W<480?225:210;
  const left=plotX=43,top=13,bottom=H-35,right=W-19,inner=plotW=right-left;
  const x=v=>left+(v-.01)/.24*inner;
  const hi=sharp4(.01,r,true).C,ceil=Math.max(3,hi*1.1);
  const y=v=>bottom-Math.log(Math.max(1,v))/Math.log(ceil)*(bottom-top);
  let html='<g fill="#4a6066" font-family="Segoe UI,Arial,sans-serif" font-size="12">';
  for(const tick of [1,1.5,2,3,5,10,20,50,100,200,500]){
    if(tick>ceil||ceil>6&&(tick===1.5||tick===3))continue;
    html+='<path stroke="#dce4e1" d="M'+left+' '+y(tick)+'H'+right+'"/>'+
      '<text text-anchor="end" x="'+(left-8)+'" y="'+(y(tick)+4)+'">'+String(tick).replace(".",",")+'</text>';
  }
  for(const tick of [1,5,10,15,20,25]){
    html+='<text x="'+x(tick/100)+'" y="'+(bottom+21)+'" text-anchor="middle">'+tick+'%</text>';
  }
  const c0=sharp4(a,r,false).C,c1=sharp4(a,r,true).C;
  html+='<path d="M'+x(a)+' '+top+'V'+bottom+'" stroke="#748688" stroke-dasharray="3 4"/>';
  for(const free of [false,true]){
    if(!r&&free)continue;
    let path="";
    for(let i=0;i<=240;i++){
      const v=(10+i)/1000;
      path+=(i?"L":"M")+x(v).toFixed(2)+" "+y(sharp4(v,r,free).C).toFixed(2);
    }
    const color=free?"#a3471e":"#086c62",cy=y(free?c1:c0);
    html+='<path d="'+path+'" stroke="'+color+'" fill="none" stroke-width="2.7" '+(free?'stroke-dasharray="7 4"':'')+'/>'+
          '<circle cx="'+x(a)+'" cy="'+cy+'" r="'+(hidden===free?5.4:4)+'" stroke="white" stroke-width="2" fill="'+color+'"/>';
  }
  svg.setAttribute("viewBox","0 0 "+W+" "+H);
  svg.innerHTML=html+'</g>';
  $("chartLabel").textContent="При α = "+pct(a)+" и ρ = "+n(r);
  $("centerC").textContent=n(c0);
  $("freeC").textContent=n(c1);
  $("note").textContent=r?"Чем выше минимальная масса, тем меньше возможный разброс при том же M. При α = 25 % все четыре массы равны.":
    "При ρ = 0 кривые совпадают. Если E > 0, хотя бы одно разбиение строго лучше константы. Режим скрытого сигнала требует ρ > 0.";
}
function onPlot(e){
  const rect=$("graph").getBoundingClientRect();
  const f=((e.clientX-rect.left)*plotView/rect.width-plotX)/plotW;
  $("a").value=String(Math.round(2+48*Math.min(1,Math.max(0,f))));
  update();
}
build();
$("graph").addEventListener("pointerdown",e=>{$("graph").setPointerCapture(e.pointerId);onPlot(e)});
$("graph").addEventListener("pointermove",e=>{if($("graph").hasPointerCapture(e.pointerId))onPlot(e)});
$("a").oninput=$("r").oninput=update;
$("zero").onclick=()=>{hidden=false;update()};
$("hidden").onclick=()=>{hidden=true;update()};
$("reset").onclick=()=>{$("a").value=20;$("r").value=20;hidden=false;pick(3)};
window.addEventListener("resize",update);
update();
</script>
</body>
</html>
"""


def render() -> bytes:
    """Return a self-contained HTML page. No network or browser dependency."""
    return PAGE.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Write the standalone page")
    mode.add_argument("--check", action="store_true", help="Compare the existing page to its source")
    args = parser.parse_args()
    blob = render()
    if args.build:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(blob)
    if OUTPUT.read_bytes() != blob:
        raise ValueError("Envelope.html differs from its source")
    print("243 Envelope.html verified", len(blob), "bytes")


if __name__ == "__main__":
    main()
