"""A self-contained GuardBoost example, using only twelve constructed observations."""

import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/247/Triangle.html"

# No dependencies on the DOM. All scores are differences of mean losses.
ENGINE = r"""
"use strict";
function logits(a,b){return [3*a,a,a,3*b,b,b]}
function worstIndices(z,k){
 return [0,1,2,3,4,5].filter(i=>z[i]>0).sort((i,j)=>z[j]-z[i]||i-j).slice(0,k);
}
function term(x){
 // log((1+exp(-x))/2), including small x
 return Math.log1p(.5*Math.expm1(-x));
}
function score(a,b,k){
 const z=logits(a,b),indices=worstIndices(z,k);
 const clean=z.reduce((s,v)=>s+term(v),0)/12;
 const extra=indices.reduce((s,i)=>s+z[i],0)/12;
 return {a,b,o:1-(a+b),z,indices,clean,extra,worst:clean+extra};
}
function optimum(k,edge=false){
 // Moving a fraction t from the anchor. Along a ray the attack scales with t.
 // Symmetry and convexity reduce the full triangle to a=b=t/2 in this example.
 const a=edge?1:.5,b=edge?0:.5,z=logits(a,b);
 const tax=worstIndices(z,k).reduce((s,i)=>s+z[i],0);
 const derivative=t=>z.reduce((s,v)=>s-v/(1+Math.exp(t*v)),tax);
 let l=0,r=1;
 if(derivative(0)>=0)r=0;
 else if(derivative(1)<=0)l=1;
 else for(let j=0;j<60;j++){
   const h=(l+r)/2;
   if(derivative(h)<0)l=h;else r=h;
 }
 return score(a*(l+r)/2,b*(l+r)/2,k);
}
// Fast equivalent for the image. Put u=max(a,b), v=min(a,b).
// The first three entries of each half are sorted, so only 3*v vs u is undecided.
function field(a,b,k){
 const u=Math.max(a,b),v=Math.min(a,b);
 const clean=term(3*u)+2*term(u)+term(3*v)+2*term(v);
 let sum=0;
 switch(k){
 case 1:sum=3*u;break;
 case 2:sum=3*u+Math.max(u,3*v);break;
 case 3:sum=4*u+Math.max(u,3*v);break;
 case 4:sum=5*u+3*v;break;
 case 5:sum=5*u+4*v;break;
 case 6:sum=5*u+5*v;break;
 }
 return (clean+sum)/12;
}
function weights(t,bshare){
 const a=t*(1-bshare),b=t*bshare;
 return [a,b];
}
function fromPlane(x,y){
 // Unit triangle with anchor (1/2,0), A (0,1), B (1,1).
 const t=Math.min(1,Math.max(0,y));
 return [t,t===0?.5:Math.min(1,Math.max(0,.5+(x-.5)/t))];
}
function toPlane(a,b){return [.5+(b-a)/2,a+b]}
"""


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GuardBoost · Треугольник смесей</title>
<style>
:root{color-scheme:light;--text:#142f40;--muted:#546977;--rule:#d8e2e8;--green:#006554;--red:#a13822;--blue:#174eae}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:#f1f5f7;font:14px/1.48 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:#112e3d;color:#fff}
nav,main{max-width:1220px;margin:auto;padding:0 clamp(16px,3vw,42px)}
nav,.group,.line,.brand,.controls,.legend,.bar,.stat,.formula,.heading,.presets{display:flex;align-items:center}
nav,.line,.bar,.heading{justify-content:space-between}
nav{height:50px}
.brand{font-size:17px;font-weight:650;gap:12px;letter-spacing:-.3px}
.brand span{border-left:1px solid #63808e;padding-left:13px;font-size:12px;letter-spacing:.04em;font-weight:500;color:#d7e5eb}
nav a{font-size:12.5px;color:#edfaf9;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,2.4vw,34px);line-height:1.15;letter-spacing:-.037em;font-weight:660}
h2{font-size:19px;line-height:1.25;letter-spacing:-.018em;font-weight:640}
h3{font-size:15px;line-height:1.32;font-weight:640}
p{color:#405a68}
.heading{margin:22px 0 17px;gap:12px 30px}
.heading p{max-width:700px;font-size:14.5px;line-height:1.48;margin-top:7px}
small,.small,.muted,.label{font-size:12.5px;color:var(--muted)}
.label{display:block;font-weight:560}
.kbox{flex:none;padding:9px 13px 10px;background:white;border-radius:11px;border:1px solid var(--rule)}
.group{gap:4px;margin-top:5px}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{border:1px solid #c8d6df;background:white;border-radius:7px;font-size:12.5px;line-height:1.28;padding:6px 11px;font-weight:550}
button:hover{background:#f1f6fc;border-color:#a0b7cf}
button:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #84ace5;outline-offset:3px}
.group button{width:33px;height:33px;padding:0;font-size:15px}
.group button[aria-pressed=true],button.strong{color:#fff;background:var(--blue);border-color:var(--blue)}
button.strong:hover{background:#113b86}
.card{background:#fff;border:1px solid var(--rule);border-radius:15px;box-shadow:0 2px 6px #1e324408}
.top{display:grid;grid-template-columns:1fr 1.07fr}
.left,.right,.lower{min-width:0;padding:17px 22px}
.left{border-right:1px solid var(--rule)}
.line{gap:5px 12px;flex-wrap:wrap}
.chip{padding:3px 8px;color:#355376;background:#edf3fa;border-radius:5px;line-height:1.5;font-size:12px;font-weight:600}
#map{display:block;width:100%;margin:1px auto 0;max-width:480px;aspect-ratio:500/326;touch-action:none;cursor:crosshair;user-select:none;position:relative}
canvas,#overlay{position:absolute;inset:0;width:100%;height:100%;display:block}
#overlay text{font-family:"Segoe UI",Roboto,Arial,sans-serif;font-size:14px;font-weight:600;fill:var(--text)}
#overlay text.corner{font-size:15px;font-weight:630}
.legend{gap:8px 17px;justify-content:center;flex-wrap:wrap;font-size:12px;color:#485d6b}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{width:12px;height:12px;border-radius:3px;border:1px solid #29445728;display:inline-block}
.point{border-radius:50%;border:3px solid #193149;background:white}
.diamond{width:10px;height:10px;transform:rotate(45deg);background:#1648b5}
.scale{display:flex;align-items:center;gap:11px;margin:6px auto 0;max-width:433px;font-size:11.5px;font-weight:570}
.scale i{height:7px;flex:1;background:linear-gradient(to right,#118f83,#bce6d9,#f2f6f7,#f3d9b4,#da8355);border-radius:20px;position:relative}
.scale i:before{content:"";position:absolute;top:-2px;bottom:-2px;width:1px;background:#546977;left:50%}
.good{color:var(--green)}.bad{color:var(--red)}
.weights{border:1px solid var(--rule);border-radius:10px;padding:8px 13px;margin:12px 0}
.wgrid,.filters,.rates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.wgrid div{text-align:center}
.wgrid b{display:block;font-size:17px;line-height:1.3;font-weight:630}
.wgrid div+div{border-left:1px solid var(--rule)}
#bar{display:flex;border-radius:5px;overflow:hidden;height:6px;margin:6px 0 2px}
#bar span:nth-child(1){background:#91a5b1}#bar span:nth-child(2){background:#167e79}#bar span:nth-child(3){background:#755ab9}
#wa{color:#096e6c}#wb{color:#6644a2}
.presets{gap:6px;flex-wrap:wrap}
.presets button{padding:6px 10px;flex:auto;white-space:nowrap}
.formula{gap:8px;justify-content:space-between;margin:9px 0 12px;background:#f2f6f9;padding:12px;border-radius:10px}
.formula div{flex:auto;text-align:center}
.formula b{display:block;font-size:clamp(17px,1.56vw,22px);font-weight:640;letter-spacing:-.012em}
.formula i{font-style:normal;color:var(--muted);font-size:17px;padding-top:13px}
#status{font-size:13px;color:#374d5a;margin:0 0 14px;min-height:37px}
.controls{gap:20px;margin-top:10px;margin-bottom:12px}
.controls label{display:block;flex:1;min-width:0;font-size:12.5px}
.controls output{font-weight:620;color:var(--blue)}
input{width:100%;height:20px;display:block;margin:5px 0 0;accent-color:var(--blue)}
.comparison{margin:8px 0 15px}
.cr{display:grid;grid-template-columns:1.28fr .96fr .86fr .86fr;gap:7px;text-align:right;font-size:13px;align-items:center;padding:7px 8px;border-bottom:1px solid #e6edf1}
.cr>:first-child{text-align:left}
.cr.head{font-size:11.5px;color:var(--muted);line-height:1.28;padding-top:5px}
.cr.highlight{background:#edf3fd;border-radius:6px;color:#1b4179;font-weight:580}
.note{padding:10px 12px;border-left:3px solid #0e8678;background:#edf8f5;border-radius:0 8px 8px 0;color:#204e4a;font-size:13px}
.lower{margin-top:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:13px}
.matrix{min-width:0;display:grid;grid-template-columns:74px repeat(6,minmax(0,1fr));align-items:center;gap:4px}
.cell,.keycell,.feature{display:flex;align-items:center;justify-content:center;min-height:28px}
.cell{border-radius:5px;color:#1d4358;background:#eff4f7;font-size:13px}
.keycell{color:var(--muted);font-size:11.5px}
.feature{font-size:12px;color:var(--muted);justify-content:flex-start}
.cell.mixed{font-weight:630;background:#e8effb;color:#254a88}
.cell.flipped{background:#fbe5d6;color:#9e3f24;font-weight:630;border:1px solid #f3cbad}
.matrix h3{grid-column:1/-1;margin-bottom:1px}
#witness{margin-top:13px;color:#324d5d;font-size:13px}
details{margin:17px 0;padding:10px 0 18px;border-top:1px solid #cedbe2}
summary{font-weight:600;list-style:none;padding:5px 0}
summary::-webkit-details-marker{display:none}
summary:after{content:"+";float:right;font-size:20px;font-weight:500;line-height:1}
details[open] summary:after{content:"−"}
.details{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:9px}
.details p{font-size:13px;margin:6px 0 13px}
.math{font-family:Cambria,Georgia,serif;font-size:16px;line-height:1.55;background:white;border:1px solid #d5e0e7;padding:8px 11px;border-radius:8px}
@media(max-width:1000px){
 .left,.right,.lower{padding:15px}
 .cr{font-size:12.5px;gap:5px}.matrix{grid-template-columns:63px repeat(6,minmax(0,1fr));gap:3px}
 .presets button{padding:6px 7px}.cell{font-size:12px}.group button{width:30px}
 .controls{gap:12px}.controls label{font-size:12px}
}
@media(max-width:840px){
 .hero{font-size:13px}.heading{align-items:flex-start;flex-direction:column;margin:15px 0}
 .kbox{padding:8px 11px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;width:100%;justify-content:space-between}
 .group{margin:0}.top{grid-template-columns:1fr}.left{border-right:0;border-bottom:1px solid var(--rule)}
 .grid,.details{grid-template-columns:1fr;gap:13px}
 .legend{font-size:12px}.formula b{font-size:19px}
 .wgrid b{font-size:16px}.heading p{font-size:13.5px}
 .matrix{grid-template-columns:73px repeat(6,minmax(0,1fr))}.cell{font-size:13px}
}
@media(max-width:500px){
 nav,main{padding:0 12px}.brand{gap:9px;font-size:16px}.brand span{font-size:11px;padding-left:9px}
 nav{height:44px}nav a{font-size:11px}.kbox{gap:6px;padding:9px 12px}.group{justify-content:space-between;width:100%}
 .group button{height:31px;width:12%;font-size:14px}
 .left,.right,.lower{padding:13px}.heading p{font-size:13px}
 .label,.small{font-size:12px}.weights{margin:9px 0;padding:7px}
 .legend{gap:6px 10px;font-size:11.5px}.presets{gap:4px}.presets button{font-size:12px}
 .cr{padding:7px 2px;gap:4px;font-size:12px;grid-template-columns:1fr .75fr .86fr .86fr}
 .cr.head{font-size:11px}.formula{gap:5px;padding:9px 5px}
 .formula b{font-size:16px}.formula .label{font-size:11px}.formula i{font-size:14px}
 .grid{gap:14px}.matrix{grid-template-columns:56px repeat(6,minmax(0,1fr))}
 .feature{font-size:11.5px}.cell{font-size:11.5px}.keycell{font-size:11px}
 #overlay text.corner{font-size:17px}.scale{font-size:11px}
}
@media(max-width:365px){
 .brand span{display:none}.formula b{font-size:14px}.cr{font-size:11.5px}.cr.head{font-size:10px}
 .presets{display:grid;grid-template-columns:1fr 1fr}.presets button:last-child{grid-column:1/-1}
 .left,.right,.lower{padding:10px}.cell{font-size:10.5px}
 .controls .line{gap:2px}.formula i{font-size:12px}
}
</style></head>
<body>
<header><nav>
 <div class="brand"><svg aria-hidden="true" width="32" height="28" viewBox="0 0 32 28">
 <path d="M16 3 2 25h28Z" fill="#58b9ab" stroke="#a9e3d8" stroke-width="1.5"/>
 <path d="M16 3v22" stroke="#d7f0ed" stroke-dasharray="3,2"/><circle cx="16" cy="19" r="3.1" fill="#fff"/></svg>
 GuardBoost <span>Исследование 247</span></div>
 <a href="#proof">К расчёту ↓</a>
</nav></header>
<main>
 <div class="heading">
  <div><h1>Когда смесь лучше каждого шага по отдельности</h1>
   <p>У опоры все логиты равны нулю. Модели A и B помогают на разных объектах. Посмотрим, что останется от выигрыша, если поменять местами несколько пар меток.</p>
  </div>
  <div class="kbox"><div class="line"><span class="label">Лимит обменов k</span><span class="small">из 6 пар</span></div>
   <div id="pairs" class="group" role="group" aria-label="Максимальное число обменов"></div>
  </div>
 </div>
 <noscript>Для расчёта на этой странице включите JavaScript. Подключение к сети не требуется.</noscript>
 <section class="card top">
  <div class="left">
   <div class="line"><h2>Треугольник весов</h2><span class="chip">12 искусственных строк</span></div>
   <p class="small">Перетащите точку или задайте веса ползунками.</p>
   <div id="map" role="img" aria-label="Карта изменения Log Loss при наихудшей допустимой разметке">
    <canvas id="heat" width="1000" height="652"></canvas>
    <svg id="overlay" viewBox="0 0 500 326">
     <path d="M250 36 L39 291 H461 Z" fill="none" stroke="#577384" stroke-width="1.5"/>
     <g id="mesh" stroke="#233f54" stroke-opacity=".18" stroke-width=".8"></g>
     <path d="M250 36 V291" stroke="#275693" stroke-width="1.3" stroke-dasharray="4,4"/>
     <path id="zero" stroke="#4e656a" stroke-width="1.2" stroke-dasharray="3 4" fill="none"/>
     <text class="corner" x="250" y="21" text-anchor="middle">Опора</text>
     <text class="corner" x="24" y="310" text-anchor="middle">A</text>
     <text class="corner" x="476" y="310" text-anchor="middle">B</text>
     <text x="250" y="317" text-anchor="middle">Поровну A и B</text>
     <g id="best"><path d="M0 -8 8 0 0 8 -8 0Z" fill="#1648b5" stroke="white" stroke-width="1.6"/></g>
     <g id="picked"><circle r="11" stroke="white" stroke-width="6" fill="transparent"/>
      <circle r="11" stroke="#153040" stroke-width="3.3" fill="transparent"/></g>
    </svg>
   </div>
   <div class="scale"><span class="good">Лучше опоры</span><i></i><span class="bad">Хуже опоры</span></div>
   <div class="legend"><span><i class="key point"></i>Выбор</span><span><i class="key diamond"></i>Оптимум</span><span>Цвет по худшей Δ</span></div>
   <div class="weights"><div class="wgrid">
    <div><span class="label">Опора</span><b id="wo"></b></div>
    <div><span class="label">Модель A</span><b id="wa"></b></div>
    <div><span class="label">Модель B</span><b id="wb"></b></div>
   </div><div id="bar" aria-hidden="true"></div></div>
   <div class="presets">
    <button id="mix" class="strong">К оптимуму</button>
    <button id="onlyA">Только A</button><button id="onlyB">Только B</button>
    <button id="half">A и B поровну</button><button id="anchor">Опора</button>
   </div>
  </div>
  <div class="right">
   <div class="line"><h2>Изменение Log Loss</h2><span class="chip" id="counter"></span></div>
   <p class="small">Средняя потеря смеси минус потеря опоры. Меньше лучше.</p>
   <div class="formula" aria-live="polite">
    <div><span class="label">Без обмена</span><b id="clean"></b></div>
    <i>+</i><div><span class="label">Надбавка</span><b id="extra"></b></div>
    <i>=</i><div><span class="label">Худшая Δ</span><b id="worst"></b></div>
   </div>
   <p id="status"></p>
   <div class="controls">
    <label><span class="line">Сумма весов A и B<output id="wt"></output></span>
     <input id="total" type="range" min="0" max="1" step=".001" aria-label="Сумма весов A и B"></label>
    <label><span class="line">Доля B в сумме<output id="share"></output></span>
     <input id="ratio" type="range" min="0" max="1" step=".001" aria-label="Доля B среди A и B"></label>
   </div>
   <h3>Лучшее достижимое при данном k</h3>
   <div id="compare" class="comparison" role="table" aria-label="Минимумы худшей разности"></div>
   <p id="note" class="note"></p>
  </div>
 </section>
 <section class="card lower">
  <div class="line"><h2>Какие метки меняются</h2><span class="small">Один из худших допустимых обменов для выбранной точки</span></div>
  <p class="small">В каждом столбце один объект. Строки A, B и «Смесь» содержат логиты. Новые метки одинаковы для смеси и опоры.</p>
  <div class="grid"><div class="matrix" id="pos"></div><div class="matrix" id="neg"></div></div>
  <p id="witness"></p>
 </section>
 <details id="proof" open>
  <summary>Почему оптимум лежит на линии равных весов A и B</summary>
  <div class="details">
   <div>
    <h3>Что делает один обмен</h3>
    <p>Меняем одну единицу на ноль и один ноль на единицу. Доли классов остаются прежними. Каждая строка участвует не более одного раза. Если логит смеси равен z, разность потерь строки относительно нулевой опоры равна</p>
    <div class="math">ℓ(z, y) − ℓ(0, y) = ln((1 + exp(z)) / 2) − yz.</div>
    <p>При замене 1 → 0 разность растёт на z. На исходных нулях все логиты нулевые. Поэтому к исходной средней разности прибавляется сумма k наибольших логитов исходных единиц, делённая на 12. У всех смесей эти логиты неотрицательны. При равенстве достаточно показать один вариант обмена.</p>
    <h3>Рёбра от опоры при k = 1</h3>
    <p>Если дать вес t только модели A, начальный наклон чистой разности равен −2,5 / 12. Обмен добавляет 3 / 12 к наклону. Итого +0,5 / 12. По выпуклости любой положительный шаг ухудшает худшую разность. То же верно для B.</p>
   </div>
   <div>
    <h3>Зачем соединять модели</h3>
    <p>При весах A и B по t / 2 наклон без обмена тот же. Но один обмен добавляет только 1,5 / 12. Итоговый наклон −1 / 12, так что малый шаг полезен даже в худшем случае.</p>
    <p>Для каждой разметки потеря выпукла по весам. Максимум сохраняет выпуклость. Перестановка A и B не меняет критерий, поэтому при фиксированной сумме весов их усреднение не повышает его. На медиане достаточно найти нуль производной делением отрезка пополам или взять конечную точку.</p>
    <h3>Границы примера</h3>
    <p>Эти 12 строк составлены вручную. Начальный лимит k = 1 выбран специально. При 12 строках правило исследования ⌊√n / 4⌋ дало бы 0. Прогнозы считаются фиксированными. Вывод касается именно этой выборки и допустимых обменов, без переобучения и без гарантии на новых данных.</p>
   </div>
  </div>
 </details>
</main>
<script id="engine">__ENGINE__</script>
<script>
"use strict";
const $=s=>document.getElementById(s);
const num=(v,d=5)=>(Math.abs(v)<.5*10**(-d)?0:v).toFixed(d).replace(".",",").replace("-","−");
const delta=v=>v!==0&&Math.abs(v)<.000005?(v>0?"+":"−")+Math.abs(v).toExponential(2).replace(".",","): (v>0?"+":"")+num(v);
const percent=v=>num(100*v,2)+" %";
const cls=v=>v<0?"good":v>0?"bad":"";
let k=1,best=optimum(1),edge=optimum(1,true),t=best.a+best.b,r=.5,drag=null;
const toXY=(x,y)=>[39+x*422,36+y*255];
const place=data=>"translate("+toXY(...toPlane(data.a,data.b)).join(",")+")";
function background(){
 const ctx=$("heat").getContext("2d"),im=ctx.createImageData(1000,652);
 const image=im.data;
 const white=[245,247,247],cool=[17,143,131],warm=[218,131,85];
 for(let j=72;j<=582;j++){
  const h=(j-72)/510;
  for(let i=Math.ceil(500-422*h);i<=500+422*h;i++){
   const b=h/2+(i-500)/844,a=h-b;
   const f=field(a,b,k),scale=Math.min(1,Math.sqrt(Math.abs(f)/.12));
   const dst=f<0?cool:warm,id=4*(1000*j+i);
   for(let c=0;c<3;c++)image[id+c]=white[c]+scale*(dst[c]-white[c]);
   image[id+3]=255;
  }
 }
 ctx.putImageData(im,0,0);
 let contour="";
 if(k===1){
  for(const sign of [-1,1]){
   for(let i=0;i<=200;i++){
     const v=i/200;
     let l=0,h=v/2;
     for(let q=0;q<32;q++){
       const m=(l+h)/2;
       if(field(v/2-m,v/2+m,k)<0)l=m;else h=m;
     }
     contour+=(i?"L":"M")+toXY(.5+sign*l,v).join(" ");
   }
  }
 }
 $("zero").setAttribute("d",contour);
 $("best").setAttribute("transform",place(best));
}
function comparison(){
 const head='<div class="cr head" role="row"><span>Область</span><span>Вес A + B</span><span>Без обмена</span><span>Худшая Δ</span></div>';
 const row=(s,d,hi=false)=>'<div role="row" class="cr'+(hi?" highlight":"")+'"><span>'+s+"</span><span>"+percent(d.a+d.b)+
  "</span><span>"+delta(d.clean)+'</span><b class="'+cls(d.worst)+'">'+delta(d.worst)+"</b></div>";
 $("compare").innerHTML=head+row("Опора → A",edge)+row("Опора → B",edge)+row("Вся область",best,true);
 document.querySelectorAll(".cr>*").forEach(e=>e.setAttribute("role",e.parentElement.classList.contains("head")?"columnheader":"cell"));
 $("note").textContent=k===0?
  "Без обменов полезны обе модели. Минимум достигается при равных долях A и B без опоры. Перейдите к k = 1 и сравните рёбра.":
  k===1?"На каждом ребре от опоры лучше остаться на месте. Смесь поровну распределяет максимальный логит между двумя объектами. Один обмен может затронуть только один из них.":
  "Двух обменов уже достаточно, чтобы затронуть оба пика. Минимум худшей разности достигается в опоре. Для сравнения выберите k = 1.";
}
function witness(d){
 const n=d.indices.length;
 for(const positive of [true,false]){
   const title=positive?"Исходные единицы":"Исходные нули",y=positive?1:0;
   const marked=i=>positive?d.indices.includes(i):i<n;
   let cells="<h3>"+title+"</h3>";
   function row(label,kind,fn,changed=false){
     cells+='<span class="feature">'+label+'</span>';
     for(let i=0;i<6;i++)cells+='<span class="'+kind+(changed&&marked(i)?" flipped":"")+'">'+fn(i)+"</span>";
   }
   row("Объект","keycell",i=>i+(positive?1:7));
   row("A","cell",i=>positive?[3,1,1,0,0,0][i]:0);
   row("B","cell",i=>positive?[0,0,0,3,1,1][i]:0);
   row("Смесь","cell mixed",i=>positive?num(d.z[i],3):0);
   row("Метка","cell",i=>marked(i)?y+" → "+(1-y):y,true);
   $(positive?"pos":"neg").innerHTML=cells;
 }
 const list=d.indices.map((i,j)=>(i+1)+" ↔ "+(7+j));
 $("witness").textContent=n?"Пары объектов "+list.join(", ")+". Надбавка к средней потере равна "+
    num(12*d.extra,5)+" / 12 ≈ "+num(d.extra,5)+". На шести исходных нулях все прогнозы совпадают с опорой.":
    k?"В выбранной точке обмены ничего не меняют. Нулевые по стоимости замены опущены.":
    "Сейчас обмены запрещены. Поставьте k = 1, чтобы увидеть изменённые метки.";
}
function renderPoint(){
 const d=score(...weights(t,r),k);
 $("picked").setAttribute("transform",place(d));
 for(const key of ["a","b","o"])$("w"+key).textContent=percent(d[key]);
 $("bar").innerHTML=[d.o,d.a,d.b].map(x=>'<span style="width:'+100*x+'%"></span>').join("");
 $("total").value=t;$("ratio").value=r;
 $("wt").textContent=percent(t);$("share").textContent=percent(r);
 $("counter").textContent="Обменов "+d.indices.length+" из "+k;
 for(const el of ["clean","extra","worst"]){
   $(el).textContent=el==="extra"?num(d.extra):delta(d[el]);
   $(el).title=String(d[el]);$(el).className=el==="extra"?"":cls(d[el]);
 }
 const outcome=d.worst<0?"Даже после обменов потеря ниже, чем у опоры.":
  d.worst>0?"При допустимой замене меток потеря выше, чем у опоры.":
  "Потеря совпадает с опорой.";
 const optimal=Math.abs(d.a-best.a)<1e-10&&Math.abs(d.b-best.b)<1e-10;
 $("status").textContent=(optimal?"Выбран оптимум. ":"")+
   (k===0&&d.worst<0?"Без обменов смесь выигрывает у опоры.":outcome)+
   (optimal?"":" До минимума по всей области "+num(Math.max(0,d.worst-best.worst))+".");
 $("map").setAttribute("aria-label","Опора "+percent(d.o)+", A "+percent(d.a)+", B "+percent(d.b)+
   ". Худшая разность "+delta(d.worst)+". Оптимум "+delta(best.worst)+".");
 witness(d);
}
function move(v,q){t=v;r=q;renderPoint()}
function reset(){move(best.a+best.b,.5)}
function change(next){
 k=next;best=optimum(k);edge=optimum(k,true);
 document.querySelectorAll("[data-k]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.k)===k));
 background();comparison();renderPoint();
}
function point(e){
 const rect=$("map").getBoundingClientRect();
 const x=((e.clientX-rect.left)*500/rect.width-39)/422,y=((e.clientY-rect.top)*326/rect.height-36)/255;
 const [v,s]=fromPlane(x,y);
 move(v,Math.abs(s-.5)<.008?.5:s);
}
function init(){
 let mesh="";
 for(let n=1;n<5;n++){
   const h=n/5;
   for(const [a,b] of [[[.5-h/2,h],[.5+h/2,h]],[[.5-h/2,h],[1-h,1]],[[.5+h/2,h],[h,1]]])
     mesh+='<path d="M'+toXY(...a).join(" ")+"L"+toXY(...b).join(" ")+'"/>';
 }
 $("mesh").innerHTML=mesh;
 $("pairs").innerHTML=Array.from({length:7},(_,i)=>'<button data-k="'+i+'" aria-label="Лимит обменов '+i+'">'+i+"</button>").join("");
 $("pairs").onclick=e=>{if(e.target.dataset.k!==undefined)change(Number(e.target.dataset.k))};
 $("total").oninput=e=>move(e.target.valueAsNumber,r);
 $("ratio").oninput=e=>move(t,e.target.valueAsNumber);
 $("mix").onclick=reset;$("onlyA").onclick=()=>move(1,0);$("onlyB").onclick=()=>move(1,1);
 $("half").onclick=()=>move(1,.5);$("anchor").onclick=()=>move(0,.5);
 $("map").onpointerdown=e=>{
  if(e.button!==0)return;
  drag=e.pointerId;$("map").setPointerCapture(drag);point(e);
 };
 $("map").onpointermove=e=>{if(drag===e.pointerId)point(e)};
 $("map").onlostpointercapture=()=>{drag=null};
 change(1);
}
init();
</script>
</body></html>
"""


def render() -> bytes:
    return PAGE.replace("__ENGINE__", ENGINE).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Triangle.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as handle:
            handle.write(html)
        print("Created", OUTPUT.name)
    elif OUTPUT.read_bytes() != html:
        raise ValueError("Triangle.html differs from its generator")
    else:
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
