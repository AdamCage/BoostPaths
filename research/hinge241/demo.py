"""Write or verify the self-contained two-field interaction illustration for study 241."""
from argparse import ArgumentParser
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/241/Thresholds.html"


def render() -> bytes:
    """Return a deterministic UTF-8 page. All interactivity is local to the page."""
    return PAGE.encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Два порога и одно взаимодействие · BoostPaths 241</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e3e;--muted:#415b69;--line:#c8d7dc;--teal:#086654;--rust:#954225;
 --paper:#f8f8f4;--wash:#e6f1ed;--white:#fff}
body{margin:0 auto;padding:29px clamp(16px,3.8vw,52px) 40px;max-width:1310px;
 background:var(--paper);color:var(--ink);font:17px/1.48 "Segoe UI",Arial,sans-serif;
 font-variant-numeric:tabular-nums}
header,footer,.row,.legend,.actions,.toggle,.limits,.stats,.compact{display:flex;align-items:center}
header,footer,.row,.limits,.compact{justify-content:space-between}
header{border-bottom:2px solid;color:var(--teal);padding-bottom:11px;gap:12px}
header,.kicker{font-size:13px;font-weight:650;letter-spacing:1.55px;text-transform:uppercase}
header span:last-child{text-align:right}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;line-height:1.13;font-weight:400}
h1{font-size:clamp(36px,4.5vw,62px);letter-spacing:-.03em;margin:23px 0 11px}
h2{font-size:clamp(25px,2.4vw,31px);margin:0 0 15px}
h3{font-size:24px;margin:0 0 10px}
p,figure{margin:0}p+p{margin-top:11px}
.intro{max-width:86ch;font-size:clamp(17px,1.65vw,20px);color:var(--muted)}
.intro strong{color:var(--teal)}
button,input,summary{font:inherit;cursor:pointer}
button{border:1px solid #adbfbe;background:transparent;color:var(--ink);
 border-radius:7px;padding:8px 14px;font-weight:600;line-height:1.25;min-height:41px}
button:hover{background:#e5efeb}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}
:focus-visible{outline:3px solid #ac542f;outline-offset:3px}
.actions{margin:22px 0 17px;gap:8px;flex-wrap:wrap;font-size:15px}
.actions button:last-child{margin-left:auto;border-color:transparent;text-decoration:underline;
 text-underline-offset:4px;color:var(--muted)}
.actions button:first-child,.actions button:nth-child(2){border-color:var(--teal)}
.workspace{display:grid;grid-template-columns: minmax(244px,.92fr) minmax(325px,1.27fr) minmax(275px,1fr);
 border:1px solid var(--line);border-radius:14px;background:white}
.panel{min-width:0;padding:clamp(18px,2.1vw,30px)}
.controls,.picture{border-right:1px solid var(--line)}
.kicker{color:var(--teal);margin-bottom:10px;font-size:12px}
.controls hr{border:0;border-top:1px solid var(--line);margin:12px 0}
.control+.control{margin-top:6px}
.control label,.stats dt,.legend,.hint,figcaption,.limits,.small{font-size:15px}
.control label{font-weight:550}
.row{gap:6px}
.control output{color:var(--teal);min-width:60px;text-align:right;font-size:16px;font-weight:650}
.control input{width:100%;margin:0;display:block;height:28px;accent-color:var(--teal)}
.hint,figcaption,.small,.stats dt,footer{color:var(--muted)}
.hint{margin-top:8px}
.picture{text-align:center;padding:20px 11px 18px;display:flex;flex-direction:column;justify-content:center}
.toggle{margin:0 auto 4px;justify-content:center;gap:2px;background:#edf2f2;padding:3px;border-radius:8px}
.toggle button{border:0;font-size:14px;min-height:35px;padding:7px 10px}
#map{display:block;max-width:427px;margin:auto;width:100%;height:auto;overflow:visible}
#map text{font-family:"Segoe UI",Arial,sans-serif;font-weight:600}
.legend{font-size:14px;gap:13px;flex-wrap:wrap;justify-content:center;padding:0 5px}
.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;background:#7fc7b8;
 vertical-align:middle;margin:0 5px 2px 0}
.swatch.negative{background:#e8a68b}.swatch.neutral{background:#e4e9e9}
figcaption{margin:8px auto 0;max-width:35ch;padding-inline:5px;font-size:14px}
.result{background:#edf5f2;border-radius:0 14px 14px 0}
.large{font:normal clamp(40px,4.5vw,63px)/1.1 Georgia,serif;letter-spacing:-.04em;
 font-variant-numeric:tabular-nums;color:var(--teal);display:block;margin:10px 0}
.result h2{margin-bottom:5px}
.rail{height:12px;border-radius:5px;position:relative;margin:19px 0 8px;background:#cedcdb}
.band{position:absolute;height:100%;border-radius:5px;background:#288371}
.marker{position:absolute;top:-7px;transform:translateX(-50%);height:26px;width:5px;background:var(--ink);
 border-radius:3px;box-shadow:0 0 0 2px #edf5f2}
.limits{color:var(--muted);font-size:13px}
.interval{display:grid;grid-template-columns:1fr 1fr;margin:12px 0 14px;gap:10px}
.interval div{font-size:14px;color:var(--muted)}
.interval b{display:block;font-weight:650;font-size:21px;color:var(--ink)}
.stats{display:block;margin:7px 0 13px}
.stats div{padding:7px 0;border-top:1px solid #c9dbd5}
.stats dd{margin:0;font-weight:600;white-space:nowrap}
#insight{color:var(--teal);font-size:16px;line-height:1.4}
.below{display:grid;grid-template-columns:1fr 1fr;gap:clamp(20px,4vw,58px);margin:29px 0}
details{border-block:1px solid var(--line);padding:15px 0}
summary{font-weight:650;color:var(--teal);font-size:18px}
.math{font-family:Georgia,"Times New Roman",serif;font-size:1.08em}
.eq{display:block;line-height:1.6;margin:10px 0;color:var(--teal);overflow-wrap:anywhere}
.below p,details p{max-width:78ch}
footer{font-size:14px;gap:10px;padding-top:16px;flex-wrap:wrap}
.compact{display:none}
@media(max-width:1000px){
 .workspace{grid-template-columns:minmax(262px,.9fr) 1.1fr}
 .picture{border-right:none}
 .result{grid-column:1/-1;border-radius:0 0 14px 14px;display:grid;grid-template-columns:1fr 1fr;
  column-gap:38px;align-items:center;border-top:1px solid var(--line)}
 .interval{margin-bottom:0}
 .actions button:last-child{margin-left:0}
}
@media(max-width:690px){
 body{padding-top:18px;font-size:16px}
 header{font-size:11px;letter-spacing:.9px}
 .workspace,.result,.below{display:block}
 .controls{border-right:none;border-bottom:1px solid var(--line);padding-bottom:14px}
 .actions{display:grid;grid-template-columns:1fr 1fr;font-size:14px;gap:6px;margin-block:16px 8px}
 .actions button{padding:7px 4px;min-height:44px}
 .actions button:last-child{grid-column:1/-1;min-height:36px}
 .compact{display:flex;gap:6px;font-size:14px;padding:10px 4px;background:var(--paper);
  color:var(--teal);border-block:1px solid var(--line);margin:0 0 10px;z-index:2}
 .compact b{font-size:17px}
 .picture{padding-inline:6px}
 .below section+section{margin-top:22px}
 .toggle button{font-size:13px;padding:7px;min-height:39px}
 .interval{margin-bottom:16px}
 .legend{font-size:13px;gap:8px}
 .control input{height:32px}
 .control label{font-size:14px}
 .control output{font-size:15px}
 #insight{font-size:15px}
}
@media(max-width:690px) and (min-height:540px){.compact{position:sticky;top:0}}
@media print{body{padding:0}.actions,.compact{display:none}.workspace,.below{break-inside:avoid}
 *{print-color-adjust:exact}details{display:none}}
</style>
</head>
<body>
<header><span>BoostPaths</span><span>Исследование 241 · Теорема</span></header>
<main>
<h1>Два порога и одно взаимодействие</h1>
<p class="intro">Если порог по Y зависит от X, часть влияния Y неизбежно приходится на <strong>совместный эффект двух полей</strong>. Измените высоту скачков и посмотрите, как близко можно подойти к границам.</p>
<noscript>Для расчёта примера включите JavaScript в браузере.</noscript>
<div class="actions" role="group" aria-label="Примеры">
 <button data-preset="lower">Нижняя граница</button>
 <button data-preset="upper">Верхняя граница</button>
 <button data-preset="shared">Общий порог</button>
 <button data-preset="zero">Нулевые скачки</button>
 <button data-preset="reset">Вернуть исходные</button>
</div>
<div class="compact" aria-hidden="true"><b id="mini"></b><span id="miniBounds"></span></div>
<div class="workspace">
 <section class="panel controls" aria-label="Параметры">
  <div class="kicker">Геометрия</div>
  <h2>Где проходит порог</h2>
  <div class="control">
   <div class="row"><label for="pi">π · Ширина слева</label><output id="vpi" for="pi"></output></div>
   <input type="range" id="pi" min="0.01" max="0.99" step="any" value="0.42">
  </div>
  <div class="control">
   <div class="row"><label for="p1">p₁ · Выше порога слева</label><output id="vp1" for="p1"></output></div>
   <input type="range" id="p1" min="0.01" max="0.99" step="any" value="0.70">
  </div>
  <div class="control">
   <div class="row"><label for="p0">p₀ · Выше порога справа</label><output id="vp0" for="p0"></output></div>
   <input type="range" id="p0" min="0.01" max="0.99" step="any" value="0.28">
  </div>
  <hr>
  <div class="kicker">Значения листьев</div>
  <div class="control">
   <div class="row"><label for="d1">δ₁ · Скачок слева</label><output id="vd1" for="d1"></output></div>
   <input type="range" id="d1" min="-2" max="2" step="any" value="0.62">
  </div>
  <div class="control">
   <div class="row"><label for="d0">δ₀ · Скачок справа</label><output id="vd0" for="d0"></output></div>
   <input type="range" id="d0" min="-2" max="2" step="any" value="1.30">
  </div>
  <p class="hint">Под порогом прогноз равен нулю. Выше порога он равен скачку на этой стороне.</p>
 </section>
 <figure class="panel picture">
  <div class="toggle" role="group" aria-label="Что показано на карте">
   <button id="forecast" aria-pressed="true">Прогноз F</button>
   <button id="interaction" aria-pressed="false">Взаимодействие</button>
  </div>
  <svg id="map" viewBox="0 0 400 376" role="img" aria-label="Области прогноза по двум полям"></svg>
  <div class="legend"><span><i class="swatch negative"></i>Минус</span>
   <span><i class="swatch neutral"></i>Ноль</span><span><i class="swatch"></i>Плюс</span></div>
  <figcaption id="caption"></figcaption>
 </figure>
 <section class="panel result" aria-labelledby="outcome">
  <div>
   <div class="kicker">Доля J / T</div>
   <h2 id="outcome">Взаимодействие</h2>
   <output class="large" id="ratio" aria-live="polite"></output>
   <p class="small">Цветная полоса показывает все достижимые доли при этих порогах и ширине.</p>
   <div class="rail" aria-hidden="true"><div class="band" id="band"></div><div class="marker" id="marker"></div></div>
   <div class="limits" aria-hidden="true"><span>0 %</span><span>100 %</span></div>
   <div class="interval"><div>Минимум<b id="lo"></b></div><div>Максимум<b id="hi"></b></div></div>
  </div>
  <div>
   <dl class="stats">
    <div class="row"><dt>Весь эффект Y · T</dt><dd id="total"></dd></div>
    <div class="row"><dt>Только Y · T − J</dt><dd id="main"></dd></div>
    <div class="row"><dt>Совместно · J</dt><dd id="joint"></dd></div>
   </dl>
   <p id="insight" aria-live="polite"></p>
  </div>
 </section>
</div>
<div class="below">
 <section>
  <h3>Как читать карту</h3>
  <p>X и Y независимы и равномерны на отрезке от 0 до 1. Площадь области равна её вероятности. Слева от π бит A равен 1, справа — 0. На стороне A доля пространства над порогом равна p<sub>A</sub>.</p>
  <p>Кнопки границ сохраняют геометрию и подбирают скачки для точного равенства. На карте взаимодействия показан остаток после вычитания среднего и обоих главных эффектов. Средний квадрат остатка равен J.</p>
 </section>
 <section>
  <h3>Два дерева могут погасить эффект</h3>
  <p>Возьмём два дерева с единичными скачками и разными порогами слева и справа. Во втором дереве поменяем пороги местами. У каждого дерева есть взаимодействие, но их сумма зависит только от Y.</p>
  <p>Границы относятся к одному разбиению. Доля J / T измеряет часть полного эффекта Y в дисперсии прогноза. Она не характеризует качество прогноза на новых данных.</p>
 </section>
</div>
<details>
 <summary>Формулы и проверка границ</summary>
 <div class="below">
  <section>
   <h3>Разложение дисперсии</h3>
   <p class="math">A = 𝟙[X &lt; π], &nbsp; C = 𝟙[Y &gt; 1 − p<sub>A</sub>], &nbsp; F = δ<sub>A</sub>C.</p>
   <p>Любые константы, добавленные отдельно слева и справа, меняют только среднее и главный эффект X. Обозначим дисперсии индикаторов через v<sub>a</sub> = p<sub>a</sub>(1 − p<sub>a</sub>) и их ковариацию через c = min(p₀, p₁) − p₀p₁.</p>
   <span class="math eq">T = E Var(F | X) = (1 − π)δ₀²v₀ + πδ₁²v₁</span>
   <span class="math eq">J = π(1 − π)(δ₀²v₀ + δ₁²v₁ − 2δ₀δ₁c)</span>
   <p>При T = 0 отношение не определено. Границы на шкале по-прежнему описывают выбор ненулевых скачков.</p>
  </section>
  <section>
   <h3>Все возможные скачки</h3>
   <p>При T &gt; 0 доля J / T лежит между двумя значениями</p>
   <span class="math eq">(1 ± √<span style="text-decoration:overline">1 − 4π(1 − π)(1 − ρ²)</span>) / 2.</span>
   <p>Здесь ρ = c / √(v₀v₁) — корреляция двух пороговых индикаторов, вычисленных при одном Y. Сейчас <strong id="rho"></strong>, расстояние между порогами <strong id="distance"></strong>.</p>
   <p>Для равной ширины сторон и d = |p₀ − p₁| весь интервал лежит между d / (1 + d) и 1 / (1 + d). При симметричных порогах p₀ + p₁ = 1 и π = ½ обе оценки точны.</p>
  </section>
 </div>
</details>
</main>
<footer><span>BoostPaths · 241</span><span>Точный расчёт по площадям без моделирования выборки</span></footer>
<script>
"use strict";
(() => {
 const $ = id => document.getElementById(id);
 const keys = ["p0","p1","pi","d0","d1"];
 const initial = Object.fromEntries(keys.map(k => [k, Number($(k).value)]));
 let state = {...initial}, view = "forecast";
 const fmt = (x,k=2) => (Math.abs(x)<.5*10**(-k)?0:x).toFixed(k).replace(".",",").replace("-","−");
 const signed = (x,k=2) => (x>=.5*10**(-k)?"+":"")+fmt(x,k);
 const pct = x => x===null?"—":fmt(100*x,2)+" %";
 const mass = x => x===0?"0":x<.000005?"< 0,00001":fmt(x,5);
 const display = (id,text) => { $(id).textContent=text };
 function calculate({p0,p1,pi,d0,d1}) {
   const q=1-pi, v0=p0*(1-p0), v1=p1*(1-p1), d=Math.abs(p0-p1);
   const small=Math.min(p0,p1), large=Math.max(p0,p1);
   const c=small*(1-large), rho=Math.sqrt(c/(large*(1-small)));
   const gap=d/(large*(1-small)), sub=gap/(1+rho);
   const z0=d0*Math.sqrt(v0), z1=d1*Math.sqrt(v1);
   const T=q*z0*z0+pi*z1*z1;
   // Equivalent sums of squares avoid cancellation at either end of the range.
   const J=q*pi*(rho*(z0-z1)**2+sub*(z0*z0+z1*z1));
   const main=rho*(q*z0+pi*z1)**2+sub*((q*z0)**2+(pi*z1)**2);
   const hi=Math.min(1,(1+Math.hypot(q-pi,2*Math.sqrt(q*pi)*rho))/2);
   const lo=q*pi*gap/hi;
   const ratio=T===0?null:Math.min(1,Math.max(0,J/T));
   return {p0,p1,pi,d0,d1,v0,v1,c,d,rho,J,T,main,ratio,lo,hi};
 }
 function extreme(s,upper) {
   // Unit coordinates are the jumps multiplied by sqrt(branch mass * variance).
   const {pi,v0,v1,rho,hi}=s, q=1-pi, r=Math.sqrt(q*pi)*rho;
   let [a,b]=q>=pi?[hi-pi,r]:[r,hi-q];
   if(upper) [a,b]=[b,-a];
   a/=Math.sqrt(q*v0);
   b/=Math.sqrt(pi*v1);
   const scale=1.5/Math.max(Math.abs(a),Math.abs(b));
   return {d0:a*scale,d1:b*scale};
 }
 function draw(s) {
   const {p0,p1,pi,d0,d1}=s;
   const forecast=view==="forecast", left=50, top=35, span=300, right=left+span, bottom=top+span;
   const hinge=left+span*pi, L=top+span*p1, R=top+span*p0;
   const out=[];
   const text=(x,y,t,size=15,color="#172e3e",anchor="middle") =>
     out.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" text-anchor="'+anchor+'">'+t+'</text>');
   const line=(x,y,u,v,w,color="#172e3e",dash="") =>
     out.push('<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+color+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>');
   const cells=[];
   for(const a of [1,0]) {
     const x=a?left:hinge,w=a?hinge-left:right-hinge;
     const edges=forecast?[0,a?p1:p0,1]:[0,Math.min(p0,p1),Math.max(p0,p1),1];
     for(let i=1;i<edges.length;i++){
       const h=edges[i]-edges[i-1];
       if(h<=0) continue;
       const u=(edges[i]+edges[i-1])/2;
       const f0=u<p0?d0:0, f1=u<p1?d1:0;
       const difference=(f1-p1*d1)-(f0-p0*d0);
       const value=forecast?(a?f1:f0):(a?1-pi:-pi)*difference;
       cells.push({x,y:top+edges[i-1]*span,w,h:h*span,value});
     }
   }
   const peak=Math.max(1e-14,...cells.map(c=>Math.abs(c.value)));
   for(const {x,y,w,h,value} of cells){
     const fill=Math.abs(value)<1e-14?"#edf1f0":value<0?"#dc825f":"#4eaf9d";
     const opacity=Math.abs(value)<1e-14?1:.21+.58*Math.abs(value)/peak;
     out.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" fill-opacity="'+opacity+'"><title>'+signed(value,4)+'</title></rect>');
     if(h>21 && w>53) text(x+w/2,y+h/2+5,signed(value),w>=84 && h>=34?21:15);
   }
   if(!forecast && p1!==p0){
     line(left,R,hinge,R,1.2,"#446270","4 3");
     line(hinge,L,right,L,1.2,"#446270","4 3");
   }
   out.push('<rect x="50" y="35" width="300" height="300" fill="none" stroke="#718992"/>');
   line(hinge,top,hinge,bottom,2.3);
   line(left-5,L,hinge,L,2.3);
   line(hinge,R,right+5,R,2.3);
   text(18,21,"Y ↑",15);
   if(hinge-left>43) text((left+hinge)/2,23,"A = 1",15);
   if(right-hinge>43) text((hinge+right)/2,23,"A = 0",15);
   text(left-10,L+5,fmt(1-p1),15,"#086654","end");
   text(right+10,R+5,fmt(1-p0),15,"#086654","start");
   if(L-top>18) text(left-10,top+5,"1",14,"#415b69","end");
   if(bottom-L>18) text(left-10,bottom+5,"0",14,"#415b69","end");
   if(hinge-left>38) text(left,bottom+24,"0",14,"#415b69");
   if(right-hinge>38) text(right,bottom+24,"1",14,"#415b69");
   text(hinge,bottom+24,"π = "+fmt(pi),15,"#086654");
   text(395,bottom+24,"X",15,"#172e3e","end");
   $("map").innerHTML=out.join("");
   $("map").setAttribute("aria-label",(forecast?"Прогноз":"Остаток взаимодействия")+
     ". Слева от "+fmt(pi)+" порог "+fmt(1-p1)+", справа "+fmt(1-p0)+
     ". Значения сверху вниз сначала слева, затем справа. "+cells.map(c=>signed(c.value,4)).join(" · "));
   display("caption",forecast?"Подписи по бокам показывают пороги Y, числа внутри — прогноз.":
     (p0===p1?"Порог общий. Эффект определяется разностью скачков.":"Пунктир продолжает порог с другой стороны. Числа показывают остаток."));
 }
 function update(changes={},active="") {
   const next={...state};
   for(const [k,v] of Object.entries(changes)){
     if(!keys.includes(k)||!Number.isFinite(v)||v<Number($(k).min)||v>Number($(k).max))
       throw new RangeError("Недопустимый параметр "+k);
     next[k]=v;
   }
   state=next;
   const s=calculate(state);
   for(const k of keys){
     $(k).value=state[k];
     const val=k.startsWith("d")?signed(state[k],3):fmt(state[k]);
     display("v"+k,val);
     $(k).setAttribute("aria-valuetext",val);
   }
   for(const b of document.querySelectorAll("[data-preset]"))
     b.setAttribute("aria-pressed",String(b.dataset.preset===active && active!=="reset"));
   for(const k of ["ratio","lo","hi"]) display(k,pct(s[k]));
   display("mini","J / T  "+pct(s.ratio));
   display("miniBounds",fmt(100*s.lo,1)+" – "+fmt(100*s.hi,1)+" %");
   display("total",mass(s.T)); display("joint",mass(s.J)); display("main",mass(s.main));
   display("rho","ρ = "+fmt(s.rho,4)); display("distance","d = "+fmt(s.d,4));
   $("band").style.left=100*s.lo+"%";
   $("band").style.width=100*(s.hi-s.lo)+"%";
   $("marker").hidden=s.ratio===null;
   if(s.ratio!==null) $("marker").style.left=100*s.ratio+"%";
   let info;
   if(s.ratio===null) info="Оба скачка нулевые. Поле Y не влияет на прогноз, поэтому доля не определена.";
   else if(s.d===0) info=s.d0===s.d1?"Общий порог и одинаковые скачки. Прогноз зависит только от Y.":
     "При общем пороге возможна любая доля от 0 до 100 %. Сейчас её определяет разность скачков.";
   else if(Math.abs(s.ratio-s.lo)<1e-12) info="Достигнут минимум. При этих порогах полностью убрать взаимодействие можно лишь обнулив оба скачка.";
   else if(Math.abs(s.ratio-s.hi)<1e-12) info="Достигнут максимум. Противоположные скачки сильнее всего ослабляют главный эффект Y относительно полного.";
   else info="Пороги различаются на "+fmt(s.d)+". При любом ненулевом влиянии Y доля взаимодействия строго положительна.";
   display("insight",info);
   draw(s);
   return s;
 }
 function preset(name) {
   if(name==="lower"||name==="upper") return update(extreme(calculate(state),name==="upper"),name);
   if(name==="shared") return update({p0:.5,p1:.5,d0:1,d1:1},name);
   if(name==="zero") return update({d0:0,d1:0},name);
   if(name==="reset") { show("forecast"); return update(initial); }
   throw new RangeError("Неизвестный пример");
 }
 function show(name) {
   if(!["forecast","interaction"].includes(name)) throw new RangeError("Неизвестная карта");
   view=name;
   for(const id of ["forecast","interaction"]) $(id).setAttribute("aria-pressed",String(view===id));
   draw(calculate(state));
 }
 for(const b of document.querySelectorAll("[data-preset]")) b.addEventListener("click",()=>preset(b.dataset.preset));
 for(const id of ["forecast","interaction"]) $(id).addEventListener("click",()=>show(id));
 for(const k of keys){
   const input=$(k);
   input.addEventListener("input",()=>update({[k]:Math.round(Number(input.value)*100)/100}));
   input.addEventListener("keydown",ev=>{
     const dir={ArrowUp:1,ArrowRight:1,ArrowDown:-1,ArrowLeft:-1}[ev.key];
     if(!dir) return;
     ev.preventDefault();
     const val=(Math.round(state[k]*100)+dir*(ev.shiftKey?10:1))/100;
     update({[k]:Math.max(Number(input.min),Math.min(Number(input.max),val))});
   });
 }
 window.demo241=Object.freeze({get:()=>calculate(state),set:patch=>update(patch),preset,show});
 update();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the local HTML file")
    args = parser.parse_args()
    content = render()
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(content)
    if not OUTPUT.is_file() or OUTPUT.read_bytes() != content:
        raise SystemExit("241 Thresholds.html differs from render()")
    print("241 Thresholds.html OK")
