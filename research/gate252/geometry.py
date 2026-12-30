"""Self-contained synthetic illustration of the fixed-level CycleBoost game."""
import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/252/Cycles.html"


ENGINE = r"""
"use strict";
const examples={
  mix:{parents:[[12,11,3,2,9],[16,3,13,10,5],[8,8,8,0,7],[24,11,14,16,10]],K:2},
  even:{parents:[[8,5,4,4,5],[8,5,4,4,5],[8,5,4,4,5],[8,5,4,4,5]],K:2},
  odd:{parents:[[8,5,4,4,5],[12,7,6,6,7],[24,13,12,12,13]],K:1}
};
const signs=[1,-1,-1,1], masks=[1,2,4,8,6], axisFee=2*Math.log(5), maxK=12;
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const dot=(x,y)=>sum(x.map((a,i)=>a*y[i]));
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
function stats(data,mask,l2){
  // Each of the four cells has q rows. Current logit 0, curvature 1/4.
  const [q,...p]=data;
  const flags=p.map((_,j)=>(mask>>j)&1);
  const k=dot(flags,signs), u=sum(flags)/4;
  const z=dot(flags,p)-u*sum(p), d=l2+q*u*(1-u);
  const lo=-Math.min(p[0],q-p[1],q-p[2],p[3]);
  const hi=Math.min(q-p[0],p[1],p[2],q-p[3]);
  const direction=z*k>0?-1:1;
  return {q,p,flags,k,z,d,lo,hi,direction,cap:direction<0?-lo:hi,
          gain:z*z/d,b0:z/d,spread:q/16};
}
function game(key,l2=6,mask=0){
  const list=examples[key].parents;
  const total=m=>sum(list.map(p=>stats(p,m,l2).gain));
  const scores=masks.map(total),offer=Math.max(...scores),nominee=masks[scores.indexOf(offer)];
  const chosen=mask||nominee;
  const axis=total(12),alternative=total(10);
  if(alternative>axis+1e-10)throw Error("Осевое правило изменилось");
  const rows=list.map(p=>stats(p,chosen,l2));
  const spread=sum(rows.map(r=>r.spread));
  return {key,l2,mask:chosen,rows,axis,alternative,nominee,offer,scores,
          nominal:total(chosen),k:rows[0].k,spread,budget:Math.ceil(Math.sqrt(spread))};
}
// Solve min sum w_i (t_i-r_i)^2 for 0<=t_i<=cap_i and sum t_i<=K.
function allocation(w,r,cap,K){
  const take=tau=>r.map((v,i)=>clamp(v-tau/w[i],0,cap[i]));
  let lo=0,hi=Math.max(...r.map((v,i)=>v*w[i]));
  if(sum(take(0))<=K)hi=0;
  else if(K)for(let it=0;it<56;it++){
    const mid=(lo+hi)/2;
    if(sum(take(mid))>K)lo=mid;
    else hi=mid;
  }
  return {t:K?take(hi):r.map(()=>0),tau:hi};
}
function integerGames(rows,b,K){
  // Every legal signed exchange allocation, including unused budgets.
  let fixed=Infinity,after=Infinity,first=[],second=[],count=0;
  const moves=Array(rows.length).fill(0);
  function visit(i,left,x,y){
    if(i===rows.length){
      count++;
      if(x<fixed){fixed=x;first=moves.slice()}
      if(y<after){after=y;second=moves.slice()}
      return;
    }
    const a=rows[i];
    for(let s=Math.max(-left,a.lo);s<=Math.min(left,a.hi);s++){
      moves[i]=s;
      const v=a.z+a.k*s;
      visit(i+1,left-Math.abs(s),x+b[i]*(2*v-a.d*b[i]),y+v*v/a.d);
    }
  }
  visit(0,K,0,0);
  return {fixed,after,first,second,count};
}
function solve(g,K){
  const {rows,k}=g, w=rows.map(a=>k*k/a.d), r=rows.map(a=>Math.abs(a.z/k));
  const {t,tau}=allocation(w,r,rows.map(a=>a.cap),K);
  const s=t.map((v,i)=>rows[i].direction*v);
  const b=rows.map((a,i)=>(a.z+k*s[i])/a.d);
  const worst=sum(rows.map((a,i)=>a.d*b[i]**2));
  const clean=sum(rows.map((a,i)=>b[i]*(2*a.z-a.d*b[i])));
  const oracle=integerGames(rows,b,K);
  const delta=Math.max(0,oracle.after-worst);
  const upper=allocation(w,w.map(()=>.5),w.map(()=>1),K).t;
  const bound=sum(w.map((v,i)=>v*upper[i]*(1-upper[i])));
  const classic=sum(w)/4;
  const rounding=sum(w.map((v,i)=>{const f=t[i]%1;return v*f*(1-f)}));
  if(Math.abs(oracle.fixed-worst)>1e-9||oracle.after+1e-9<worst||delta>rounding+1e-9||
     rounding>bound+1e-9||bound>classic+1e-9||sum(t)>K+1e-9||clean>g.nominal+1e-9)
    throw Error("Нарушена проверка игры");
  return {K,t,tau,s,b,w,worst,clean,spent:sum(t),oracle,delta,bound,classic,rounding,
          passed:worst>g.axis+axisFee+1e-10};
}
"""

PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CycleBoost · Как защитить парное условие</title>
<style>
:root{color-scheme:light;--text:#142f40;--muted:#4e6471;--sea:#006d65;--ink:#163952;--rose:#ad3919;--purple:#6646a8;--rule:#d8e2e5;--light:#eff4f6}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:#f2f6f7;font:14px/1.48 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
nav,main{max-width:1228px;margin:auto;padding-inline:clamp(12px,3vw,34px)}
header{background:#102e40;color:#fff}
nav,.line,.brand,.intro,.modes,.slider,.keys,.heading,.bar,.total,.comparison,.flow,.tabs{display:flex;align-items:center}
nav,.line,.intro,.slider,.heading,.bar,.comparison,.flow{justify-content:space-between}
nav{min-height:51px;gap:12px}
.brand{font-size:17px;font-weight:650;letter-spacing:-.3px;gap:10px}
nav a{font-size:13px;color:#dcf4f4;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3.2vw,38px);font-weight:655;letter-spacing:-.047em;line-height:1.13}
h2{font-size:19px;font-weight:650;letter-spacing:-.025em;line-height:1.26}
h3{font-size:14px}
p,small,summary span{color:var(--muted)}
p strong{color:var(--text)}
.intro{gap:20px;margin:21px 0 16px}
.intro p{max-width:690px;margin-top:8px;font-size:15px}
button,input,select{font:inherit;color:inherit}
button,summary,select,input[type=range]{cursor:pointer}
input[type=range]{accent-color:var(--sea);min-width:45px;height:24px;margin:0;flex:1}
button,.modes,select{background:white;border:1px solid #c6d6dc;border-radius:9px}
button{font-weight:600;line-height:1.3}
button:hover{background:#e5f4f2}
button[aria-pressed=true]{color:white;background:var(--ink);border-color:var(--ink)}
:focus-visible{outline:3px solid #1084bd;outline-offset:3px}
.reset{font-size:13px;border:0;text-decoration:underline;text-underline-offset:3px;padding:4px 6px}
.modes{padding:4px;gap:3px;flex-shrink:0;border-radius:12px}
.modes button{font-size:13px;padding:9px 13px;border:0}
.box,details{background:#fff;border:1px solid var(--rule);border-radius:16px;padding:18px 20px;min-width:0;box-shadow:0 2px 4px #16405004}
.controls{display:grid;grid-template-columns:1.05fr 1fr 1fr auto;gap:20px;align-items:center;padding-block:12px}
.controls label{display:flex;align-items:center;gap:10px;white-space:nowrap;font-weight:550}
.controls select{min-width:0;width:100%;padding:6px 7px;font-size:13px}
output{color:var(--sea);font-size:16px;font-weight:650;text-align:right;min-width:26px}
.heading{gap:9px;flex-wrap:wrap;margin-bottom:12px}
.chip{display:inline-block;font-size:12px;font-weight:600;padding:4px 8px;color:var(--ink);background:var(--light);border-radius:7px}
.chip.pass{background:#e2f5ef;color:var(--sea)}
.chip.stop{background:#fff0eb;color:var(--rose)}
.panels,.notes{display:grid;gap:14px;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);margin-top:14px}
.flow{gap:5px;margin:12px auto;max-width:455px}
.matrix{min-width:0;width:45%;text-align:center}
.matrix table{width:100%;margin-top:5px;border-spacing:3px;table-layout:fixed}
.matrix th,.matrix td{padding:2px;font-size:12px;text-align:center}
.matrix th{color:var(--muted);font-weight:500}
.matrix th:first-child{width:26%}
.matrix td{background:#eff3f5;border-radius:6px;font-size:16px;font-weight:600;border:1px solid transparent;height:34px}
.matrix td.r{background:#e2f4f0;border-color:#94cfc4;color:var(--sea)}
.matrix td.changed{box-shadow:inset 0 -3px var(--purple)}
.arrow{font-size:18px;color:var(--muted);text-align:center}
.arrow b{display:block;color:var(--purple);font-size:15px}
.tabs{gap:5px}
.tabs button{font-size:13px;border-radius:7px;padding:5px 9px}
.slider{gap:11px;font-size:13px;font-weight:550}
.slider output{color:var(--purple)}
#s{accent-color:var(--purple)}
small{font-size:13px}
.explain{font-size:13px;margin-top:9px}
#matters{margin-top:9px}
table{font-variant-numeric:tabular-nums}
.jump{border-collapse:collapse;width:100%;font-size:13px;text-align:right}
.jump td,.jump th{padding:6px;border-bottom:1px solid var(--rule);font-weight:450}
.jump th{font-size:12px;color:var(--muted)}
.jump td:first-child,.jump th:first-child{text-align:left}
.jump td button{font-size:13px;padding:5px 11px;min-width:39px}
.jump tr.chosen{background:#e9f4f2}
.jump td:last-child{font-weight:650}
.jump .change{color:var(--purple)}
.track{position:relative;background:#e8eff0;border-radius:4px;height:14px;margin:7px 0 4px}
.track i{position:absolute;height:100%;left:0;top:0;background:#b9c9d1;border-radius:4px}
.track b{position:absolute;height:64%;top:18%;left:0;border-radius:2px;background:var(--sea)}
.track em{height:20px;position:absolute;top:-3px;border-right:2px dashed #8a361e}
.stem{width:35%}
.keys{gap:6px 14px;flex-wrap:wrap;color:var(--muted);font-size:12px}
.key:before{content:"";display:inline-block;background:var(--color);height:3px;width:18px;vertical-align:middle;margin-right:6px;border-radius:2px}
.key.dashed:before{background:none;border-top:2px dashed var(--color);border-radius:0;height:0}
.total{gap:9px;align-items:stretch;margin-top:12px}
.metric{background:var(--light);border-radius:10px;flex:1;padding:9px 11px}
.metric.highlight{background:#e9f5f2}
.metric small{display:block;font-size:12px;line-height:1.3}
.metric strong{display:block;font-size:23px;letter-spacing:-.04em;font-weight:650}
.good{color:var(--sea)}
.ink{color:var(--ink)}
.rose{color:var(--rose)}
.violet{color:var(--purple)}
.plot{display:block;width:100%;height:207px;cursor:crosshair;margin-top:7px}
#result{font-size:15px;font-weight:600;margin-top:12px}
#comparison{font-size:14px;font-weight:600;margin-top:12px}
.meter{height:8px;background:#dce7ea;border-radius:6px;overflow:hidden;margin-top:9px}
.meter i{background:var(--purple);height:100%;display:block}
details{margin-top:14px}
summary{font-size:16px;font-weight:620}
summary span{font-size:13px;font-weight:400}
.notes{gap:22px}
.notes p+p{margin-top:9px}
footer{padding:16px 3px 22px;color:var(--muted);font-size:13px}
@media(max-width:1030px){
  .intro{align-items:flex-start;flex-direction:column;gap:12px}
  .box,details{padding:14px}
  .controls{gap:12px;grid-template-columns:1fr 1fr 1fr auto}
  .controls label{font-size:13px;gap:7px}
  .panels{grid-template-columns:minmax(0,1.16fr) minmax(0,1fr)}
  .jump td,.jump th{padding:4px}
  .metric strong{font-size:20px}
  .metric{padding:9px}
  h2{font-size:18px}
}
@media(max-width:850px){
  .controls{grid-template-columns:1fr 1fr}
  .reset{justify-self:end}
  .panels,.notes{grid-template-columns:minmax(0,1fr)}
  .notes{gap:12px}
  .flow{max-width:470px}
}
@media(max-width:560px){
  nav a{font-size:12px}
  .brand{font-size:15px}
  .controls{grid-template-columns:minmax(0,1fr) auto;gap:9px}
  .controls label{grid-column:span 2}
  .controls label[for=mask]{grid-column:auto}
  .controls label[for=mask] select{max-width:100%}
  h2{font-size:17px}
  .intro p{font-size:14px}
  .modes{width:100%;gap:2px}
  .modes button{font-size:12px;padding:9px 4px;flex:1}
  .jump td,.jump th{padding:4px 2px;font-size:12px}
  .jump td button{min-width:30px;padding:6px 7px}
  .stem{width:29%}
  .total{gap:6px}
  .metric{padding:8px 7px}
  .metric strong{font-size:19px}
  .metric small{min-height:32px}
  .matrix th,.matrix td{padding:0}
  .matrix th{font-size:11px}
  .matrix td{font-size:14px;height:29px}
  .tabs{gap:4px}
  .tabs button{padding:5px 8px}
}
@media(max-width:365px){
  .brand svg{display:none}
  .box,details{padding:12px}
  .tabs button{padding:5px 7px}
  .jump td,.jump th{font-size:11px}
  .metric strong{font-size:17px}
  .metric small{font-size:11px}
  .matrix table{border-spacing:2px}
  .matrix th{font-size:10px}
  .matrix td{font-size:13px}
  .arrow b{font-size:12px}
  .keys{gap:6px 10px}
}
</style></head>
<body>
<header><nav>
<div class="brand"><svg aria-hidden="true" width="27" height="27" viewBox="0 0 28 28"><path d="M4 5H23V24H4Z M4 5L23 24" fill="none" stroke="#90e6d7" stroke-width="1.7"/><g fill="#90e6d7"><circle cx="4" cy="5" r="3.3"/><circle cx="23" cy="24" r="3.3"/></g></svg>BoostPaths <span style="font-weight:400;color:#bed3dd">/ 252</span></div>
<a href="#math">Как это вычислено ↓</a></nav></header>
<main>
<div class="intro"><div>
<h1>Выдержит ли пара обмен меток?</h1>
<p>CycleBoost выбирает между разрезом по полю A и условием по двум полям A и B. Один обмен меняет четыре метки, сохраняя число единиц по обе стороны каждого порога. Все данные синтетические.</p>
</div>
<div class="modes" aria-label="Пример">
<button id="mix">Разные узлы</button><button id="even">4 равных</button><button id="odd">3 разных</button>
</div></div>
<section class="box controls" aria-label="Условия игры">
<label for="K">Бюджет K<input id="K" type="range" min="0" max="12" step="1" value="2"><output id="outK" for="K"></output></label>
<label for="reg">Штраф λ<input id="reg" type="range" min="1" max="16" step=".5" value="6"><output id="outReg" for="reg"></output></label>
<label for="mask">Условие<select id="mask">
<option value="0">Лучшее</option><option value="6">XOR</option><option value="1">Угол 00</option>
<option value="2">Угол 01</option><option value="4">Угол 10</option><option value="8">Угол 11</option>
</select></label>
<button class="reset" id="reset">Сбросить</button>
</section>
<section class="panels">
<div class="box">
<div class="heading"><h2>Пара против оси A</h2><span class="chip" id="decision"></span></div>
<div class="keys"><span class="key" style="--color:var(--sea)">Защищённый выигрыш</span><span class="key dashed" style="--color:var(--rose)">Ось и плата за пару</span></div>
<svg id="value" class="plot" role="img" aria-label="Гарантированный выигрыш и граница замены оси по бюджету обменов"></svg>
<div class="total">
<div class="metric"><small>Без защиты</small><strong id="nominal"></strong></div>
<div class="metric highlight"><small>С защитой</small><strong id="worst" class="good"></strong></div>
<div class="metric"><small>Ось и плата</small><strong id="axis" class="rose"></strong></div>
</div>
<div id="result" aria-live="polite"></div><p class="explain" id="rule"></p>
</div>
<div class="box">
<div class="heading"><h2>Как меняется таблица</h2><div class="tabs" id="tabs" aria-label="Выбрать родителя"></div></div>
<p class="explain" id="cells"></p>
<div class="flow" id="matrices"></div>
<div class="slider"><label for="s">Обмены s</label><input id="s" type="range" step="1"><output id="outS" for="s"></output></div>
<p class="explain" id="matters"></p>
<p class="explain">Ползунок обменов меняет только эту таблицу. В игре противник сам распределяет общий бюджет по узлам уровня.</p>
</div>
<div class="box">
<div class="heading"><h2>Какие скачки приходится уменьшить</h2><span class="chip" id="spent"></span></div>
<div class="keys"><span class="key" style="--color:#98aeb9">До защиты</span><span class="key" style="--color:var(--sea)">После</span>
<span class="key dashed" style="--color:var(--rose)">Общий порог τ</span></div>
<table class="jump" aria-label="Распределение обменов и величины скачков">
<thead><tr><th>Узел</th><th>z</th><th>d</th><th>s*</th><th>b*</th><th class="stem">Модуль k·b</th></tr></thead>
<tbody id="jumps"></tbody></table>
<p class="explain" id="spending"></p>
<p class="explain"><strong>Седло игры.</strong> Скачок b задаёт разницу приращений логита между правой и левой ветвями. Выбрав b* заранее, гарантируем защищённый выигрыш при любом допустимом наборе обменов. Дробные s* задают средние сдвиги при случайном выборе целых обменов.</p>
<p class="explain" id="check"></p>
</div>
<div class="box">
<div class="heading"><h2>Что даёт право ответить вторым</h2><span class="chip" id="tight"></span></div>
<div class="keys"><span class="key" style="--color:var(--purple)">Разрыв Δ</span><span class="key dashed" style="--color:var(--ink)">Точная верхняя граница</span></div>
<svg id="gap" class="plot" role="img" aria-label="Разрыв двух порядков игры и достижимая верхняя граница по бюджету"></svg>
<div id="comparison"></div><div class="meter" aria-hidden="true"><i id="fill"></i></div>
<p class="explain" id="answer"></p>
<p class="explain" id="advice"></p>
</div>
</section>
<details id="math"><summary>Формулы <span> · от таблицы к седловому решению</span></summary>
<div class="notes"><div>
<p><strong>Фиксированный уровень.</strong> В каждой клетке одного узла одинаковое число строк. Текущий логит нулевой, g = y − ½, h = ¼. Для правой ветви с долей массы a = H<sub>R</sub>/H имеем z = G<sub>R</sub> − aG и d = λ + H<sub>R</sub>(1 − a). G и H обозначают суммы g и h. Исходный скачок b = z/d. Матрицы заданы так, что A выигрывает у B или делит с ней первое место.</p>
<p>В порядке 00, 01, 10, 11 положительный обмен меняет числа единиц на (+1, −1, −1, +1). Сумма этих знаков в правой ветви даёт k. Для XOR k = −2, для угла k = ±1, для оси k = 0. Поэтому z меняется на ks. Нельзя забрать единицу из пустой клетки или положить её в заполненную.</p>
<p id="auto"></p>
</div><div>
<p><strong>Одна игра на уровень.</strong> Максимизируем по b минимум по целым s суммы 2b(z + ks) − db². Каждое слагаемое относится к своему родителю. Сумма |s| по всем родителям не превышает K. Множество допустимых дробных сдвигов при целом K совпадает с выпуклой оболочкой целых ходов. При фиксированных b зависимость от s линейная.</p>
<p>В седле достаточно минимизировать сумму (z + ks)²/d по дробным сдвигам. Пусть r = |z/k|, w = k²/d, C — число доступных обменов против исходного скачка. Берём t = min(C, max(0, r − τ/w)), s* = −sign(zk)·t и b* = (z + ks*)/d. При τ = 0 оставляем остаток бюджета, если он есть. Иначе выбираем τ так, чтобы сумма t равнялась K.</p>
<p>Числа на графике выражают удвоенный выигрыш квадратичной модели до умножения на темп обучения. В режиме «Лучшее» сначала сравниваем четыре угла и XOR без защиты. Защиту проверяем только для победителя, если он обходит ось с учётом платы. Здесь для наглядности игра вычисляется даже при отказе. Ручной выбор маски — отдельный сценарий.</p>
</div></div></details>
<details id="proof"><summary>Почему граница точна <span> · совместное округление</span></summary>
<div class="notes"><div>
<p>Теперь пусть противник первым выбирает целые обмены, а модель видит их и заново находит лучшие скачки. Её выигрыш равен минимуму суммы (z + ks)²/d уже по целым s. Разрыв Δ — превышение этого значения над седловым. Он неотрицателен.</p>
<p>Обозначим дробную часть t через f. Совместное округление к соседним целым сохраняет среднее каждой координаты и округляет общую сумму вниз или вверх без превышения K. Ожидаемая доплата к квадратичному минимуму равна Σ w f(1 − f). Лучший целый ход противника стоит не дороже этого среднего.</p>
</div><div>
<p>Точная граница для данных весов w и бюджета K равна максимуму Σ w x(1 − x) при 0 ≤ x ≤ 1 и Σ x ≤ K. Это та же задача распределения, если взять r = ½, C = 1. В примерах «4 равных» и «3 разных» для каждого узла |z/k| = ½. Нулевой целый ход уже оптимален, и граница достигается при любом K.</p>
<p>При m равных весах w положим q = min(K, m/2). Ответ равен wq(1 − q/m). Когда m нечётно и бюджет используется целиком, сумма f целая и все координаты не могут одновременно равняться ½. Если бюджет расходуется частично, это ограничение исчезает.</p>
<p id="hierarchy"></p></div></div></details>
<footer>Иллюстрация на искусственных данных. Проверяем один выбранный разрез при фиксированных прогнозах и составе узлов. Гарантия не распространяется на повторный поиск разрезов, последующие деревья или ошибку на новых данных.</footer>
</main>
<script>__ENGINE__
const get=id=>document.getElementById(id);
const fmt=(x,n=3)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",").replace("-","−");
const signed=x=>(x>0?"+":"")+fmt(x,0);
const write=(id,text)=>get(id).textContent=text;
const names={1:"Угол 00",2:"Угол 01",4:"Угол 10",8:"Угол 11",6:"XOR"};
const frames={};
let demo="mix",K=2,l2=6,mask=0,g,curve,v,node=0,move=0;
function chart(id,points,level,ink,alt){
  const element=get(id),width=Math.max(element.clientWidth,215),height=element.clientHeight;
  const left=width<355?40:48,right=width-13,top=12,bottom=height-36;
  const peak=Math.max(...points,...level)*1.1;
  frames[id]={width,left,right};
  const X=i=>left+i*(right-left)/maxK,Y=y=>bottom-(bottom-top)*y/peak;
  const text=(x,y,s,anchor="middle")=>'<text x="'+x+'" y="'+y+'" font-size="12" text-anchor="'+anchor+'" fill="#4e6471">'+s+'</text>';
  const stroke=(x,y,x2,y2,c,w,d="")=>'<line x1="'+x+'" x2="'+x2+'" y1="'+y+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>';
  const coords=vs=>vs.map((q,i)=>X(i)+","+Y(q)).join(" ");
  let svg="";
  for(let i=0;i<5;i++){
    const t=i*peak/4;
    svg+=stroke(left,Y(t),right,Y(t),"#dfe8eb",1)+text(left-7,Y(t)+4,i?fmt(t,peak<.25?3:peak<3?2:1):0,"end");
  }
  for(let i=0;i<=maxK;i+=(width<380?2:1))svg+=text(X(i),bottom+16,i);
  svg+=text((right+left)/2,height-3,"бюджет K");
  svg+='<polygon points="'+left+','+bottom+' '+coords(points)+' '+right+','+bottom+'" fill="'+ink+'" opacity=".075"/>';
  svg+='<polyline points="'+coords(points)+'" stroke="'+ink+'" stroke-width="2.8" fill="none" stroke-linejoin="round"/>';
  svg+='<polyline points="'+coords(level)+'" stroke="'+alt+'" stroke-width="1.9" fill="none" stroke-dasharray="6 4"/>';
  svg+=stroke(X(K),top,X(K),bottom,"#29465a",1.3,"3 3");
  for(let i=0;i<=maxK;i++){
    svg+='<circle cx="'+X(i)+'" cy="'+Y(points[i])+'" r="'+(K===i?5.8:3.4)+'" fill="'+ink+'" stroke="white" stroke-width="1.3"><title>K = '+i+' · '+fmt(points[i],5)+'</title></circle>';
  }
  element.setAttribute("viewBox","0 0 "+width+" "+height);element.innerHTML=svg;
}
function charts(){
  chart("value",curve.map(x=>x.worst),curve.map(()=>g.axis+axisFee),"#006d65","#ad3919");
  chart("gap",curve.map(x=>x.delta),curve.map(x=>x.bound),"#6646a8","#163952");
}
function matrix(title,p,a,after){
  let html='<div class="matrix"><h3>'+title+'</h3><table aria-label="'+title+'"><thead><tr><th>A ∖ B</th><th>0</th><th>1</th><th>Σ</th></tr></thead><tbody>';
  for(let j=0;j<2;j++){
    html+='<tr><th>'+j+'</th>';
    for(let i=2*j;i<2*j+2;i++){
      const cl=(a.flags[i]?"r":"")+(after&&move?" changed":"");
      html+='<td class="'+cl+'">'+p[i]+'</td>';
    }
    html+='<th>'+sum(p.slice(2*j,2*j+2))+'</th></tr>';
  }
  return html+'<tr><th>Σ</th><th>'+(p[0]+p[2])+'</th><th>'+(p[1]+p[3])+'</th><th>'+sum(p)+'</th></tr></tbody></table></div>';
}
function moveExample(s){
  const a=g.rows[node],lo=Math.max(-K,a.lo),hi=Math.min(K,a.hi);
  move=clamp(Math.round(s),lo,hi);
  const target=a.p.map((q,i)=>q+signs[i]*move);
  const input=get("s");
  input.min=lo;input.max=hi;input.disabled=lo===hi;input.value=move;
  write("outS",signed(move));
  write("cells","Узел "+(node+1)+". В каждой клетке "+a.q+(a.q===24?" строки.":" строк.")+
    " Показаны числа единиц. Зелёным выделена правая ветвь "+(g.mask===6?"XOR, где A и B различаются.":"условия «"+names[g.mask]+"»."));
  get("matrices").innerHTML=matrix("До",a.p,a,false)+'<div class="arrow"><b>'+signed(move)+'</b>→</div>'+matrix("После",target,a,true);
  write("matters",lo===hi?(K===0?"При нулевом бюджете метки остаются на месте.":
    "В узле есть заполненные или пустые клетки. Оба направления обмена закрыты."):
    "Суммы по краям сохраняются. При k = "+signed(g.k)+" величина z меняется с "+fmt(a.z,2)+" до "+fmt(a.z+g.k*move,2)+".");
}
function select(i){
  node=i;
  g.rows.forEach((a,j)=>{
    get("node"+j).classList.toggle("chosen",i===j);
    get("tab"+j).setAttribute("aria-pressed",i===j);
    get("pick"+j).setAttribute("aria-pressed",i===j);
  });
  const a=g.rows[i],d=Math.min(K,a.cap);
  moveExample(d?a.direction*Math.max(1,Math.round(v.t[i])):clamp(1,a.lo,a.hi));
}
function parents(){
  const peak=Math.max(...g.rows.map(a=>Math.abs(a.k*a.b0)));
  const size=x=>100*Math.abs(x)/peak+"%";
  get("tabs").innerHTML=g.rows.map((_,i)=>'<button aria-label="Узел '+(i+1)+'" id="tab'+i+'">'+(i+1)+'</button>').join("");
  get("jumps").innerHTML=g.rows.map((a,i)=>{
    const from=Math.abs(a.k*a.b0),to=Math.abs(a.k*v.b[i]);
    return '<tr id="node'+i+'"><td><button id="pick'+i+'" aria-label="Таблица узла '+(i+1)+'">'+(i+1)+'</button></td>'+
      '<td>'+fmt(a.z,2)+'</td><td>'+fmt(a.d,2)+'</td><td class="change">'+fmt(v.s[i])+'</td><td>'+fmt(v.b[i])+'</td>'+
      '<td title="'+fmt(from)+' → '+fmt(to)+'"><div class="track"><i style="width:'+size(from)+'"></i><b style="width:'+size(to)+
      '"></b><em style="left:'+size(v.tau)+'"></em></div></td></tr>';
  }).join("");
  g.rows.forEach((_,i)=>{get("pick"+i).onclick=get("tab"+i).onclick=()=>select(i)});
  write("spent","Расход "+fmt(v.spent,2)+" из "+K);
  const blocked=g.rows.map((a,i)=>Math.abs(a.k*v.b[i])>v.tau+1e-8?i+1:null).filter(Boolean);
  write("spending","Общий порог τ = "+fmt(v.tau)+". "+(blocked.length?
    "Выше него остаются узлы с исчерпанной возможностью сдвига ("+blocked.join(", ")+").":
    "При ненулевом сдвиге без упора в границу величина |k·b*| равна порогу."));
  write("check","Перебрано вариантов обмена по уровню — "+v.oracle.count+". Минимум при фиксированных b* равен "+fmt(v.oracle.fixed,5)+". Расхождение с седловым значением меньше 10⁻⁹.");
  select(node);
}
function show(k){
  K=clamp(Math.round(k),0,maxK);v=curve[K];
  get("K").value=K;write("outK",K);
  const manual=mask!==0;
  write("nominal",fmt(g.nominal,4));write("worst",fmt(v.worst,4));write("axis",fmt(g.axis+axisFee,4));
  get("decision").className="chip "+(v.passed?"pass":"stop");
  write("decision",(manual?"Вручную · ":"")+(v.passed?names[g.mask]:"Ось A"));
  const limit=g.axis+axisFee;
  write("result",names[g.mask]+(v.passed?" проходит с запасом ":" не проходит. До порога ")+fmt(Math.abs(v.worst-limit),4));
  const cross=curve.findIndex(c=>!c.passed);
  const hint=cross===0?"Уже при K = 0 плата не окупается.":cross<0?
    "При всех показанных K пара проходит.":"Начиная с K = "+cross+" остаётся ось.";
  write("rule",(manual?"Номинальный победитель — "+names[g.nominee]+". Показана выбранная вручную маска. ":"")+
    "Ось даёт "+fmt(g.axis)+", плата за пару равна "+fmt(axisFee)+". "+hint);
  const sharp=Math.abs(v.bound-v.delta)<1e-10;
  get("tight").className="chip "+(sharp&&K?"pass":"");
  write("tight",K===0?"Без обменов":sharp?"Граница достигнута":"Есть запас");
  write("comparison","Разрыв "+fmt(v.delta,5)+" ≤ "+fmt(v.bound,5));
  get("fill").style.width=(v.bound?100*Math.min(1,v.delta/v.bound):0)+"%";
  write("answer","Если сначала увидеть целые обмены, а затем выбрать скачки, гарантированный выигрыш составит "+
    fmt(v.oracle.after,5)+". При заранее выбранных скачках — "+fmt(v.worst,5)+".");
  write("advice",demo==="mix"?"Выберите «4 равных» или «3 разных», чтобы увидеть точную границу при любом K.":
    "В каждом узле половина шага обнуляет сигнал. Целый ход его либо сохраняет по модулю, либо усиливает.");
  write("hierarchy","При текущих настройках Δ ≤ оценка по дробным частям ≤ точная граница для K ≤ Σw/4. Подстановка даёт "+
    [v.delta,v.rounding,v.bound,v.classic].map(x=>fmt(x,5)).join(" ≤ ")+".");
  write("auto","При двух полях плата равна 2 ln 5. Для каждой клетки вычисляем H как сумму её кривизн. Вклад узла равен 1/(Σ 1/H) по четырём клеткам, то есть q/16 при q строках в клетке. При единичном радиусе берём корень из суммы вкладов всех узлов и округляем вверх. Для примера получается K = "+g.budget+". Ползунок задаёт K напрямую.");
  parents();charts();
}
function update(){
  g=game(demo,l2,mask);
  curve=Array.from({length:maxK+1},(_,k)=>solve(g,k));
  get("mask").value=mask;get("reg").value=l2;write("outReg",fmt(l2,1));
  show(K);
}
function setCase(which){
  demo=which;node=0;K=examples[demo].K;mask=0;l2=6;
  for(const key of Object.keys(examples))get(key).setAttribute("aria-pressed",key===demo);
  update();
}
for(const key of Object.keys(examples))get(key).onclick=()=>setCase(key);
get("reset").onclick=()=>setCase(demo);
get("K").oninput=e=>show(+e.target.value);
get("s").oninput=e=>moveExample(+e.target.value);
get("mask").onchange=e=>{mask=+e.target.value;update()};
get("reg").oninput=e=>{l2=+e.target.value;update()};
for(const id of ["value","gap"])get(id).onpointerdown=e=>{
  const {left,right,width}=frames[id],rect=get(id).getBoundingClientRect();
  show(maxK*((e.clientX-rect.left)*width/rect.width-left)/(right-left));
};
document.querySelector("nav a").onclick=()=>{get("math").open=true};
window.addEventListener("resize",charts);
window.CycleDemo={examples,stats,game,solve,allocation,setCase,show,select,moveExample,
  snapshot:()=>({demo,K,l2,mask,g,curve,v,node,move})};
setCase("mix");
</script></body></html>
"""


def render() -> bytes:
    return PAGE.replace("__ENGINE__", ENGINE).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Cycles.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as target:
            target.write(html)
        print("Created", OUTPUT.name)
    elif OUTPUT.read_bytes() != html:
        raise ValueError("Cycles.html differs from its generator")
    else:
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
