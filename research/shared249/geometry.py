"""A portable, interactive illustration of SharedBoost on a fixed synthetic design."""

import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/249/Geometry.html"


# For each cell with 24 observations, list its count of positive labels.
# The same rows serve as one root or four exogenously assigned parents.
ENGINE = r"""
"use strict";
const EPS=1e-10,DEFAULT=2*Math.log(10),CODES=[1,2,4,8,6];
const modes=["shared","common","selective","scout"];
const sum=values=>values.reduce((s,n)=>s+n,0);
const indices=Array.from({length:8},(_,i)=>i);
const bit=(i,j)=>(i>>(2-j))&1;
const cells=[[1,0,4,4],[1,0,-4,4],[6,0,0,4],[2,4,-3,3]].map(([u,v,t,w])=>
  indices.map(i=>{
    const a=2*bit(i,0)-1,b=2*bit(i,1)-1,c=2*bit(i,2)-1;
    return 12+u*a+v*b-t*a*b-w*b*c;
  }));
function right(i,rule){
  return (rule.mask>>(2*bit(i,rule.a)+bit(i,rule.b)))&1;
}
function score(counts,n,rule){
  const at=indices.filter(i=>right(i,rule));
  const size=at.length*n,N=8*n;
  const s=size/N;
  const z=sum(at.map(i=>counts[i]-n/2))-s*(sum(counts)-N/2);
  const d=6+(.25+.05/Math.sqrt(768))*size*(1-s);
  return {q:z*z/d,jump:z/d};
}
function design(root){
  const data=root?[indices.map(i=>sum(cells.map(row=>row[i])))]:cells;
  const n=root?96:24;
  function rule(a,b,mask){
    const r={a,b,mask},scores=data.map(row=>score(row,n,r));
    return {...r,scores,total:sum(scores.map(s=>s.q))};
  }
  const axes=[0,1,2].map(j=>rule(j,j,12));
  const anchor=axes.reduce((a,b)=>a.total>=b.total?a:b);
  const pairs=[0,1,2].filter(j=>j!==anchor.a).flatMap(j=>CODES.map(m=>rule(anchor.a,j,m)));
  // Binary fields have one balanced cut. Other root XORs repeat anchored pairs.
  if(root){
    const rest=[0,1,2].filter(j=>j!==anchor.a);
    pairs.push(rule(rest[0],rest[1],6));
  }
  return {root,data,n,axes,anchor,pairs};
}
const levels=[design(false),design(true)];
function offer(level,rule,mode,fee,adopt){
  const fixed=mode==="common",per=fixed?0:adopt;
  const rows=rule.scores.map((q,i)=>{
    const anchor=level.anchor.scores[i];
    const joins=fixed?q.q>0:q.q>anchor.q+per;
    const gain=fixed||joins?q.q:anchor.q;
    return {i,joins,base:anchor.q,pair:q.q,gain,
      jump:fixed||joins?q.jump:anchor.jump,cost:joins?per:0};
  });
  const count=rows.filter(r=>r.joins).length;
  const gross=sum(rows.map(r=>r.gain)),paid=count*per;
  return {rule,rows,count,gross,paid,fee,net:gross-paid-fee};
}
function solve(root,mode,fee,adopt){
  const level=levels[+root],base=level.anchor.total;
  const options=mode==="shared"?[]:level.pairs.filter(q=>q.a===level.anchor.a||mode==="scout")
    .map(q=>offer(level,q,mode,fee,adopt));
  const rows=level.anchor.scores.map((q,i)=>({i,joins:false,base:q.q,pair:null,gain:q.q,jump:q.jump,cost:0}));
  let best={rule:level.anchor,rows,count:0,gross:base,paid:0,fee:0,net:base};
  for(const item of options)if(item.net>best.net+EPS)best=item;
  return {base,best,options};
}
function direct(root,mode,fee,adopt){
  // Enumerate all permitted memberships, independently of the positive-part formula.
  const level=levels[+root],m=level.data.length;
  let maximum=Math.max(...level.axes.map(r=>r.total)),tried=level.axes.length;
  if(mode!=="shared"){
    for(const rule of level.pairs){
      if(rule.a!==level.anchor.a&&mode!=="scout")continue;
      for(let bits=mode==="common"?(1<<m)-1:1;bits<(1<<m);bits++){
        let value=-fee;
        for(let i=0;i<m;i++)value+=((bits>>i)&1)?
          rule.scores[i].q-(mode==="common"?0:adopt):level.anchor.scores[i].q;
        tried++;
        maximum=Math.max(maximum,value);
      }
    }
  }
  return {maximum,tried};
}
"""

PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SharedBoost · Цена второго правила</title>
<style>
:root{color-scheme:light;--text:#142f40;--muted:#516979;--line:#d6e1e7;--teal:#026c60;--violet:#5d42af;--orange:#9a4a0d;--soft:#f1f5f8}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:#f2f6f7;font:14px/1.49 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
nav,main{max-width:1190px;padding-inline:clamp(12px,3vw,34px);margin:auto}
header{background:#102e40;color:#fff}
nav,.brand,.row,.pair,.switch,.toolbar,.control,.aside,.legend,.legend span,.formula,.tag,.heading,.summ,.preset,.keys{display:flex;align-items:center}
nav,.row,.control,.heading,.toolbar,.summ{justify-content:space-between}
nav{height:50px}
.brand{font-size:17px;font-weight:650;gap:11px;letter-spacing:-.3px}
nav a{font-size:13px;color:#cddde7;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,3.2vw,38px);font-weight:655;letter-spacing:-.042em;line-height:1.15}
h2{font-size:19px;font-weight:650;letter-spacing:-.022em;line-height:1.28}
h3{font-size:14px;font-weight:620}
p{color:#405f6e}
.heading{margin:22px 0 16px;gap:14px 28px}
.heading p{margin-top:7px;max-width:760px;font-size:14.5px}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{border:1px solid #c5d5df;background:white;border-radius:8px;font-size:13px;font-weight:570;padding:7px 12px}
button:hover{border-color:#819db1;background:#edf5fc}
button:focus-visible,summary:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #74abec;outline-offset:3px}
.switch{flex:none;padding:4px;border:1px solid var(--line);border-radius:11px;background:white}
.switch button{border:0;white-space:nowrap}
.switch [aria-pressed=true]{background:var(--text);color:white}
.card,.mode{background:white;border:1px solid var(--line);box-shadow:0 2px 6px #14364705;border-radius:15px;min-width:0}
.card{padding:18px 22px}
.toolbar{gap:15px 26px;padding-block:14px}
.control{font-size:13.5px;font-weight:590}
.box{flex:1}
output{color:#205ca1;font-size:15px;font-weight:650;padding-left:9px}
input{display:block;width:100%;margin:4px 0;accent-color:#19609a}
.preset{gap:6px;flex-wrap:wrap}
.preset button{font-size:12px;padding:7px 10px}
.preset [aria-pressed=true]{background:#e5f1ff;border-color:#94b2d8;color:#184d8e}
small,.small{font-size:12.5px;color:var(--muted)}
.modes{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:11px;margin:14px 0}
.mode{text-align:left;padding:13px 15px;line-height:1.32}
.mode[aria-pressed=true]{border-color:#265d9b;box-shadow:inset 0 0 0 1px #265d9b;background:#f8fbff}
.mode small{display:block;margin-top:3px;font-size:12px;font-weight:460}
.mode b{font-size:16px;letter-spacing:-.018em;font-weight:650}
.mode strong{font-size:20px;letter-spacing:-.025em;font-weight:650}
.summ{gap:2px;flex-wrap:wrap}
.tag{gap:6px;flex-wrap:wrap;margin-top:9px;font-weight:600;min-height:25px}
.pill{display:inline-block;font-size:12px;line-height:1.35;font-weight:620;color:var(--teal);background:#e2f5ee;padding:4px 8px;border-radius:6px}
.xor{color:var(--violet);background:#f0ebff}
.angle{color:var(--orange);background:#ffeedb}
.layout{display:grid;grid-template-columns:.94fr 1.06fr;gap:14px}
.row{flex-wrap:wrap;gap:6px 12px}
.row+p{margin-top:6px}
.title{display:inline-block;background:var(--soft);border-radius:6px;font-size:12px;padding:4px 8px;font-weight:600}
#map{display:block;width:100%;height:258px;margin:8px 0 0;touch-action:none;cursor:crosshair;user-select:none;overflow:visible}
#map text{font:12px "Segoe UI",Roboto,Arial,sans-serif;fill:var(--muted)}
.legend{justify-content:center;gap:7px 17px;font-size:12px;color:#405867;flex-wrap:wrap}
.legend span{gap:5px}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;background:#a5dbcc}
.legend span:nth-child(2) i{background:#cabcf9}
.legend span:nth-child(3) i{background:#fac792}
.legend span:nth-child(4) i{background:white;border:2px solid #143447;border-radius:50%}
.note{background:var(--soft);padding:10px 12px;border-radius:9px;font-size:13px;margin-top:13px;color:#294c5b}
.note strong{display:block;color:var(--text);margin-bottom:3px}
.formula{background:var(--soft);gap:5px;justify-content:space-around;border-radius:10px;margin:12px 0;padding:9px 5px}
.formula>span{text-align:center}
.formula b{display:block;font-size:19px;line-height:1.35;font-weight:640}
.formula i{font-style:normal;color:var(--muted);font-size:18px;padding-top:10px}
.formula small{display:block;font-size:12px}
.branch{display:grid;grid-template-columns:40px 72px 1.3fr 1fr 1fr .9fr;gap:10px;align-items:center;text-align:right;font-size:13px;padding:5px 2px;border-bottom:1px solid #e6ecef}
.branch>:nth-child(-n+3){text-align:left}
.branch.head{font-size:12px;color:var(--muted);padding-block:3px 6px}
.mini{display:grid;grid-template-columns:1fr 1fr;gap:2px}
.mini i{font-style:normal;font-weight:550;display:block;padding:1px 3px;text-align:center;border-radius:4px;background:#eef3f6;color:#677e8a;font-size:11.5px}
.mini i.live{background:var(--teal);color:white}
.mini i.live.xor{background:var(--violet)}
.mini i.live.angle{background:var(--orange)}
.tip{margin:9px 0 0;font-size:12.5px}
.check{margin:13px 0 0;color:#155f50;background:#eaf8f3;padding:10px 11px;font-size:13px;border-radius:9px}
.lower{margin-top:14px}
.lower p{max-width:970px;font-size:13.5px}
.list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 32px;margin-top:12px}
.option{display:grid;grid-template-columns:91px 1fr 50px 52px;align-items:center;gap:9px;min-height:32px;font-size:13px;padding:4px 0}
.option.head{color:var(--muted);font-size:12px;min-height:23px}
.option>:nth-last-child(-n+2){text-align:right}
.track{height:9px;background:var(--soft);position:relative;border-radius:4px}
.track i,.track b{position:absolute;height:100%;top:0;left:0;border-radius:4px;background:#bdcbd3}
.track .bar{background:#188674}.track .bar.xor{background:#8062d1}.track .bar.angle{background:#d37934}
.track b{height:15px;border-radius:0;top:-3px;background:#244356;width:1px}
details{margin:14px 0 24px}
summary{font-size:16px;font-weight:630}
.method{display:grid;grid-template-columns:1.05fr .95fr;gap:20px;margin-top:12px}
.method p{margin:0 0 9px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right}
th,td{border-bottom:1px solid var(--line);padding:5px}
th:first-child{text-align:left}
caption{text-align:left;font-weight:620;margin-bottom:8px}
code{font:13px/1.6 Consolas,monospace}
@media(max-width:1000px){
  .card{padding:15px}.toolbar{gap:16px}.heading{flex-wrap:wrap}.branch{grid-template-columns:35px 60px 1.1fr 1fr 1fr .9fr;gap:6px}
  .mode{padding:12px}.preset{max-width:263px}.preset button{flex:auto}
}
@media(max-width:840px){
  .layout,.method,.list{grid-template-columns:1fr}.toolbar{flex-wrap:wrap}.box{min-width:38%}.preset{max-width:none;flex-basis:100%}
  .modes{grid-template-columns:1fr 1fr}.list{gap:0}.branch{grid-template-columns:40px 72px 1.3fr 1fr 1fr .9fr}
  .list>div+div .head{display:none}.check{margin-top:10px}
}
@media(max-width:520px){
  nav{font-size:12px}.brand{font-size:15px;gap:6px}nav a{font-size:12px}
  .heading{margin-top:17px}.heading p{font-size:14px}.switch{width:100%}.switch button{flex:1}
  .card{padding:13px}.toolbar{gap:11px}.box{min-width:100%}.preset{display:grid;grid-template-columns:1fr 1fr}
  .mode{padding:10px;border-radius:11px}.mode b{font-size:14px}.mode strong{font-size:17px}
  .modes{gap:7px;margin:10px 0}.mode small{font-size:11.5px}.tag{gap:4px;margin-top:6px}
  .pill{font-size:11.5px;padding:4px 5px}.legend{gap:6px 11px}.legend span{gap:4px}
  .branch{grid-template-columns:23px 57px 1.1fr .8fr .85fr .85fr;gap:5px;font-size:12px}
  .branch.head{font-size:10.5px}.formula b{font-size:16px}.formula small{font-size:11px}.formula i{font-size:13px}
  .option{grid-template-columns:77px 1fr 43px 49px;gap:6px;font-size:12px}
}
@media(max-width:378px){
  .mode .summ{display:block}.mode strong{display:block}.mode{padding:9px}
  .branch{grid-template-columns:20px 46px 1.1fr .85fr .85fr .8fr;gap:3px;font-size:11.5px}
  .mini i{padding-inline:1px}.branch .pill{font-size:10px;padding-inline:3px}
  .formula{gap:2px}.formula b{font-size:14px}.formula small{font-size:10px}
}
</style></head>
<body>
<header><nav><div class="brand">
<svg viewBox="0 0 28 26" width="27" height="25" aria-hidden="true"><path d="M1 13H11V4H23M11 13V22H23" fill="none" stroke="#99b5cf" stroke-width="2.4"/><g fill="#a0e3ca"><rect x="17" y="0" width="7" height="7" rx="2"/><rect x="17" y="18" width="7" height="7" rx="2"/></g><rect x="0" y="9" width="7" height="7" rx="2" fill="#d4c6ff"/></svg>
SharedBoost</div><a href="#math">Опыт 249 · Как считать ↓</a></nav></header>
<main>
<section class="heading">
<div><h1>Когда стоит открыть второе правило?</h1>
<p>Порог A даёт лучший суммарный балл среди одиночных признаков. Окупится ли более сложная развилка? Меняйте цены и выбирайте режим, чтобы увидеть расчёт.</p></div>
<div class="switch" role="group" aria-label="Разбиение наблюдений">
<button id="parents">Четыре узла</button><button id="root">Один корень</button>
</div></section>
<section class="toolbar card" aria-label="Платы за правило">
<div class="box"><label class="control" for="fee">Открытие на уровне F <output id="f" for="fee"></output></label>
<input id="fee" type="range" min="0" max="40" step="any" value="4.605170185988092"></div>
<div class="box"><label class="control" for="adoption">Подключение узла P <output id="p" for="adoption"></output></label>
<input id="adoption" type="range" min="0" max="20" step=".1" value="2"></div>
<div class="preset" role="group" aria-label="Примеры">
<button data-preset="0">Исходные цены</button><button data-preset="1">Открыть за 1</button>
<button data-preset="2">Подключить за 10</button><button data-preset="3">Отказ от пары</button>
</div></section>
<div class="modes" role="group" aria-label="Режим для подробного разбора">
<button id="shared" class="mode"></button><button id="common" class="mode"></button>
<button id="selective" class="mode"></button><button id="scout" class="mode"></button>
</div>
<div class="layout">
<section class="card">
<div class="row"><h2>Карта решений</h2><span class="title" id="badge"></span></div>
<p class="small">Выберите точку на карте или переместите ползунки. Цвет показывает, какое правило выгоднее при этих ценах.</p>
<svg id="map" role="img" aria-label="Выбор правила при разных ценах" aria-describedby="hint"></svg>
<div class="legend"><span><i></i>Только A</span><span><i></i>XOR</span><span><i></i>Угол</span><span><i></i>Ваш выбор</span></div>
<div role="status" id="hint" class="note"></div>
</section>
<section class="card">
<div class="row"><h2 id="decision"></h2><span class="title" id="adopted"></span></div>
<div class="formula" id="formula"></div>
<div class="branch head"><span>№</span><span>Сетка</span><span>Правило</span><span>За A</span><span>Балл</span><span>Скачок</span></div>
<div id="nodes"></div>
<p class="tip" id="truth"></p>
<p class="tip">В столбце «Балл» показан выигрыш до оплаты. Скачок — разность логитов правой и левой ветвей до умножения на темп обучения.</p>
<div id="check" class="check"></div>
</section>
</div>
<section class="card lower">
<div class="row"><h2>Все предложения</h2><span id="anchor" class="title"></span></div>
<p id="scope"></p>
<div id="options" class="list"></div>
</section>
<details id="math" class="card">
<summary>Данные и алгоритм расчёта</summary>
<div class="method">
<div>
<p>Рассматриваем 768 синтетических наблюдений. A, B и C — двоичные результаты пороговых проверок. В каждом заданном узле по 24 строки на каждую тройку битов. Те же строки можно объединить в один корень. Это две фиксированные задачи выбора разреза. Предыдущие уровни дерева здесь не подбираются.</p>
<p>Половина меток в каждом узле равна единице. У всех строк до разделения прогноз ½. Для правила с долей правой ветви s в узле из n строк обозначим через z число единиц справа за вычетом половины размера правой ветви. При штрафе на логит из опыта 249 знаменатель равен <code>6 + (¼ + 0,05 / √768) × n × s × (1 − s)</code>. Скачок равен z, делённому на этот знаменатель. Балл Q равен скачку, умноженному на z. Это удвоенный выигрыш квадратичной модели одного шага.</p>
<p>Угол 11 направляет вправо только строки с обеими единицами. Остальные три угла выделяют по одной другой комбинации. XOR отправляет вправо строки, где биты различны. Здесь у всех разрезов не менее восьми строк в каждом потомке. Нулевой балл допускает остановку.</p>
</div><div>
<table><caption>Число единиц в каждой группе из 24 строк</caption><thead><tr><th>ABC</th><th>Узел 1</th><th>Узел 2</th><th>Узел 3</th><th>Узел 4</th></tr></thead><tbody id="counts"></tbody></table>
<p class="small" style="margin-top:11px">В исходной настройке для трёх признаков F = 2 ln 10, P = 2. У scout среди трёх наиболее сбалансированных порогов возможны три XOR. Два уже входят в основной поиск, поэтому добавляется один новый кандидат. При такой размерности плата за открытие совпадает для обоих поисков.</p>
</div></div>
<p>У selective для каждой пары суммируем положительные части <code>Q(пара) − Q(A) − P</code> по узлам. Пару с самой большой суммой открываем, если эта сумма больше F. При равенстве с базовым вариантом сохраняем A. У common цена P отсутствует, а при выборе пары отказаться от замены в пользу A в отдельном узле нельзя.</p>
<p style="margin-top:8px">Проверка перебором охватывает три оси, затем разрешённые пары и составы участников. При замене оси нужен выигрыш свыше 10⁻¹⁰. Вычисления ведутся до округления для вывода. Карта построена по значениям P с шагом 0,1. Пример не измеряет качество прогноза на новых данных.</p>
</details>
</main>
<script>
__ENGINE__
const $=id=>document.getElementById(id);
const fmt=(x,n=2)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",").replace("-","−");
const letter=j=>"ABC"[j];
const kind=r=>r.mask===12?"axis":r.mask===6?"xor":"angle";
const label=r=>r.mask===12?letter(r.a):r.mask===6?letter(r.a)+" ⊕ "+letter(r.b):
  letter(r.a)+letter(r.b)+" = "+Math.log2(r.mask).toString(2).padStart(2,"0");
const shades={axis:"#d9f1ea",xor:"#ded6fc",angle:"#ffdcba"};
const pigment={axis:"#006452",xor:"#5736b2",angle:"#93410a"};
const pill=r=>'<span class="pill '+kind(r)+'">'+label(r)+'</span>';
const captions={shared:"Единый порог",common:"Одна замена для всех",selective:"Узлы решают по отдельности",scout:"Ещё один XOR в корне"};
const presets=[[DEFAULT,2],[1,2],[DEFAULT,10],[35,14]];
let root=false,mode="selective",drag=null,fee=DEFAULT,adopt=2;
let current,level,mapFrame;
function panel(){
  const target=current.best,rule=target.rule;
  const joint=rule.mask!==12;
  const fixed=mode==="common",limited=mode==="shared";
  const eligibility=level.data.length;
  $("decision").textContent=joint?"Выбрано "+label(rule):"Остаётся порог A";
  $("adopted").textContent="С парой "+target.count+" из "+eligibility;
  const unit=(name,n)=>'<span><small>'+name+'</small><b>'+fmt(n)+'</b></span>';
  $("formula").innerHTML=unit("До оплаты",target.gross)+"<i>−</i>"+unit("Открытие",target.fee)+
    "<i>−</i>"+unit("За узлы",target.paid)+"<i>≈</i>"+unit("Итог",target.net);
  const a=rule.a,b=joint?rule.b:1;
  $("nodes").innerHTML=target.rows.map(r=>{
    const action=r.joins?rule:level.anchor;
    let grid="";
    for(let i=0;i<4;i++){
      const group=indices.filter(t=>bit(t,a)*2+bit(t,b)===i);
      const n=sum(group.map(t=>level.data[r.i][t]));
      const active=right(group[0],action);
      grid+='<i class="'+(active?"live "+kind(action):"")+'" title="'+letter(a)+' = '+(i>>1)+', '+letter(b)+' = '+(i&1)+(active?" → вправо":" → влево")+'">'+n+'</i>';
    }
    return '<div class="branch"><b>'+(r.i+1)+'</b><span class="mini">'+grid+'</span><span>'+pill(action)+
      '</span><span>'+fmt(r.base)+'</span><b>'+fmt(r.gain)+'</b><span>'+(r.jump>0?"+":"")+fmt(r.jump)+'</span></div>';
  }).join("");
  $("truth").textContent="Строки миниатюр задаёт "+letter(a)+", столбцы — "+letter(b)+". Порядок от 0 к 1. В ячейке указано число единиц из "+(2*level.n)+
    " меток. Цветные ячейки уходят вправо.";
  const check=direct(root,mode,fee,adopt);
  if(Math.abs(check.maximum-target.net)>1e-8)throw Error("Перебор и поиск дали разные оценки");
  $("check").innerHTML="<strong>Перебор подтверждает итог "+fmt(check.maximum)+".</strong> Число проверенных вариантов с учётом трёх осей — "+check.tried+".";
  const chosen=target.rows.filter(x=>x.joins).map(x=>x.i+1);
  let note;
  if(limited)note="Обе цены не влияют на shared. Выбирается лучший порог по сумме баллов за весь уровень. У каждого узла свой скачок.";
  else if(fixed)note="В common подключение бесплатно. "+(joint?"При этой цене одну пару можно применить ко всем узлам.":"Одна замена для всех не покрывает плату за открытие.");
  else if(root&&mode==="scout")note=joint&&rule.a!==level.anchor.a?
    "Поиск в корне обнаружил XOR без A. Разрешение отбросить исходный порог добавило "+fmt(target.net-current.base)+" балла после обеих плат.":
    "В корне учтён и XOR без A. С учётом плат он не приносит строгого улучшения.";
  else if(root)note="Здесь все пары обязаны включать A. Перейдите к scout, чтобы проверить B ⊕ C без этой привязки.";
  else note=(mode==="scout"?"Ниже корня scout повторяет selective. ":"")+
    (joint?(chosen.length===1?"Пару принимает узел ":"Пару принимают узлы ")+chosen.join(", ")+". Выигрыш сверх порога A после обеих плат равен "+fmt(target.net-current.base)+".":
    "Сумма выгод узлов после платы за подключение не превышает цену открытия. Везде остаётся A.");
  const limit=solve(root,mode,0,adopt).best.net-current.base;
  const headline=limited?"Одна ось на весь уровень":limit>EPS?
    "Предел выгодной цены открытия ≈ "+fmt(limit):"Даже бесплатное открытие не улучшает балл";
  $("hint").innerHTML="<strong>"+headline+"</strong>"+note;
  $("anchor").textContent="Пороги · "+level.axes.map(r=>label(r)+" "+fmt(r.total)).join("   /   ");
  $("scope").textContent=limited?"Сравниваем суммы независимых выигрышей по трём общим порогам. Ни одна пара в этом режиме не рассматривается.":
    "Черта отмечает балл порога A. Для каждой пары показан итог при её открытии с учётом всех плат. Если подключений нет, вычитается только F. Длина полосы равна положительной части итога.";
  const candidates=limited?level.axes.map(r=>({rule:r,net:r.total,count:0})):
    [{rule:level.anchor,net:current.base,count:0},...current.options];
  const max=Math.max(...candidates.map(i=>i.net),1);
  const split=Math.ceil(candidates.length/2);
  const table=group=>'<div><div class="option head"><span>Разрез</span><span>Балл</span><span>Узлы</span><span>Итог</span></div>'+
    group.map(o=>'<div class="option"><span>'+pill(o.rule)+'</span><span class="track"><i class="bar '+kind(o.rule)+
      '" style="width:'+Math.max(0,100*o.net/max)+'%"></i><b style="left:'+(100*current.base/max)+'%"></b></span><span>'+
      (o.rule.mask===12?"—":o.count)+'</span><span>'+fmt(o.net)+'</span></div>').join("")+'</div>';
  $("options").innerHTML=table(candidates.slice(0,split))+table(candidates.slice(split));
}
function graph(){
  const svg=$("map"),w=Math.max(246,svg.getBoundingClientRect().width),h=258;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  const l=28,r=w-12,t=22,b=h-43;
  const X=p=>l+p/20*(r-l),Y=f=>b-f/40*(b-t);
  mapFrame={w,h,l,r,t,b};
  const text=(x,y,s,align="start",style="")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" style="'+style+'">'+s+'</text>';
  const line=(x,y,x2,y2,c,more="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" '+more+'/>';
  let plot='<rect x="'+l+'" y="'+t+'" width="'+(r-l)+'" height="'+(b-t)+'" fill="'+shades.axis+'"/>';
  let seg=[],area="";
  // Exact scores for all 201 selectable adoption prices. The filled intervals
  // summarize the winner for a comparison against every opening fee.
  if(mode!=="shared"){
    for(let i=0;i<=200;i++){
      const sol=solve(root,mode,0,i/10),best=sol.best;
      const s=kind(best.rule);
      const left=X(Math.max(0,(i-.5)/10)),right=X(Math.min(20,(i+.5)/10));
      const y=Y(best.net-sol.base);
      if(s!=="axis"){
        const corner=left+","+y;
        if(area!==s){
          if(area)plot+=" L"+left+","+b+' Z" fill="'+shades[area]+'"/>';
          area=s;plot+='<path d="M'+left+","+b+" L"+corner;
        }else plot+=" L"+corner;
        plot+=" H"+right;
        seg.push(X(i/10)+","+y);
      }else if(area){
        plot+=" L"+left+","+b+' Z" fill="'+shades[area]+'"/>';
        area="";
      }
    }
    if(area)plot+=" L"+r+","+b+' Z" fill="'+shades[area]+'"/>';
  }
  for(const f of [0,10,20,30,40]){
    plot+=line(l,Y(f),r,Y(f),"#587986",'opacity=".17"')+text(l-6,Y(f)+4,f,"end");
  }
  for(const p of [0,5,10,15,20]){
    plot+=line(X(p),t,X(p),b,"#587986",'opacity=".17"')+text(X(p),b+17,p,"middle");
  }
  if(seg.length)plot+='<polyline points="'+seg.join(" ")+'" fill="none" stroke="#405570" stroke-width="1.5"/>';
  plot+=text(l,13,"Открытие F")+text((l+r)/2,h-4,"Подключение P","middle");
  const x=X(adopt),y=Y(fee);
  function name(px,py,s,k){
    if(Math.abs(x-X(px))<37&&Math.abs(y-Y(py))<20)return;
    plot+=text(X(px),Y(py)+4,s,"middle","font-size:13px;font-weight:650;fill:"+pigment[k]);
  }
  name(15,31,"A","axis");
  if(mode==="scout"&&root)name(9,12,"B ⊕ C","xor");
  else if(!root&&["selective","scout"].includes(mode)){
    name(3,13,"A ⊕ B","xor");
    if(w>365)name(12,2.4,"11","angle");
  }
  plot+=line(l,y,x,y,"#173346",'stroke-dasharray="4 3"')+line(x,y,x,b,"#173346",'stroke-dasharray="4 3"');
  plot+='<circle cx="'+x+'" cy="'+y+'" r="7" stroke="white" stroke-width="2" fill="#163249"/>'+
    '<circle cx="'+x+'" cy="'+y+'" r="2.8" fill="white"/>';
  svg.innerHTML=plot;
  svg.setAttribute("aria-label","Карта выбора "+mode+". F "+fmt(fee)+", P "+fmt(adopt,1)+". Решение "+label(current.best.rule));
}
function update(){
  fee=$("fee").valueAsNumber;adopt=$("adoption").valueAsNumber;
  level=levels[+root];
  $("f").textContent=fmt(fee);$("p").textContent=fmt(adopt,1);
  $("parents").setAttribute("aria-pressed",!root);$("root").setAttribute("aria-pressed",root);
  $("badge").textContent=mode+(root?" · корень":" · 4 узла");
  document.querySelectorAll("[data-preset]").forEach(b=>{
    const [f,p]=presets[+b.dataset.preset];
    b.setAttribute("aria-pressed",Math.abs(fee-f)<EPS&&adopt===p);
  });
  for(const m of modes){
    const detail=solve(root,m,fee,adopt);
    if(m===mode)current=detail;
    const target=detail.best,btn=$(m);
    const extra=target.count&&target.count<level.data.length?"<span>и A</span>":"";
    btn.innerHTML='<span class="summ"><b>'+m+'</b><strong>'+fmt(target.net)+'</strong></span><small>'+captions[m]+'</small><span class="tag">'+pill(target.rule)+extra+'</span>';
    btn.setAttribute("aria-pressed",m===mode);
  }
  panel();graph();
}
function move(e){
  const rect=$("map").getBoundingClientRect(),{w,h,l,r,t,b}=mapFrame;
  const clamp=x=>Math.max(0,Math.min(1,x));
  $("adoption").value=(20*clamp(((e.clientX-rect.left)*w/rect.width-l)/(r-l))).toFixed(1);
  $("fee").value=(40*clamp((b-(e.clientY-rect.top)*h/rect.height)/(b-t))).toFixed(2);
  update();
}
$("counts").innerHTML=indices.map(i=>"<tr><th>"+i.toString(2).padStart(3,"0")+"</th>"+cells.map(s=>"<td>"+s[i]+"</td>").join("")+"</tr>").join("");
for(const m of modes)$(m).onclick=()=>{mode=m;update()};
$("parents").onclick=()=>{root=false;mode="selective";update()};
$("root").onclick=()=>{root=true;mode="scout";update()};
$("fee").oninput=$("adoption").oninput=update;
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{
  const j=+b.dataset.preset,[f,p]=presets[j];
  $("fee").value=f;$("adoption").value=p;
  if(j===1&&!root)mode="common";
  if(j===2&&!root||j===0)mode=root?"scout":"selective";
  update();
});
$("map").onpointerdown=e=>{
  if(e.button!==0)return;
  drag=e.pointerId;$("map").setPointerCapture(drag);move(e);
};
$("map").onpointermove=e=>{if(e.pointerId===drag)move(e)};
$("map").onlostpointercapture=()=>{drag=null};
window.addEventListener("resize",graph);update();
</script>
</body></html>
"""


def render() -> bytes:
    return PAGE.replace("__ENGINE__", ENGINE).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Geometry.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as target:
            target.write(html)
        print("Created", OUTPUT.name)
    elif OUTPUT.read_bytes() != html:
        raise ValueError("Geometry.html differs from its generator")
    else:
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
