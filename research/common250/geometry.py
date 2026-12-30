"""Exact price path for a fixed synthetic level of TemplateBoost, standalone and offline."""
import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/250/Geometry.html"


# Each parent has 16 observations in each of the 8 ABC cells.
# JS keeps integer gains scaled by 84 and unreduced rational breakpoints.
ENGINE = r"""
"use strict";
const cells=[
  [12,14,11,0,1,7,3,16],
  [5,1,4,9,9,10,10,16],
  [1,15,15,10,6,3,0,14],
  [16,6,8,8,16,7,3,0]
];
const masks=[1,2,4,8,6,12,10], unit=84;
const sum=v=>v.reduce((a,b)=>a+b,0);
const dot=(a,b)=>a[0]*b[1]-b[0]*a[1];
const val=x=>x[0]/x[1];
function reduced(x){
  let a=x[0],b=x[1];
  while(b){let r=a%b;a=b;b=r;}
  return [x[0]/a,x[1]/a];
}
const pop=n=>(n&1)+((n>>1)&1)+((n>>2)&1)+((n>>3)&1);
function aligned(t,i){
  const n=pop(masks[t]^masks[i]);
  return n>2?15-masks[i]:masks[i];
}
const edits=(t,i)=>i<0?0:pop(masks[t]^aligned(t,i));
function score(row,j,mask){
  let z=0;
  row.forEach((y,i)=>{
    const address=2*(i>>2)+((i>>(1-j))&1);
    if((mask>>address)&1)z+=y-8;
  });
  return z*z*(pop(mask)===1?7:6);
}
const Q=[0,1].map(j=>cells.map(row=>masks.map(mask=>score(row,j,mask))));
const totals=[5,6,6].map((c,i)=>sum(Q[+(i===2)].map(row=>row[c])));
const baseline={b:totals[0],k:0,j:-1,t:5,local:[5,5,5,5]};

// Sum the four parent envelopes by retaining just the best intercept per edit count.
// For equal intercepts the external axis comes first, then B, C and mask order.
function lines(fee){
  const choices=new Map([[0,baseline]]);
  Q.forEach((table,j)=>{
    for(let t=0;t<5;t++){
      let work=new Map([[0,{k:0,b:-fee*unit,j,t,local:[]}]]);
      for(const row of table){
        const next=new Map();
        for(const old of work.values()){
          for(let i=0;i<7;i++){
            const k=old.k+edits(t,i),b=old.b+row[i];
            if(!next.has(k)||b>next.get(k).b){
              next.set(k,{b,k,j,t,local:old.local.concat(i===t&&!row[i]?-1:i)});
            }
          }
        }
        work=next;
      }
      for(const [k,line] of work){
        if(!choices.has(k)||line.b>choices.get(k).b)choices.set(k,line);
      }
    }
  });
  return Array.from(choices.values()).sort((a,b)=>b.k-a.k);
}
function frontier(fee){
  const all=lines(fee),path=[];
  for(const candidate of all){
    let start=[0,1];
    while(path.length){
      const last=path[path.length-1];
      start=[last.b-candidate.b,(last.k-candidate.k)*unit];
      if(dot(start,last.start)>0)break;
      path.pop();
    }
    path.push({...candidate,start:path.length?reduced(start):[0,1]});
  }
  return {all,path};
}
function choose(fee,tau){
  const {all,path}=frontier(fee);
  let index=0;
  while(index+1<path.length && dot(tau,path[index+1].start)>=0)index++;
  const line=path[index],table=Q[Math.max(0,line.j)];
  const rows=line.local.map((i,r)=>({i,score:i<0?0:table[r][i],d:edits(line.t,i)}));
  const gross=sum(rows.map(x=>x.score));
  const net=line.b*tau[1]-line.k*tau[0]*unit;
  return {all,path,index,line,rows,gross,net,den:tau[1]*unit};
}

// Independent brute force including a free stop in each node and both output orientations.
function direct(fee,tau){
  const [u,v]=tau;
  let tried=1,net=totals[0]*v,k=0;
  for(const table of Q)for(let t=0;t<5;t++){
    const costs=masks.map(m=>Math.min(pop(m^masks[t]),4-pop(m^masks[t]))).concat(0);
    for(let id=0;id<4096;id++){
      let q=-unit*fee,n=0;
      for(let r=0;r<4;r++){
        const c=(id>>(3*r))&7;
        if(c<7)q+=table[r][c];
        n+=costs[c];
      }
      const z=q*v-unit*n*u;
      if(z>net || z===net&&n<k){net=z;k=n;}
      tried++;
    }
  }
  return {net,k,tried};
}
"""

PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TemplateBoost · Цена правки в узле</title>
<style>
:root{color-scheme:light;--text:#142f3e;--muted:#4b6470;--stroke:#d7e2e5;--ab:#006d67;--ac:#a64612;--axis:#635496;--paper:#f2f6f7}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:var(--paper);font:14px/1.48 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
nav,main{max-width:1228px;margin:auto;padding-inline:clamp(12px,3vw,34px)}
header{background:#102e40;color:white}
nav,.line,.brand,.intro,.actions,.legend,.chartHead,.split,.detail,.readout,.tags{display:flex;align-items:center}
nav,.line,.intro,.chartHead,.readout,.split,.detail{justify-content:space-between}
nav{min-height:51px;gap:12px}
.brand{font-size:17px;font-weight:650;letter-spacing:-.3px;gap:10px}
nav a{font-size:13px;color:#dcf4f4;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,3.2vw,38px);font-weight:655;letter-spacing:-.045em;line-height:1.13}
h2{font-size:19px;font-weight:650;letter-spacing:-.025em;line-height:1.25}
h3{font-size:15px}
p,small,summary span{color:var(--muted)}
.intro{gap:12px;margin:21px 0 15px}
.intro p{max-width:805px;margin-top:8px;font-size:15px}
.intro strong{font-size:12px;letter-spacing:.08em;text-transform:uppercase;white-space:nowrap;color:#44616d}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{border:1px solid #bfd0d5;background:#fff;border-radius:8px;padding:7px 11px;font-size:13px;font-weight:600;line-height:1.3}
button:hover{border-color:var(--text);background:#f1f7fa}
:focus-visible{outline:3px solid #67a8f4;outline-offset:3px}
.top{display:grid;grid-template-columns:310px minmax(0,1fr);gap:14px}
.box{background:white;border:1px solid var(--stroke);border-radius:16px;box-shadow:0 2px 3px #15344504}
.controls,.chart{padding:18px 20px;min-width:0}
.controls label{font-size:14px;font-weight:600}
.controls .line{margin:10px 0 1px;gap:6px}
output{color:#0a605b;font-size:18px;font-weight:680;min-width:63px;text-align:right}
input[type=range]{width:100%;margin:2px 0;accent-color:var(--ab);height:22px}
small{font-size:12px;line-height:1.4}
.actions{flex-wrap:wrap;gap:5px;margin:13px 0 15px}
.actions button{font-size:12px;padding:6px 9px}
.summary{background:#edf5f5;padding:11px 13px;border-radius:10px}
.summary strong{font-size:18px;font-weight:650;line-height:1.4}
.readout{gap:10px}
.summary p{margin:4px 0;font-size:13px}
#calc{font-size:13px}
.legend{gap:14px;font-size:12.5px;flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:5px}
.legend i{display:inline-block;width:17px;height:4px;border-radius:3px}
.chartHead{gap:10px;flex-wrap:wrap;margin-bottom:3px}
#plot{display:block;width:100%;height:220px;touch-action:pan-y;cursor:crosshair}
#segments{display:grid;grid-template-columns:repeat(var(--count),minmax(0,1fr));gap:5px;margin-top:5px}
#segments button{padding:6px 4px;line-height:1.4}
#segments button span{display:block;font-weight:400;font-size:12px;margin-top:2px}
#segments button[aria-pressed=true]{color:white;background:var(--ink);border-color:var(--ink)}
#transition{font-size:13px;margin-top:8px;min-height:39px}
.caption{margin:20px 0 10px;gap:12px;flex-wrap:wrap}
.caption p{font-size:13px}
#nodes{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.node{padding:14px 16px}
.chip{display:inline-block;font-size:12px;padding:3px 8px;background:#edf3f5;border-radius:7px;line-height:1.5;color:#465965;font-weight:600}
.chip.on{color:#873805;background:#fff0df}
.split{justify-content:space-evenly;gap:7px;margin:12px 0 8px}
.grid{display:grid;grid-template-columns:repeat(2,31px);gap:3px;width:max-content;margin:auto}
.grid b{display:grid;place-items:center;height:28px;background:#edf2f4;border-radius:5px;font-weight:530;font-size:12px;color:#476070;position:relative}
.grid b.dark{background:var(--tile);color:white}
.grid b.edit{box-shadow:0 0 0 2px #c34d1d inset}
.grid b.edit:after{content:"";position:absolute;top:-2px;right:-2px;background:#ffb247;border:1px solid #873805;width:7px;height:7px;border-radius:50%}
.pat{min-width:75px;text-align:center}
.pat span{display:block;font-size:12.5px;margin-top:5px;font-weight:600}
.arrow{font-size:20px;color:#6b808d}
.detail{border-top:1px solid var(--stroke);padding-top:8px;font-size:13px}
.detail b{font-size:15px}
.foot{margin:12px 0 15px;font-size:13px}
details{padding:14px 18px;margin:0 0 16px}
summary{font-size:15px;font-weight:620}
summary span{font-size:13px;font-weight:400}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:25px;margin-top:12px}
.notes p+p{margin-top:8px}
table{font-size:13px;text-align:right;border-collapse:collapse;width:100%}
th,td{padding:4px 9px;border-bottom:1px solid var(--stroke)}
th:first-child{text-align:left}
#check{font-size:13px;margin:9px 0;color:var(--ab)}
footer{margin:6px 0 26px;color:var(--muted);font-size:13px}
@media(max-width:970px){
.top{grid-template-columns:275px minmax(0,1fr)}
.controls,.chart{padding:15px}
#nodes{grid-template-columns:1fr 1fr}
.intro strong{display:none}
#segments{display:flex;flex-wrap:wrap}
#segments button{flex:1 0 71px}
}
@media(max-width:760px){
.top,.notes{grid-template-columns:minmax(0,1fr)}
#plot{height:210px}
.intro{margin:17px 0 12px}
.intro p{font-size:14px}
.notes{gap:12px}
.range{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.range label{font-size:13px}
.range output{font-size:16px;min-width:30px}
#segments button{font-size:12px;flex:1 0 65px}
.chartHead{gap:8px}
.caption{gap:5px}
.node{padding:13px}
}
@media(max-width:500px){
nav a{font-size:11px}
.brand{font-size:15px}
#nodes{grid-template-columns:1fr 1fr;gap:7px}
.node{padding:10px 8px;border-radius:12px}
.grid{grid-template-columns:repeat(2,24px);gap:2px}
.grid b{height:24px;font-size:11px}
.pat{min-width:53px}
.pat span,.detail{font-size:11px}
.detail b{font-size:13px}
.chip{font-size:11px;padding:2px 4px}
.node h3{font-size:13px}
.split{gap:2px}
.arrow{font-size:14px}
.range .line{display:block}
.range output{display:block;text-align:left}
.actions{margin:8px 0}
.legend{gap:10px}
th,td{padding:4px}
}
@media(max-width:350px){#nodes{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,31px)}.grid b{height:28px}.brand svg{display:none}}
</style></head>
<body><header><nav>
<div class="brand"><svg aria-hidden="true" width="27" height="27" viewBox="0 0 28 28"><path d="M3 22 11 8 18 14 25 4" fill="none" stroke="#90e6d7" stroke-width="2.4"/><g fill="#90e6d7"><circle cx="3" cy="22" r="2.7"/><circle cx="11" cy="8" r="2.7"/><circle cx="18" cy="14" r="2.7"/><circle cx="25" cy="4" r="2.7"/></g></svg>BoostPaths <span style="font-weight:400;color:#bed3dd">/ 250</span></div>
<a href="#math">Как проверить расчёт ↓</a></nav></header>
<main>
<div class="intro"><div><h1>Сколько стоит изменить разрез?</h1>
<p>На одном уровне дерева четыре узла получают общий шаблон. Каждый узел может поменять ветвь для части клеток. Поднимайте цену правки и следите, какой шаблон победит.</p></div>
<strong>TemplateBoost · Пример</strong></div>
<section class="top">
<div class="box controls"><h2>Две цены</h2>
<div class="range">
<div><div class="line"><label for="price">Правка клетки τ</label><output id="pay" for="price"></output></div>
<input type="range" min="0" max="12" value="4" step="0.01" id="price">
<small>За каждую смену ветви</small></div>
<div><div class="line"><label for="fee">Открытие пары</label><output id="charge" for="fee"></output></div>
<input type="range" min="0" max="24" value="5" step="1" id="fee">
<small>Один раз на весь уровень</small></div>
</div>
<div class="actions"><button data-p="0">Свободные правки</button><button data-p="1">Смена пары</button><button data-p="2">Общий шаблон</button><button data-p="3">Одна ось</button></div>
<div class="summary" aria-live="polite">
<div class="readout"><strong id="winner"></strong><strong id="value"></strong></div>
<p id="reading"></p><div id="calc"></div>
</div></div>
<div class="box chart">
<div class="chartHead"><h2>Лучший балл уровня</h2><div class="legend"><span><i style="background:var(--ab)"></i>Пара AB</span><span><i style="background:var(--ac)"></i>Пара AC</span><span><i style="background:var(--axis)"></i>Ось A</span></div></div>
<svg id="plot" role="img" aria-label="Лучшая сумма баллов за вычетом обеих плат при разной цене правки"></svg>
<small>Нажмите на график или выберите начало участка. Число рядом с парой — количество правок.</small>
<div id="segments" aria-label="Точные начала участков"></div>
<p id="transition"></p>
</div></section>
<div class="line caption"><h2>От шаблона к правилу узла</h2><p id="letters"></p></div>
<section id="nodes" aria-label="Локальные маски"></section>
<p class="foot">Тёмные клетки ведут в одну ветвь, светлые в другую. Метка ● на клетке означает правку. Названия ветвей можно поменять местами бесплатно. Здесь показана ориентация с наименьшим числом изменений.</p>
<details class="box" id="math"><summary>Как проверить расчёт <span> · числа, формулы и полный перебор</span></summary>
<div class="notes"><div>
<p>У каждого узла 128 наблюдений, по 16 на каждую тройку битов A, B и C. В таблице приведены количества единиц. На старте вероятность равна ½, кривизна равна ¼, штраф за скачок равен 6. Добавочную стабилизацию здесь отключили.</p>
<p>Пусть в выбранной ветви n наблюдений и y единиц. Тогда балл равен (y − n/2)² / (6 + n·(1 − n/128)/4). Для угла знаменатель 12, для равного разделения 14. Множитель 84 переводит оба варианта в целые числа. Внешняя альтернатива — одна ось без платы. Суммы по осям A, B, C равны <span id="axes"></span>. Поэтому начинаем с A.</p>
<p>В пару берём B или C. Пять возможных шаблонов выделяют один из четырёх углов или делят клетки по XOR, то есть по несовпадению битов. В отдельном узле к этим правилам добавляются две оси и остановка. За совпадение платим ноль, за другой угол относительно угла две правки, за переход от угла к оси или XOR одну.</p>
</div><div>
<table><thead><tr><th>ABC</th><th>Узел 1</th><th>Узел 2</th><th>Узел 3</th><th>Узел 4</th></tr></thead><tbody id="counts"></tbody></table>
<p id="check"></p>
</div></div>
<p>При k правках балл убывает со скоростью k. Для каждого k от 0 до 8 оставляем лучшую прямую. Их верхняя огибающая даёт всю траекторию. Перебор отдельно проверяет обе пары, пять шаблонов и восемь вариантов в каждом узле, а также ось без платы. Сравнение использует целые числа и дроби, подписи округлены. При равном балле выбираем меньшее число правок. При дальнейшей ничьей приоритет получает ось, затем первая пара и первый шаблон в порядке перебора.</p>
</details>
<footer>Синтетический уровень из 512 наблюдений с фиксированными узлами. Показан критерий выбора одного шага. При новом обучении меняются и состав узлов, и сами баллы.</footer>
</main>
<script>__ENGINE__
const get=id=>document.getElementById(id);
const fmt=x=>x.toFixed(2).replace(".",",");
const rat=f=>f[1]===1?String(f[0]):f.join("/");
const bits=i=>i.toString(2).padStart(2,"0");
const hue=j=>["#635496","#006d67","#a64612"][j+1];
const pair=j=>["Ось A","AB","AC"][j+1];
const what=(t,j)=>t<0?"Стоп":t<4?"Угол "+bits(t):t===4?"XOR":t===5?"Ось A":"Ось "+(j?"C":"B");
const title=l=>l.j<0?"Ось A":pair(l.j)+" · "+what(l.t,l.j);
const plural=k=>k===1?"правка":k>1&&k<5?"правки":"правок";
let tau=[4,1],fee=5,point=null,frame=null;
function tile(i,t,j,ref){
  if(i<0)return '<div class="pat">Стоп</div>';
  const mask=aligned(t,i);
  const spoken=[0,1,2,3].map(q=>bits(q)+((mask>>q)&1?' тёмная':' светлая')+
    ((!ref&&((mask^masks[t])>>q&1))?' с правкой':'')).join(', ');
  const items=[0,1,2,3].map(q=>{
    const change=!ref&&((mask^masks[t])>>q&1);
    const c=((mask>>q)&1?"dark ":"")+(change?"edit":"");
    return '<b class="'+c+'">'+bits(q)+'</b>';
  });
  return '<div class="pat"><div class="grid" role="img" aria-label="'+spoken+'">'+
    items.join("")+'</div><span>'+what(i,j)+'</span></div>';
}
function node(r,index,line){
  const c=r.d*val(tau),j=line.j,t=line.t;
  return '<article class="box node" style="--tile:'+hue(j)+'"><div class="line"><h3>Узел '+(index+1)+
    '</h3><span class="chip '+(r.d?'on':'')+'">'+r.d+' '+plural(r.d)+'</span></div>'+
    '<div class="split">'+tile(t,t,j,true)+'<span class="arrow">→</span>'+tile(r.i,t,j,false)+'</div>'+
    '<div class="detail"><span>'+fmt(r.score/unit)+' − '+fmt(c)+'</span><b>'+fmt(r.score/unit-c)+'</b></div></article>';
}
function plot(){
  const target=get("plot"),w=Math.max(240,target.clientWidth),h=target.clientHeight;
  const left=34,right=w-12,up=19,down=h-30;
  frame={left,right,w};
  const lo=20,hi=Math.max(27,Math.ceil(point.path[0].b/unit)+2);
  const X=t=>left+(right-left)*t/12,Y=q=>down-(q-lo)*(down-up)/(hi-lo);
  const coordinate=(line,t)=>line.b/unit-t*line.k;
  const current=val(tau),px=X(current),py=Y(point.net/point.den);
  const line=(x,y,a,b,color,width,dash="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+
    '" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>';
  const note=(x,y,label,align="middle",color="#4b6470")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+
    '" font-size="12" fill="'+color+'">'+label+'</text>';
  let fig='<defs><clipPath id="frame"><rect x="'+left+'" y="'+up+'" width="'+(right-left)+
    '" height="'+(down-up)+'"/></clipPath></defs>';
  for(let y=lo;y<=hi;y+=hi>35?5:2){
    fig+=line(left,Y(y),right,Y(y),"#e2eaed",1)+note(left-8,Y(y)+4,y,"end");
  }
  for(let x=0;x<=12;x+=2)fig+=note(X(x),down+18,x);
  fig+=note(left,12,"балл","start")+note((left+right)/2,h-1,"цена правки τ");
  fig+='<g clip-path="url(#frame)">';
  for(const l of point.all)fig+=line(left,Y(coordinate(l,0)),right,Y(coordinate(l,12)),"#c4d2d7",1.3);
  const ax=Y(totals[0]/unit);
  fig+=line(left,ax,right,ax,hue(-1),1.6,"5 5");
  fig+='</g>';
  point.path.forEach((l,i)=>{
    const a=val(l.start),b=i+1<point.path.length?val(point.path[i+1].start):12;
    const q=Y(coordinate(l,a)),r=Y(coordinate(l,b));
    fig+=line(X(a),q,X(b),r,hue(l.j),4.3);
    if(i)fig+='<circle cx="'+X(a)+'" cy="'+q+'" r="3.3" fill="white" stroke="'+hue(l.j)+'" stroke-width="2"/>';
  });
  fig+=line(px,up,px,down,"#172f3e",1.1,"3 3")+
    '<circle cx="'+px+'" cy="'+py+'" r="6" fill="'+hue(point.line.j)+'" stroke="white" stroke-width="2"/>';
  const tx=Math.max(left+28,Math.min(right-28,px)),ty=py-32<up?py+12:py-33;
  fig+='<rect x="'+(tx-28)+'" y="'+ty+'" width="56" height="23" rx="6" fill="#132f40"/>'+
    note(tx,ty+16,fmt(point.net/point.den),"middle","white");
  target.setAttribute("viewBox","0 0 "+w+" "+h);
  target.innerHTML=fig;
}
function update(){
  point=choose(fee,tau);
  const {path,index,line,rows,gross,net,den}=point;
  get("price").value=val(tau);
  get("fee").value=fee;
  get("pay").textContent=fmt(val(tau));
  get("charge").textContent=fee;
  get("price").setAttribute("aria-valuetext",fmt(val(tau))+" за клетку");
  get("winner").textContent=title(line);
  get("winner").style.color=hue(line.j);
  get("value").textContent=fmt(net/den);
  const applied=line.j<0?0:fee;
  get("reading").textContent=line.j<0?"Пара не улучшает лучший одиночный разрез.":
    (line.k?line.k+" "+plural(line.k):"Одинаковая маска во всех узлах")+" · к оси +"+fmt(net/den-totals[0]/unit);
  get("calc").textContent=fmt(gross/unit)+" − "+applied+" − "+line.k+" × "+fmt(val(tau))+" ≈ "+fmt(net/den);
  get("letters").textContent=line.j===-1?"Ось A задаёт обе ветви. Второй бит не влияет.":"В клетке сначала указан бит A, затем "+(line.j?"C":"B")+". Слева шаблон, справа выбор узла.";
  get("nodes").innerHTML=rows.map((r,i)=>node(r,i,line)).join("");
  const list=get("segments");
  if(list.dataset.fee!==String(fee)){
    list.style.setProperty("--count",path.length);
    list.innerHTML=path.map((l,i)=>'<button data-idx="'+i+'" style="--ink:'+hue(l.j)+'" title="Перейти к τ = '+
      rat(l.start)+'">'+pair(l.j)+' · '+l.k+'<span>от '+rat(l.start)+'</span></button>').join("");
    Array.from(list.children).forEach((b,i)=>b.onclick=()=>set(fee,point.path[i].start));
    list.dataset.fee=fee;
  }
  Array.from(list.children).forEach((b,i)=>b.setAttribute("aria-pressed",i===index));
  const next=path[index+1],after=next?
    " Следующий выбор при τ = "+rat(next.start)+" ("+fmt(val(next.start))+") — "+title(next)+".":
    " Дальнейший рост цены уже не меняет победителя.";
  get("transition").textContent="Участок "+(index+1)+" из "+path.length+". "+
    (line.k?"Балл убывает по формуле "+fmt(line.b/unit)+" − "+line.k+"τ.":"Балл остаётся равным "+fmt(line.b/unit)+".")+after;
  const oracle=direct(fee,tau);
  if(oracle.net!==net||oracle.k!==line.k)throw Error("Проверка перебором не прошла");
  get("check").textContent="Совпало с полным перебором 40 961 варианта. Число правок — "+line.k+
    ", балл — "+rat(reduced([net,den]))+".";
  plot();
}
function set(f,p){
  fee=f;tau=p;update();
}
function pointer(e){
  const rect=get("plot").getBoundingClientRect(),{left,right,w}=frame;
  const value=((e.clientX-rect.left)*w/rect.width-left)/(right-left);
  set(fee,reduced([Math.round(1200*Math.max(0,Math.min(1,value))),100]));
}
get("price").oninput=e=>set(fee,reduced([Math.round(+e.target.value*100),100]));
get("fee").oninput=e=>set(+e.target.value,tau);
get("plot").onpointerdown=pointer;
document.querySelector("nav a").onclick=()=>{get("math").open=true};
const presets=[[5,[0,1]],[5,[4,1]],[0,[12,1]],[5,[10,1]]];
document.querySelectorAll("[data-p]").forEach(b=>b.onclick=()=>set(...presets[+b.dataset.p]));
get("axes").textContent=totals.map(x=>fmt(x/unit)).join(", ");
get("counts").innerHTML=cells[0].map((_,i)=>"<tr><th>"+i.toString(2).padStart(3,"0")+"</th>"+
  cells.map(row=>"<td>"+row[i]+"</td>").join("")+"</tr>").join("");
window.addEventListener("resize",plot);
window.TemplateDemo={frontier,choose,direct,set,snapshot:()=>({fee,tau,point})};
update();
</script></body></html>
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
