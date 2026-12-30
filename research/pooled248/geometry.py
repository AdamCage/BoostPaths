"""Interactive, offline demonstration of one level of PooledBoost."""

import argparse
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/248/Geometry.html"


# Each entry counts ones among 36 observations. All groups have 54 ones.
ENGINE = r"""
"use strict";
const counts=[[4,25,25],[9,21,24],[13,19,22],[30,3,21],[11,13,30],[14,13,27]];
const EPS=1e-10;
const sum=arr=>arr.reduce((a,b)=>a+b,0);
const names="ABCDEF";
function curves(k,price,rho){
  return counts.map(([lo,mid,hi],i)=>{
    const g=[18-lo,hi-18],z=g[k],local=Math.abs(g[0])>=Math.abs(g[1])?0:1;
    const best=g[local]**2/12,backup=Math.max(0,best-price);
    return {i,z,r:z/12,alpha:12*rho/(12+rho),q:Math.max(0,z*z/12-backup),
      backup,local,best,free:g[local]/12};
  });
}
function excess(c,b){return Math.max(0,c.q-c.alpha*(b-c.r)**2)}
function height(cs,b){return sum(cs.map(c=>excess(c,b)))}
// Between consecutive endpoints the active sum is concave. Test its
// vertex clipped to that interval. All centers lie in [-1.5, 1.5].
function solve(k,price,rho){
  const cs=curves(k,price,rho),base=sum(cs.map(c=>c.backup));
  let beta=null,gain=0;
  if(rho===0)gain=height(cs,0);
  else{
    const knots=[-1.5,1.5];
    for(const c of cs)if(c.q>0){
      const h=Math.sqrt(c.q/c.alpha);
      for(const x of [c.r-h,c.r+h])if(x>-1.5&&x<1.5)knots.push(x);
    }
    knots.sort((a,b)=>a-b);
    for(let i=1;i<knots.length;i++){
      const l=knots[i-1],r=knots[i];
      if(r===l)continue;
      const use=cs.filter(c=>excess(c,(l+r)/2)>0);
      if(!use.length)continue;
      const v=sum(use.map(c=>c.alpha*c.r))/sum(use.map(c=>c.alpha));
      const b=Math.max(l,Math.min(r,v)),score=height(cs,b);
      if(score>gain+EPS){gain=score;beta=b}
    }
  }
  const rows=cs.map(c=>{
    const bonus=excess(c,beta??0);
    const kind=bonus>EPS?"common":c.backup>EPS?"local":"stop";
    const jump=kind==="common"?(c.z+rho*(beta??0))/(12+rho):kind==="local"?c.free:0;
    const cut=kind==="common"?k:kind==="local"?c.local:null;
    return {...c,kind,cut,jump,bonus};
  });
  return {k,rows,base,beta,gain,total:base+gain};
}
function solution(price,rho){
  const a=solve(0,price,rho),b=solve(1,price,rho);
  const winner=Math.max(a.gain,b.gain)<=EPS?null:b.gain>a.gain+EPS?1:0;
  return {price,rho,winner,options:[a,b]};
}
"""


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PooledBoost · Общий порог и локальные исключения</title>
<style>
:root{color-scheme:light;--text:#142f3e;--muted:#516878;--line:#dbe4e6;--teal:#007666;--ink:#5745b5;--paper:#f3f6f7;--local:#99521a}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--text);font:14px/1.49 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:#122f3e;color:white}
main,nav{max-width:1180px;padding-inline:clamp(14px,3vw,34px);margin:auto}
nav,.row,.brand,.presets,.ctl,.formula,.legend,.legend span,.pick,.path{display:flex;align-items:center}
nav,.row,.ctl,.pick{justify-content:space-between}
nav{height:51px;font-size:13px;color:#c6d9df}
.brand{font-size:17px;font-weight:650;letter-spacing:-.3px;gap:10px;color:white}
nav a{color:inherit;text-decoration:none}
nav a:hover{text-decoration:underline}
h1,h2,p{margin:0}
h1{font-size:clamp(26px,3.2vw,38px);letter-spacing:-.04em;line-height:1.13;font-weight:660}
h2{font-size:19px;letter-spacing:-.023em;line-height:1.32;font-weight:650}
p{color:#415d6b}
.intro{margin:24px 0 17px}
.intro p{font-size:15px;margin-top:8px;max-width:850px}
.presets{gap:7px;flex-wrap:wrap;margin-bottom:16px}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{border:1px solid #c8d6dd;background:white;border-radius:8px;font-size:13px;padding:8px 13px;font-weight:560}
button:focus-visible,input:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #629ced;outline-offset:3px}
button:hover{background:#eef3fc;border-color:#94acc4}
.presets button[aria-pressed=true]{background:var(--text);border-color:var(--text);color:white}
.card{background:white;border:1px solid var(--line);border-radius:16px;box-shadow:0 3px 8px #18394a05;padding:19px 22px;min-width:0}
.layout{display:grid;grid-template-columns: minmax(355px,.82fr) 1.35fr;gap:15px}
.row{flex-wrap:wrap;gap:6px 12px}
small,.small{font-size:12.5px;color:var(--muted)}
.kicker{font-size:12px;color:var(--muted);background:#eff4f6;padding:4px 8px;border-radius:6px}
.ctl{margin-top:13px;font-weight:570}
output{font-size:15px;padding:1px 9px;border-radius:6px;background:#ebf3f7}
input{display:block;width:100%;margin:5px 0 0;accent-color:#196096;height:20px}
.candidates{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:17px 0 12px}
.pick{flex-direction:column;align-items:stretch;text-align:left;border-radius:11px;padding:10px 12px;gap:2px;box-shadow:inset 0 0 0 1px transparent}
.pick[aria-pressed=true]{border-color:currentColor;box-shadow:inset 0 0 0 1px currentColor}
.c0{color:var(--teal);background:#f0faf7}.c1{color:var(--ink);background:#f5f3ff}
.pick .id{font-weight:650;font-size:16px}
.pick strong{font-size:24px;font-weight:640;line-height:1.2;letter-spacing:-.024em}
.pick small{font-weight:460}
.tag{font-size:11.5px;font-weight:580}
.formula{padding:10px 7px;border-radius:10px;background:#f0f5f7;justify-content:space-evenly;gap:3px}
.formula div{text-align:center}
.formula span{font-size:12px;display:block;color:var(--muted)}
.formula b{display:block;font-size:19px;line-height:1.33;font-weight:640}
.formula i{font-style:normal;color:var(--muted);font-size:17px}
#note{margin-top:12px;font-size:13.5px}
#note strong{color:var(--text);font-weight:650}
#plot{width:100%;display:block;height:327px;margin-top:2px;overflow:visible}
#plot text{fill:var(--muted);font:12px "Segoe UI",Roboto,sans-serif}
.legend{gap:7px 19px;font-size:12.5px;color:#415b6c;margin:12px 0 2px;flex-wrap:wrap}
.legend span{gap:6px}
.key{display:inline-block;width:19px;border-top:3px solid var(--teal)}
.key.second{border-color:var(--ink);border-style:dashed;border-width:2px 0 0 0}
.key.marker{width:1px;height:12px;border-left:2px dashed #153042;border-top:none}
#graphText{margin-top:7px;font-size:13.5px}
#guide{margin-top:6px;max-width:64ch}
.lower,details{margin-top:15px}
.lower p{margin:5px 0 12px;font-size:13.5px}
.node{display:grid;grid-template-columns:.46fr 1.15fr 1.28fr .88fr 1.7fr minmax(112px,1fr) .78fr;gap:10px;border-bottom:1px solid #e3eaed;align-items:center;min-height:44px;padding:6px}
.node.head{font-size:12px;color:var(--muted);min-height:31px;background:var(--paper);border-radius:7px}
.node:last-child{border:0}
.node small{font-size:inherit;color:var(--muted)}
.node>:nth-last-child(-n+2){text-align:right}
.node .label{display:none}
.badge{font-size:12.5px;font-weight:580;border-radius:6px;display:inline-block;padding:3px 8px}
.common{background:#e5f6ef;color:#006551}.local{background:#fff1df;color:var(--local)}.stop{background:#ebeff2;color:#435b69}
.path{min-width:0;height:20px;position:relative;background:linear-gradient(#b3c5cd,#b3c5cd) center/100% 1px no-repeat}
.path::before{content:"";position:absolute;left:50%;height:16px;border-left:1px solid #b3c5cd}
.path i{position:absolute;height:3px;background:currentColor}
.path b,.path em{position:absolute;box-sizing:border-box;transform:translateX(-50%);border-radius:50%}
.path b{width:12px;height:12px;border:2px solid currentColor;background:white}
.path em{width:7px;height:7px;background:currentColor}
details{margin-bottom:26px}
summary{font-weight:620;font-size:16px}
.method{display:grid;grid-template-columns:1.15fr 1fr;gap:24px;margin-top:12px}
.method p{margin:0 0 8px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right}
th,td{border-bottom:1px solid var(--line);padding:4px 6px}
th:first-child{text-align:left}
caption{text-align:left;font-weight:600;margin-bottom:7px}
code{font:13px/1.6 Consolas,monospace}
#worked{margin:16px 0 12px;padding:12px 14px;border-radius:10px;background:#edf5f7;color:#284754;font-size:13.5px}
@media(max-width:940px){
.layout{grid-template-columns:1fr 1.2fr}.card{padding:16px}.node{font-size:13px;gap:7px}
.pick{padding:9px}.legend{gap:7px 11px}.pick .row{gap:3px}
}
@media(max-width:799px){
.layout,.method{grid-template-columns:1fr}.layout{gap:11px}.intro{margin-top:17px}
.intro p{font-size:14px}.presets{display:grid;grid-template-columns:1fr 1fr;margin-bottom:12px}
.presets button{padding:8px 4px;line-height:1.25}
.node.head{display:none}
.node{grid-template-columns:repeat(4,1fr);gap:8px;padding:12px 0}
.node .label{display:block;font-size:11px;color:var(--muted)}
.node>:nth-child(1){grid-column:span 1;font-size:16px}
.node>:nth-child(3){grid-row:1;grid-column:2/4}
.node>:nth-child(5){grid-row:2;grid-column:1/5}
.node>:nth-child(4){grid-column:2/3}
.node>:last-child{grid-row:1;grid-column:4/5}
.node>:nth-child(2){grid-column:1/2}
.node>:nth-child(6){grid-column:3/5}
.path{height:14px}
}
@media(max-width:430px){
main,nav{padding-inline:11px}.card{padding:14px}.layout{display:block}.chart{margin-top:12px}
nav{font-size:12px}.brand{font-size:15px}.tag{font-size:11px}.pick strong{font-size:22px}
.legend{font-size:12px;gap:6px 10px}.formula b{font-size:17px}
}
</style></head>
<body>
<header><nav><div class="brand"><svg width="26" height="25" viewBox="0 0 26 25" aria-hidden="true"><path d="M3 5H12V20H23M12 5H23M12 12.5H23" fill="none" stroke="#a9c5e0" stroke-width="2"/><g fill="#7be2c8"><circle cx="23" cy="5" r="3"/><circle cx="23" cy="12.5" r="3"/></g><circle cx="23" cy="20" r="3" fill="#ffca82"/></svg>PooledBoost</div><a href="#math">Опыт 248 · Как считать ↓</a></nav></header>
<main>
<section class="intro">
<h1>Когда узлам выгоден общий порог?</h1>
<p>Шесть узлов одного уровня выбирают между двумя порогами. Узел может принять общее правило, заплатить за собственное или остановиться. Попробуйте изменить цену и силу стягивания.</p>
</section>
<div class="presets" role="group" aria-label="Готовые примеры">
<button data-p="0" data-r="24">Бесплатный выбор</button>
<button data-p="8" data-r="0">Без стягивания</button>
<button data-p="8" data-r="24">Четыре участника</button>
<button data-p="12" data-r="24">Дорогие исключения</button>
</div>
<div class="layout">
<section class="card">
<div class="row"><h2>Правила выбора</h2><span class="kicker">Синтетический пример</span></div>
<label for="price" class="ctl">Цена исключения P <output id="pv" for="price"></output></label>
<input id="price" type="range" min="0" max="18" step=".1" value="8" aria-describedby="priceTip">
<p class="small" id="priceTip">Эта сумма вычитается из выгоды локального разреза.</p>
<label for="rho" class="ctl">Сила стягивания ρ <output id="rv" for="rho"></output></label>
<input id="rho" type="range" min="0" max="96" step="1" value="24" aria-describedby="rhoTip">
<p class="small" id="rhoTip">Чем выше ρ, тем сильнее скачки тяготеют к центру β.</p>
<div class="candidates" role="group" aria-label="Выберите порог для разбора">
<button id="pick0" class="pick c0"></button><button id="pick1" class="pick c1"></button>
</div>
<div class="formula" id="score"></div>
<p id="note" role="status"></p>
</section>
<section class="card chart">
<div class="row"><h2>Что даёт общий порог</h2><span class="kicker" id="beta"></span></div>
<p class="small" id="guide">По горизонтали отложен общий центр β. Чем выше линия, тем больше выигрыш сверх локальных решений и остановок.</p>
<div class="legend"><span><i class="key"></i>x &gt; 1</span><span><i class="key second"></i>x &gt; 2</span><span id="marker"><i class="key marker"></i>Лучший β</span></div>
<svg id="plot" role="img" aria-label="Выигрыш при разных общих скачках" aria-describedby="graphText"></svg>
<p id="graphText"></p>
</section>
</div>
<section class="card lower">
<div class="row"><h2 id="tableTitle">Решения узлов</h2><span class="small">○ Свободный скачок &nbsp; → &nbsp; ● Итоговый скачок</span></div>
<p>Скачок равен разности логитов правой и левой ветвей до умножения на темп обучения. Белая точка показывает скачок без стягивания для того же разреза. Вертикальная черта отмечает ноль.</p>
<div class="node head"><span>Узел</span><span>Лучший свой</span><span>Решение</span><span>Разрез</span><span>Изменение скачка</span><span>Скачок</span><span>Выгода</span></div>
<div id="nodes"></div>
</section>
<details class="card" id="math"><summary>Откуда взялись числа и как проверить результат</summary>
<div class="method">
<div>
<p>На этом уровне 648 искусственных наблюдений. В каждом узле у признака x три значения, каждое встречается 36 раз. Вероятность класса 1 равна ½ до разреза. У всех строк кривизна ¼. Штраф на логит отключён, λ = 6, парных условий нет.</p>
<p>Обозначим числа единиц в первой и последней ячейках через a и c. Для x &gt; 1 берём z = 18 − a, для x &gt; 2 берём z = c − 18. В обоих случаях кривизна центрированного разреза равна 6. Свободный скачок равен z / 12, балл равен z² / 12.</p>
<p>Для каждого узла из лучшего балла вычитаем P и сравниваем с нулём. Большее значение B даёт запасной вариант. При общем пороге скачок равен <code>(z + ρβ) / (12 + ρ)</code>. Выгода участия равна</p>
<p><code>max(0, z² / 12 − B − 12ρ / (12 + ρ) × (β − z / 12)²).</code></p>
<p>Суммируем выгоды и находим максимум между точками, где очередная парабола пересекает ноль. Сумма B одинакова для двух кандидатов. При нулевой выгоде остаётся запасной вариант. Сравнения проводятся до округления чисел на экране. При равной положительной выгоде выбираем первый порог.</p>
</div>
<div><table><caption>Число единиц из 36 в каждой ячейке</caption><thead><tr><th>Узел</th><th>x = 1</th><th>x = 2</th><th>x = 3</th></tr></thead><tbody id="counts"></tbody></table>
<p id="worked"></p>
<p class="small" style="margin-top:13px">Баллы измеряют удвоенный выигрыш квадратичной модели одного уровня. Состав узлов задан заранее. Пример иллюстрирует механизм выбора и не оценивает качество на новых данных.</p></div>
</div></details>
</main>
<script>
__ENGINE__
const $=id=>document.getElementById(id);
const fmt=(x,n=2)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",").replace("-","−");
const jump=x=>(x>.005?"+":"")+fmt(x);
const label=k=>"x > "+(k+1);
const colors=["#007666","#5745b5"];
let result,selected;
function plot(){
  const el=$("plot"),w=Math.max(248,el.getBoundingClientRect().width),h=327;
  el.setAttribute("viewBox","0 0 "+w+" "+h);
  const a=result.options[selected],cs=a.rows,base=a.beta??0;
  const left=34,right=w-45,X=b=>left+(b+1.5)*(right-left)/3;
  const top=14,bottom=136,maximum=Math.max(...result.options.map(o=>o.gain));
  const digits=maximum>=5?0:maximum>=.5?1:2;
  const step=Math.max(1/10**digits,Math.ceil(maximum/3*10**digits)/10**digits);
  const Y=v=>bottom-v*(bottom-top)/(3*step);
  const color=colors[selected],box=x=>Math.round(x*100)/100;
  const line=(x,y,r,s,c="#dbe5e8",attrs="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+r+'" y2="'+s+'" stroke="'+c+'" '+attrs+'/>';
  const text=(x,y,t,align="start",style="")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" style="'+style+'">'+t+'</text>';
  const path=(fn,y)=>{
    const points=[];
    for(let i=0;i<=420;i++){
      const b=-1.5+i/140;
      points.push(box(X(b))+","+box(y(fn(b))));
    }
    return "M"+points.join("L");
  };
  let svg="";
  for(let i=0;i<=3;i++){
    const y=Y(i*step);
    svg+=line(left,y,right,y)+text(left-6,y+4,fmt(i*step,digits),"end");
  }
  for(const x of [-1.5,-1,-.5,0,.5,1,1.5]){
    const p=X(x);
    svg+=line(p,top,p,bottom,x?"#ebf0f3":"#adbfc9");
    if(w>410||Number.isInteger(x))svg+=text(p,153,fmt(x,Number.isInteger(x)?0:1),"middle");
  }
  svg+=text(right+20,153,"β");
  for(const k of [1-selected,selected]){
    const op=result.options[k],curve=path(b=>height(op.rows,b),Y);
    if(k===selected)svg+='<path d="'+curve+' L'+right+','+bottom+' H'+left+' Z" fill="'+color+'" opacity=".08"/>';
    svg+='<path d="'+curve+'" fill="none" stroke="'+colors[k]+'" stroke-width="'+(k===selected?3:2)+'" '+(k?'stroke-dasharray="7 4"':'')+'/>';
  }
  svg+=text(0,177,"Выгода каждого узла при "+label(selected),"start","font-weight:600;fill:"+color);
  const peak=Math.max(1,...cs.map(c=>c.q));
  for(const c of cs){
    const y=202+c.i*24,map=v=>y-18*v/peak;
    const curve=path(b=>excess(c,b),map),fill=c.kind==="common"?color:"#627b8c";
    svg+=text(5,y-3,names[c.i],"start","font-weight:600");
    svg+=line(left,y,right,y);
    if(c.q>EPS){
      svg+='<path d="'+curve+' L'+right+','+y+' H'+left+' Z" stroke="none" fill="'+fill+'" opacity=".14"/>';
      svg+='<path d="'+curve+'" fill="none" stroke="'+fill+'" stroke-width="1.5"/>';
    }
    if(a.beta!==null&&c.bonus>EPS)svg+='<circle cx="'+X(base)+'" cy="'+map(c.bonus)+'" r="3" fill="'+fill+'"/>';
    svg+=text(w-1,y-3,fmt(c.bonus),"end","fill:"+fill+";font-weight:600");
  }
  if(a.beta!==null){
    const x=X(base);
    svg+=line(x,top,x,bottom,"#1d3343",'stroke-dasharray="4 3" stroke-width="1.5"')+
      line(x,182,x,323,"#1d3343",'stroke-dasharray="4 3" stroke-width="1.5"')+
      '<circle cx="'+x+'" cy="'+Y(a.gain)+'" r="5" stroke="white" stroke-width="2" fill="'+color+'"/>';
  }
  el.innerHTML=svg;
}
function drawNode(c){
  const origin=c.kind==="common"?c.r:c.kind==="local"?c.free:0;
  const position=v=>50+v*37.5;
  const from=position(origin),to=position(c.jump);
  const color=c.kind==="common"?colors[selected]:"#945216";
  const bar=c.kind==="stop"?"":'<i style="left:'+Math.min(from,to)+'%;width:'+Math.abs(from-to)+'%"></i><b style="left:'+from+'%"></b><em style="left:'+to+'%"></em>';
  const description={common:"Общий",local:"Локальный",stop:"Остановка"}[c.kind];
  return '<div class="node"><b>'+names[c.i]+'</b><span><span class="label">Свой</span>'+label(c.local)+'</span><span><span class="badge '+c.kind+'">'+description+'</span></span>'+
    '<span><span class="label">Разрез</span>'+(c.cut===null?"—":label(c.cut))+'</span><span aria-hidden="true" class="path" style="color:'+color+'">'+bar+'</span>'+
    '<span><span class="label">Скачок</span>'+(c.kind==="stop"?"—":'<small>'+jump(origin)+' → </small><b>'+jump(c.jump)+'</b>')+'</span>'+
    '<span><span class="label">Выгода</span>'+fmt(c.bonus)+'</span></div>';
}
function inspect(k){
  selected=k;
  const {price,rho,options,winner}=result,op=options[k];
  for(const t of options){
    const count=t.rows.filter(c=>c.kind==="common").length;
    const id=$("pick"+t.k);
    const tag=winner===null?"":winner===t.k?"Выбран":"Вариант";
    id.innerHTML='<span class="row"><span class="id">'+label(t.k)+'</span><span class="tag">'+tag+'</span></span><strong>+'+fmt(t.gain)+'</strong><small>Участников '+count+' из 6</small>';
    id.setAttribute("aria-pressed",t.k===k);
    id.setAttribute("aria-label","Разобрать "+label(t.k)+", выгода "+fmt(t.gain)+", участников "+count);
  }
  const stat=(l,v)=>'<div><span>'+l+'</span><b>'+fmt(v)+'</b></div>';
  $("score").innerHTML=stat("Без общего",op.base)+"<i>+</i>"+stat("Выгода",op.gain)+"<i>≈</i>"+stat("Балл",op.total);
  const others=op.rows.filter(c=>c.kind==="local"),stopped=op.rows.filter(c=>c.kind==="stop");
  const tie=Math.abs(options[0].gain-options[1].gain)<=EPS;
  const verdict=winner===null?"Общий порог не нужен.":tie?"При равенстве выбран x > 1.":"Побеждает "+label(winner)+".";
  const list=rows=>rows.map(c=>names[c.i]).join(", ");
  const message=winner===null?"Все узлы свободно используют свои пороги.":
    (!others.length&&!stopped.length?"Все шесть узлов участвуют.":(
      (others.length?list(others)+(others.length===1?" платит":" платят")+" за свой порог. ":"")+
      (stopped.length?list(stopped)+(stopped.length===1?" останавливается.":" останавливаются."):"")));
  $("note").innerHTML="<strong>"+verdict+"</strong> "+(winner!==null&&winner!==k?"В альтернативном варианте ":"")+message+" Нажмите на карточку порога для разбора.";
  $("beta").textContent=op.beta===null?(rho===0?"β произволен":"Без участников"):"β = "+fmt(op.beta,3);
  $("marker").style.display=op.beta===null?"none":"";
  $("tableTitle").textContent=winner===null?"Решения без общего порога":"Решения узлов при "+label(k)+(winner!==k?" · альтернатива":"");
  $("nodes").innerHTML=op.rows.map(drawNode).join("");
  const c=op.rows[2],gross=c.z*c.z/12,penalty=c.alpha*((op.beta??c.r)-c.r)**2;
  $("worked").innerHTML="<strong>Узел C при "+label(k)+"</strong><br>Для этого порога z = "+c.z+
    ", балл до стягивания равен "+fmt(gross)+". Лучший свой порог даёт "+fmt(c.best)+
    " до уплаты цены. С учётом цены и права остановиться B = "+fmt(c.backup)+". "+
    (op.beta===null&&rho>0?"Даже без стягивания общий порог не даёт преимущества.":
    "После стягивания балл общего порога равен "+fmt(gross-penalty)+". Выгода участия равна "+fmt(c.bonus)+".");
  const participants=op.rows.filter(c=>c.kind==="common");
  const members=(participants.length===1?"участвует узел ":"участвуют узлы ")+list(participants);
  $("graphText").textContent=winner===null?"Цена равна нулю. Общий порог не даёт дополнительной выгоды.":
    rho===0?"Стягивание отключено. Выбор β не влияет на скачки. В этом варианте "+members+".":
    "При β = "+fmt(op.beta,3)+" "+members+". Сумма высот в этой точке равна "+fmt(op.gain)+". Ниже нуля каждая кривая обрезана.";
  plot();
}
function update(){
  const p=$("price").valueAsNumber,r=$("rho").valueAsNumber;
  $("pv").textContent=fmt(p,1);$("rv").textContent=fmt(r,0);
  document.querySelectorAll("[data-p]").forEach(b=>b.setAttribute("aria-pressed",+b.dataset.p===p&&+b.dataset.r===r));
  result=solution(p,r);
  inspect(result.winner??0);
}
$("counts").innerHTML=counts.map((cs,i)=>"<tr><th>"+names[i]+"</th>"+cs.map(n=>"<td>"+n+"</td>").join("")+"</tr>").join("");
document.querySelectorAll("[data-p]").forEach(b=>b.onclick=()=>{
  $("price").value=b.dataset.p;$("rho").value=b.dataset.r;update();
});
$("price").oninput=$("rho").oninput=update;
$("pick0").onclick=()=>inspect(0);$("pick1").onclick=()=>inspect(1);
window.addEventListener("resize",plot);
update();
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
        with OUTPUT.open("xb") as handle:
            handle.write(html)
        print("Created", OUTPUT.name)
    elif OUTPUT.read_bytes() != html:
        raise ValueError("Geometry.html differs from its generator")
    else:
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
