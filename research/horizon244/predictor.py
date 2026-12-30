"""Offline AdaptiveCanopyBoost SGEMM prediction and calibrated top-three audit."""
import argparse
import gzip
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from research.canopy243.predictor import ENGINE
from research.horizon244 import portable


REFERENCES = (1, 3, 0, 2)
DEFAULT = 4
OUTPUT = ROOT / "results/244/Select.html"


def _model():
    doc = json.loads(gzip.decompress(portable.MODEL.read_bytes()))
    if (len(doc["trees"]) != 601 or [v["x"] for v in doc["examples"]] != portable.export.PROBES
            or doc["names"] != "MWG NWG KWG MDIMC NDIMC MDIMA NDIMB KWI VWM VWN STRM STRN SA SB".split()):
        raise ValueError("Unexpected portable model")
    for v in doc["examples"]:
        if (v["raw"] != portable.export.portable(doc, v["x"]) or
                abs(v["raw"] - doc["examples"][0]["raw"] - sum(v["phi"])) > 1e-10):
            raise ValueError("Invalid example")
    return doc


AUDIT = r"""
"use strict";
const initial=[.5,.5,0,0];
const dot=(q,a)=>q.reduce((s,v,i)=>s+v*a[i],0);
const blend=(a,b,t)=>a.map((v,i)=>(1-t)*v+t*b[i]);
const reserve=q=>q[2]+q[3];
const order=a=>a.map((_,j)=>j).sort((j,k)=>Math.abs(a[k])-Math.abs(a[j])||j-k);
function section(base){
  // The capped simplex is the convex hull of the six half-weight pairs.
  // Intersect all segments, including the diagonals. Extra feasible points
  // are harmless, and coincident heights need no division.
  const pairs=[], level=dot(initial,base);
  for(let i=0;i<4;i++) for(let j=0;j<i;j++){
    const q=[0,0,0,0];q[i]=q[j]=.5;
    pairs.push({q,h:dot(q,base)-level});
  }
  const pts=pairs.filter(r=>r.h===0).map(r=>r.q);
  for(const a of pairs) if(a.h<0) for(const b of pairs) if(b.h>0)
    pts.push(blend(a.q,b.q,-a.h/(b.h-a.h)));
  return pts;
}
function audit(base,values){
  const pts=section(base), col=values[0].map((_,j)=>values.map(row=>row[j]));
  const contributions=q=>col.map(a=>dot(q,a));
  const before=contributions(initial), fields=order(before), top=fields.slice(0,3);
  const far=pts.reduce((a,b)=>reserve(a)>=reserve(b)?a:b);
  let radius=Infinity, boundary=null, witness=null, beyond=null;
  for(const j of top) for(const k of fields.slice(3)) for(const sign of [-1,1]){
    const s=before[j]<0?-1:1;
    const cost=col[j].map((x,i)=>s*x-sign*col[k][i]);
    const d=pts.map(q=>dot(q,cost));
    const worst=d.indexOf(Math.min(...d));
    if(d[worst]>0) continue;
    // Clip the calibrated polytope by one linear violation; its minimum
    // reserve is at a feasible vertex or on a segment crossing the tie.
    function admit(q){
      const r=reserve(q);
      if(r>radius || (r===radius && (beyond||d[worst]===0))) return;
      radius=r;boundary=q;witness={j,k,sign,s};
      beyond=d[worst]<0?pts[worst]:null;
    }
    for(let i=0;i<pts.length;i++) if(d[i]<=0){
      admit(pts[i]);
      if(d[i]<0) for(let u=0;u<pts.length;u++) if(d[u]>0)
        admit(blend(pts[u],pts[i],d[u]/(d[u]-d[i])));
    }
  }
  // Prefer a straight continuation. If the boundary already touches a
  // weight bound, turn toward a feasible point with a strict violation.
  let end=boundary||far, turn=false;
  if(boundary && beyond){
    let scale=Infinity;
    boundary.forEach((v,i)=>{
      const direction=v-initial[i];
      if(direction!==0)scale=Math.min(scale,((direction>0 ? .5 : 0)-initial[i])/direction);
    });
    if(radius>0 && scale>1.08){
      end=blend(initial,boundary,Math.min(scale,1.5));
    }else{
      end=blend(boundary,beyond,.45);
      turn=radius>0;
    }
  }
  const more=!!beyond && reserve(end)>radius;
  if(boundary && !more)end=boundary;
  const limit=reserve(end);
  const tick=boundary?(radius===0?0:more?Math.min(999,Math.max(1,Math.round(1000*radius/limit))):1000):null;
  function sample(v){
    let q;
    if(v===tick)q=boundary.slice();
    else if(tick!==null && v<tick) q=blend(initial,boundary,v/tick);
    else if(tick!==null && v>tick) q=blend(boundary,end,(v-tick)/(1000-tick));
    else q=blend(initial,end,v/1000);
    const phi=contributions(q);
    return {q,phi,t:reserve(q),base:dot(q,base),leaders:order(phi).slice(0,3)};
  }
  return {top,before,radius,witness,boundary,end,more,turn,limit,tick,sample};
}
function analyzer(model,refs){
  const motors=refs.map(e=>engine({...model,examples:[e]}));
  const base=motors.map(e=>e.base);
  return x=>{
    const predictions=motors.map(m=>m.predict(x));
    const raw=predictions[0].raw, values=predictions.map(z=>z.phi);
    return {...audit(base,values),raw,p:predictions[0].p,base,values};
  };
}
"""


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>AdaptiveCanopyBoost · Прогноз SGEMM и устойчивость объяснения</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172a38;--muted:#506576;--line:#dce4e8;--bg:#f4f6f7;--nav:#142e40;--blue:#2850a4;--wash:#edf2fc;--green:#006f61;--red:#af4620;--purple:#824b89}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1460px;margin:auto;padding:0 clamp(16px,2.4vw,36px)}
header{background:var(--nav);color:white}
header>div,.brand,.head,.presets,.eq,.row,.legend,.group,.flags,.weight,.controls,.facts,.axis,.current,.fields,.tracktitle,footer{display:flex;align-items:center;gap:8px}
header>div,.head,.row,.eq,.axis,.tracktitle,footer{justify-content:space-between}
header>div{min-height:50px}
.brand{font-size:16px;font-weight:625;letter-spacing:-.02em}
.brand span{margin-left:5px;border-left:1px solid #6b8190;padding-left:13px;font-size:12px;font-weight:470;color:#d0dce5;letter-spacing:.04em}
.meta{font-size:13px;color:#cddde9}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,2.25vw,34px);line-height:1.16;font-weight:630;letter-spacing:-.04em}
h2{font-size:18px;font-weight:650;letter-spacing:-.025em}
h3{font-size:15px;font-weight:620}
button,input,summary{font:inherit;color:inherit;cursor:pointer}
button{border:1px solid var(--line);border-radius:7px;padding:4px 10px;background:white;font-size:13px;font-weight:560}
button:disabled{opacity:.42;cursor:default}
button:hover:not(:disabled){background:var(--wash);border-color:#9bb2d6}
button[aria-pressed=true],button[aria-pressed=true]:hover:not(:disabled){background:var(--blue);color:white;border-color:var(--blue)}
:focus-visible{outline:3px solid #7a9cd8;outline-offset:3px}
code,.mono{font:600 13px Consolas,monospace}
.head{margin:18px 0 15px;flex-wrap:wrap;gap:10px}
.head p{margin-top:5px;color:var(--muted)}
.presets{gap:4px;color:var(--muted);font-size:13px}
.presets span{margin-right:5px}
.presets button{min-width:32px;padding:6px 9px}
.panel{display:grid;grid-template-columns:1.1fr 1.05fr 1fr 1fr;gap:1px;border-radius:13px;overflow:hidden;background:#d7e0e4;border:1px solid #d7e0e4}
.fact{padding:10px 18px;display:grid;align-items:center;gap:2px;background:#fff}
.fact:first-child{background:var(--nav);color:#fff}
.fact:last-child{color:#213f86;background:#e8effb}
.label,.small,.muted,.caption,.legend,footer{font-size:12.5px;color:var(--muted)}
.fact:first-child .label{color:#c6dee9}
.fact:last-child .label{color:#415e96}
.fact b{font-size:24px;line-height:1.25;font-weight:620;letter-spacing:-.024em}
.layout{display:grid;gap:13px;grid-template-columns:minmax(295px,.86fr) minmax(365px,1.17fr) minmax(320px,1fr);margin:13px 0}
.card{min-width:0;background:white;border-radius:14px;padding:15px 17px;border:1px solid var(--line)}
.card h2{margin-bottom:5px}
.caption{line-height:1.45}
.config .caption{margin-bottom:9px}
.group{margin:11px 0 4px;font-size:12px;font-weight:570;color:var(--muted)}
.param{min-height:32px;display:grid;grid-template-columns:62px 1fr;align-items:center}
.controls{gap:4px}
.controls button{flex:1;padding:2px 3px;min-height:27px;font-size:12.5px;font-weight:550;min-width:0;border-radius:5px}
.boost{color:var(--green)}
.drag{color:var(--red)}
.legend{margin:8px 0 6px;flex-wrap:wrap;gap:10px;font-size:12px}
.key:before{display:inline-block;content:"";width:8px;height:8px;background:currentColor;border-radius:2px;margin-right:5px}
.notch:before{display:inline-block;content:"";width:2px;height:11px;background:#293946;margin-right:6px;vertical-align:-1px}
.column{display:grid;grid-template-columns:60px 1fr 65px 65px;align-items:center;gap:6px;min-height:31px;padding:0 6px;text-align:right;font-size:13px;border-bottom:1px solid #edf1f3}
.column>span:first-child,.column code{text-align:left}
.column code{display:flex;align-items:center;gap:4px}
.column.headrow{font-size:11.5px;color:var(--muted)}
.column.headrow span:nth-child(2){text-align:center}
.column.focus{background:#edf3fc;border-radius:5px}
.column.other{background:#f7eff8;border-radius:5px}
.focus code{color:var(--blue)}.other code{color:var(--purple)}
.ind{display:inline-block;font:600 11px/19px "Segoe UI",Arial,sans-serif;min-width:17px;border-radius:4px;text-align:center;background:#e9eef2;color:#253f53}
.ind:empty{background:transparent}
.bar,.wbar{height:8px;border-radius:3px;background:#f0f3f5;position:relative}
.bar:after{content:"";width:1px;height:14px;background:#b9c9d1;position:absolute;left:50%;top:-3px}
.bar i,.wbar i{position:absolute;height:100%;border-radius:2px;top:0}
.bar em{position:absolute;top:-3px;height:14px;width:2px;background:#253846;z-index:1;transform:translateX(-1px)}
.eq{border-top:1px solid var(--line);margin-top:10px;padding-top:10px;text-align:center;gap:4px;font-size:11.5px;color:var(--muted)}
.eq b{font-size:14px;display:block;margin-top:3px;color:var(--ink);font-weight:610}
.eq i{font-size:14px;font-style:normal}
.pill{display:inline-flex;align-items:center;margin-bottom:4px;border-radius:6px;padding:3px 8px;font-size:12px;color:var(--blue);background:var(--wash);font-weight:590}
.flags{gap:5px;flex-wrap:wrap}
.chip{padding:3px 5px;color:var(--ink);background:#edf1f4;border-radius:5px;font:600 13px Consolas,monospace}
.chip.lost{background:var(--wash);color:var(--blue)}
.chip.added{background:#f5eafa;color:var(--purple)}
.row{flex-wrap:wrap}
.tracktitle{margin:9px 0 5px;gap:4px;flex-wrap:wrap}
.tracktitle .tag{font-weight:600;white-space:nowrap;font-size:13px}
.lineA{color:var(--blue)}.lineB{color:var(--purple)}
.tag:before{content:"";width:15px;display:inline-block;border-top:3px solid currentColor;vertical-align:3px;margin-right:4px}
.tag.lineB:before{border-top-style:dashed}
#plot{width:100%;height:130px;display:block;touch-action:pan-y;cursor:crosshair}
.slider{padding:8px 10px 9px;border-radius:9px;background:#f4f6fa;font-size:13px}
.slider output{color:var(--blue);font-size:16px;font-weight:620}
#path{width:100%;accent-color:var(--blue);display:block;height:16px;margin:6px 0 7px}
.slider .controls button{font-size:12px;padding:3px 1px}
#state{min-height:48px;margin:8px 0 4px;font-size:13px;color:var(--muted)}
#state b{color:var(--ink);font-weight:600}
.wtitle{margin:9px 0 4px;border-top:1px solid var(--line);padding-top:8px}
.weight{display:grid;grid-template-columns:70px 61px 1fr 60px;gap:7px;text-align:right;font-size:12.5px;min-height:28px}
.weight.h{color:var(--muted);font-size:11.5px;min-height:20px}
.weight.h span:nth-child(3){text-align:center}
.weight span:first-child{text-align:left}
.weight b{font-weight:600}
.wbar i{left:0;background:#64819a}
.weight.reserve .wbar i{background:var(--purple)}
.weight.reserve b{color:var(--purple)}
.notes{margin:8px 3px 4px}
.audit .notes{margin:10px 0 0;padding-top:8px;border-top:1px solid var(--line)}
#review{display:none}
details{border-top:1px solid #d8e1e6;margin:11px 3px 0}
summary{font-size:14px;font-weight:610;cursor:pointer;list-style:none;padding:11px 0 6px}
summary:after{content:"+";float:right;font-size:19px;line-height:1;color:#586e7b}
summary::-webkit-details-marker{display:none}
details[open] summary:after{content:"−"}
.text{display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:6px 0 10px;color:#445867}
.text p{margin:0 0 9px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}
th,td{text-align:right;border-top:1px solid var(--line);padding:6px}
th:first-child,td:first-child{text-align:left}
.scroller{overflow-x:auto;background:white;border-radius:8px;margin:8px 0 12px}
footer{padding:12px 0 18px;flex-wrap:wrap}
@media(min-width:1130px) and (max-height:840px){
 header>div{min-height:43px}.head{margin:12px 0}.head p{font-size:13px}.fact{padding:8px 16px}.fact b{font-size:22px}
 .layout{margin:10px 0;gap:11px}.card{padding:12px 15px}.group{margin:6px 0 2px}.param{min-height:28px}
 .param button{min-height:25px}.column{min-height:27px}#plot{height:104px}.weight{min-height:25px}#state{min-height:39px;margin:7px 0}
 .wtitle{margin-top:7px;padding-top:6px}.eq{margin-top:6px;padding-top:6px}
}
@media(max-width:1150px){
 main,header>div{padding-left:15px;padding-right:15px}.layout{grid-template-columns:minmax(238px,.82fr) minmax(308px,1.1fr) minmax(310px,1fr);gap:10px}
 .card{padding:13px 11px}.param{grid-template-columns:47px 1fr}.param code{font-size:12px}
 .column{grid-template-columns:56px 1fr 56px 56px;gap:4px;font-size:12px;padding:0 4px}.column code{font-size:12px}
 .weight{grid-template-columns:68px 52px 1fr 57px;font-size:12px}.fact{padding:10px 12px}.fact b{font-size:22px}
 .head p{font-size:13px}.head{margin-top:14px}.presets{font-size:12px}
}
@media(max-width:930px){
 .layout{grid-template-columns:1fr 1fr;grid-template-areas:"scores audit" "config config"}.config{grid-area:config}.scores{grid-area:scores}.audit{grid-area:audit}
 #params{display:grid;grid-template-columns:1fr 1fr;gap:6px 24px}.card{padding:14px}
 .meta{font-size:12px}.brand{font-size:15px}.panel{grid-template-columns:1fr 1fr}
 #review{display:block;width:100%;margin-top:9px;padding:8px 4px;background:var(--wash);color:var(--blue)}
}
@media(max-width:675px){
 .layout{grid-template-columns:1fr;grid-template-areas:"audit" "config" "scores"}
 .text{grid-template-columns:1fr;gap:2px}.brand span{display:none}.brand{font-size:14px}
 header>div{min-height:45px}.meta{font-size:11.5px}.head p{font-size:13px}
 .card{padding:14px}main,header>div{padding-left:11px;padding-right:11px}
 .label{font-size:11.5px}.fact b{font-size:20px}.caption{font-size:12.5px}
 .column{min-height:32px;font-size:13px}.fact{padding:9px 11px}.row h2{font-size:18px}
 .presets{flex-wrap:wrap}#params{display:block}.param{grid-template-columns:63px 1fr;min-height:36px}.param code{font-size:13px}
 .controls button{min-height:31px}.weight{min-height:30px}.head{margin:14px 0}.panel{margin-top:10px}
 #plot{height:140px}.small{font-size:12px}
}
@media(max-width:380px){
 .card{padding:11px}.fact{padding:8px}.fact b{font-size:18px}.fact .label{font-size:11px}
 .column{min-height:29px;font-size:12px}.brand{font-size:13px}.brand svg{display:none}
 .eq b{font-size:13px}.eq{font-size:10px}.presets button{min-width:28px;padding:5px 6px}
 .slider .controls button{font-size:11.5px}.weight{grid-template-columns:61px 54px 1fr 54px}.meta{max-width:98px;text-align:right}
}
</style>
</head>
<body>
<header><div>
 <div class="brand"><svg width="26" height="24" viewBox="0 0 26 24" aria-hidden="true"><path d="M2 5L24 17" stroke="#76e1cc" stroke-width="2.7"/><path d="M2 17L24 5" stroke="#fba181" stroke-width="2.7"/><circle cx="13" cy="11" r="3" fill="white"/></svg>AdaptiveCanopyBoost <span>SGEMM · 244</span></div>
 <span class="meta">Режим free · 601 дерево</span>
</div></header>
<main>
 <div class="head"><div><h1>Один прогноз, разные объяснения</h1>
 <p>Меняйте параметры ядра или веса опор. От весов зависит только объяснение.</p></div>
 <div class="presets" id="cases"><span>Примеры</span></div></div>
 <div class="panel" aria-live="polite">
  <div class="fact"><span class="label">Вероятность уложиться в 100&nbsp;мс</span><b id="prob"></b></div>
  <div class="fact"><span class="label">Логит объекта</span><b id="raw"></b></div>
  <div class="fact"><span class="label">Средний логит опор</span><b id="base"></b></div>
  <div class="fact"><span class="label">Перенос до ничьей</span><b id="radius"></b></div>
 </div>
 <noscript>Для расчёта прогноза и объяснений нужен JavaScript.</noscript>
 <div class="layout">
  <section class="card config"><h2>Параметры SGEMM</h2>
   <p class="caption">Медиана четырёх замеров умножения двух матриц 2048 × 2048 на одной видеокарте.</p>
   <div id="params"></div>
   <button id="review" aria-live="polite"></button>
  </section>
  <section class="card scores"><h2>Вклады Шепли в логит</h2>
   <p class="caption">Строки отсортированы по начальному модулю вклада. Цифрами отмечены места в текущей тройке.</p>
   <div class="legend"><span class="key boost">Плюс</span><span class="key drag">Минус</span><span class="notch">Старт</span><span id="scale"></span></div>
   <div class="column headrow"><span>Поле</span><span>Вклад</span><span>Старт</span><span>Сейчас</span></div>
   <div id="columns"></div>
   <div class="eq"><span>Средний логит<b id="offset"></b></span><i>+</i><span>Сумма вкладов<b id="sum"></b></span><i>=</i><span>Логит объекта<b id="right"></b></span></div>
  </section>
  <section class="card audit">
   <div class="row"><h2>Устойчивость тройки</h2><span class="pill" id="badge"></span></div>
   <div class="row"><span class="small" id="now"></span><div class="flags" id="trio"></div></div>
   <div class="tracktitle"><span class="tag lineA" id="first"></span><span class="small">Модуль вклада</span><span class="tag lineB" id="rival"></span></div>
   <svg id="plot" role="img" aria-label="Модули двух конкурирующих вкладов в зависимости от переноса веса"></svg>
   <div class="slider"><div class="row"><label for="path">Вес на резервных опорах</label><output id="portion" for="path"></output></div>
    <input id="path" type="range" min="0" max="1000" step="1" value="0">
    <div class="controls"><button id="start">Старт</button><button id="tie">Граница</button><button id="continue">Дальше</button></div>
   </div>
   <div id="state" role="status"></div>
   <div class="row wtitle"><h3>Веса опор</h3><span class="small">Не более ½ на строку</span></div>
   <div class="weight h"><span>Пример</span><span>Логит</span><span>0 — 50 %</span><span>Вес</span></div>
   <div id="weights"></div>
   <p class="notes small">Стартовые опоры имеют веса по 50 %. В резерв можно передавать вес при сохранении среднего логита.</p>
  </section>
 </div>
 <p class="notes small">Примеры составлены вручную. Совместимость параметров не проверяется. Страница применяет обученную модель и не запускает ядро на видеокарте.</p>
 <details>
  <summary>Как проверить границу и прочитать график</summary>
  <div class="text">
   <div><p>В начале две основные опоры имеют веса по ½. Ещё две опоры образуют резерв. Ползунок меняет веса при сохранении суммы 1 и среднего логита опор. Общий вес резерва равен расстоянию полной вариации до начального распределения.</p>
    <p>Для каждой опоры отдельно вычислен вклад каждого поля в логит по всем порядкам подстановки. Деревья позволяют пропускать не влияющие на результат поля. Вклад для смеси опор — взвешенная сумма этих значений. Фиксация среднего логита сохраняет сумму вкладов, но допускает перераспределение между полями.</p>
    <p>Устойчивость требует, чтобы три исходных поля сохраняли знаки, а каждое из них строго опережало по модулю все остальные поля. Внутренний порядок тройки свободен. При исходном равенстве порядок определяется номером поля.</p></div>
   <div><p>Для каждой пары из исходной тройки и остальных полей перебраны оба знака соперника. Отдельно решена задача минимального переноса до равенства вкладов с учётом знаков. Проверяются пересечения отрезков между допустимыми вершинами. Расчёт в двойной точности без дополнительного запаса. Цифры на экране округлены.</p>
    <p>График показывает одну траекторию до ближайшей границы и, когда возможно, её продолжение. При достижении ограничения на один из весов траектория может повернуть. Место на самой границе не присуждается. Если граница недостижима, показан путь к наибольшему допустимому переносу.</p>
    <p>Здесь использованы четыре искусственные опоры. Это отдельная проверка конкретной конфигурации. Её радиус зависит от этих опор и отличается по постановке от аудита на восьми обучающих строках.</p></div>
  </div>
 </details>
 <details>
  <summary>Опоры и вклады до усреднения</summary>
  <p class="small">Каждая колонка вкладов вычислена от одной фиксированной опоры до текущего объекта. Параметры опор указаны рядом.</p>
  <div class="scroller"><table id="single"></table></div>
 </details>
 <footer><span>SGEMM · Первый подбор 243011. Валидация выбрала free из canopy и free. Модель обучена на 193 280 конфигурациях.</span>
  <span>Источник UCI · E. Paredes, R. Ballester-Ripoll (2017) · DOI 10.24432/C5MK70 · CC BY 4.0</span></footer>
</main>
<script type="application/json" id="model">__MODEL__</script>
<script id="algorithm">__ENGINE__
__AUDIT__</script>
<script id="ui">
"use strict";
const $=id=>document.getElementById(id);
const model=JSON.parse($("model").textContent),{names,levels,examples}=model;
const ids=__REFS__,home=__DEFAULT__, refs=ids.map(i=>examples[i]);
const predict=analyzer(model,refs);
const fmt=(x,k=3)=>(Math.abs(x)<.5*10**(-k)?0:x).toFixed(k).replace(".",",").replace("-","−");
const signed=(x,k=3)=>(x>=.5*10**(-k)?"+":"")+fmt(x,k);
const pct=x=>x>0&&x<.000001?"< 0,0001 %":x<1&&x>.999999?"> 99,9999 %":fmt(100*x,x<.001||x>.999?4:2)+" %";
const tips=["Размер блока по M","Размер блока по N","Размер блока по K","Потоки по M","Потоки по N","Локальная память A","Локальная память B","Развёртка цикла","Ширина вектора по M","Ширина вектора по N","Шаг доступа по M","Шаг доступа по N","Кэширование блока A","Кэширование блока B"];
const blocks=[[0,3,"Размеры блока"],[3,7,"Потоки и локальная память"],[7,10,"Развёртка и векторы"],[10,14,"Шаг доступа и кэширование"]];
$("cases").innerHTML+=examples.map((e,i)=>'<button data-idx="'+i+'">'+(i===home?"Старт":i+1)+'</button>').join("");
$("params").innerHTML=blocks.map(([from,to,label])=>'<div><div class="group">'+label+'</div>'+
 names.map((name,j)=>j<from||j>=to?"":'<div class="param"><code title="'+tips[j]+'">'+name+'</code>'+
 '<div class="controls" role="group" aria-label="'+tips[j]+'">'+levels[j].map(v=>
 '<button data-col="'+j+'" data-v="'+v+'" aria-label="'+name+' '+v+'">'+v+'</button>').join("")+'</div></div>').join("")+'</div>').join("");
$("weights").innerHTML=refs.map((r,i)=>'<div class="weight '+(i>=2?"reserve":"")+'"><span>'+
 (i>=2?"Резерв ":"Фон ")+(ids[i]+1)+'</span><span>'+fmt(r.raw,2)+'</span><div class="wbar"><i id="bar'+i+'"></i></div><b id="q'+i+'"></b></div>').join("");
let x,info,pair,scale,current,step,graph;
function choose(z){
 x=z.slice(); info=predict(x);
 const {raw,p,top,before,radius,tick,witness,limit,more}=info;
 const offset=dot(initial,info.base);
 $("prob").textContent=pct(p);
 $("review").textContent="↑ К объяснению · прогноз "+pct(p);
 $("base").textContent=fmt(offset,5);
 $("raw").textContent=fmt(raw,5);
 $("radius").textContent=witness?pct(radius):"Недостижим";
 $("radius").title=witness?fmt(radius,12):"Строгий состав сохраняется на всём допустимом множестве";
 $("path").disabled=limit===0;
 $("tie").disabled=tick===null;
 $("continue").disabled=witness?!more:limit===0;
 $("continue").textContent=witness?"Дальше":"Предел";
 $("tie").textContent=witness?"Граница":"Нет ничьей";
 document.querySelectorAll("[data-idx]").forEach(b=>b.setAttribute("aria-pressed",x.every((v,j)=>examples[b.dataset.idx].x[j]===v)));
 document.querySelectorAll("[data-col]").forEach(b=>b.setAttribute("aria-pressed",x[b.dataset.col]===Number(b.dataset.v)));
 const ranking=order(before);
 pair=witness?[witness.j,witness.k]:ranking.slice(2,4);
 const peaks=[before,info.sample(tick??1000).phi,info.sample(1000).phi];
 scale=Math.max(.1,Math.ceil(10*Math.max(...peaks.flat().map(Math.abs)))/10);
 $("scale").textContent="Шкала ±"+fmt(scale,1);
 $("columns").innerHTML=ranking.map(j=>{
   const focus=pair[0]===j?"focus":pair[1]===j?"other":"";
   return '<div class="column '+focus+'"><code title="'+tips[j]+'"><span class="ind" id="rank'+j+
    '"></span>'+names[j]+'</code><div class="bar"><em style="left:'+(50+50*before[j]/scale)+
    '%"></em><i id="fill'+j+'"></i></div><span class="muted" title="'+fmt(before[j],10)+'">'+
    signed(before[j])+'</span><b id="effect'+j+'"></b></div>';
 }).join("");
 $("single").innerHTML='<thead><tr><th>Поле</th><th>Объект</th>'+ids.map(i=>'<th>Опора '+(i+1)+'</th>').join("")+
 '</tr></thead><tbody>'+names.map((n,j)=>'<tr><td>'+n+'</td><td>'+x[j]+'</td>'+
  refs.map((r,i)=>'<td>'+r.x[j]+' · '+signed(info.values[i][j],6)+'</td>').join("")+'</tr>').join("")+
 '<tr><th>Логит</th><th>'+fmt(raw,6)+'</th>'+info.base.map(v=>'<th>'+fmt(v,6)+'</th>').join("")+'</tr></tbody>';
 step=0;
 draw();
}
function draw(){
 const {tick,sample}=info, [a,b]=pair, svg=$("plot");
 const w=svg.clientWidth,h=svg.clientHeight, L=38,R=w-25,T=15,B=h-24;
 const value=(i,j)=>Math.abs(sample(i).phi[j]);
 const top=Math.max(.001,...[0,tick??0,1000].flatMap(t=>[value(t,a),value(t,b)]));
 const xx=t=>L+(R-L)*t/1000,yy=y=>B-(B-T)*y/top;
 const line=(u,v,U,V,c="#dee5e9",dash="none")=>'<line x1="'+u+'" x2="'+U+'" y1="'+v+'" y2="'+V+
   '" stroke="'+c+'" stroke-width="1" stroke-dasharray="'+dash+'"/>';
 const text=(x,y,s,c="#566877",a="middle")=>'<text x="'+x+'" y="'+y+
   '" text-anchor="'+a+'" fill="'+c+'" font-size="11">'+s+'</text>';
 let html="";
 for(const f of [0,.5,1]){
    html+=line(L,yy(f*top),R,yy(f*top))+text(L-6,yy(f*top)+4,fmt(f*top,top>=10?1:top>=.1?2:3),"#566877","end");
 }
 const colors=["#2850a4","#824b89"];
 if(tick!==null){
   html+=line(xx(tick),T-4,xx(tick),B+3,"#6e808d","3 3");
   const u=Math.max(L,Math.min(R-7,xx(tick)));
   html+=text(u,B+16,pct(info.radius),colors[0]);
 }
 if(tick===null||xx(tick)-L>44)html+=text(L,B+16,"0 %");
 if(info.limit>0&&(tick===null||R-xx(tick)>65))html+=text(R-4,B+16,pct(info.limit));
 pair.forEach((j,i)=>{
   let d="";
   const stops=[0,...(tick>0 && tick<1000?[tick]:[]),1000];
   for(let r=1;r<stops.length;r++){
     const l=stops[r-1],u=stops[r],left=sample(l).phi[j],right=sample(u).phi[j];
     if(l===0)d+="M"+L+" "+yy(Math.abs(left));
     if(left*right<0)d+="L"+xx(l+(u-l)*left/(left-right))+" "+B;
     d+="L"+xx(u)+" "+yy(Math.abs(right));
   }
   html+='<path d="'+d+'" stroke="'+colors[i]+'" stroke-width="2.4" stroke-dasharray="'+
    (i?"6 3":"none")+'" stroke-linejoin="round" fill="none"/>';
 });
 svg.setAttribute("viewBox","0 0 "+w+" "+h);
 svg.innerHTML=html+'<g id="pointer"></g>';
 graph={L,R,point:(v,phi)=>line(xx(v),T-4,xx(v),B,"#213a4d")+
   pair.map((j,i)=>'<circle cx="'+xx(v)+'" cy="'+yy(Math.abs(phi[j]))+'" r="'+(i?"3.7":"5.8")+
       '" fill="'+colors[i]+'" stroke="white" stroke-width="1.2"/>').join("")};
 seek(step);
}
function seek(v){
 step=v;current=info.sample(v);
 const {q,phi,t,base,leaders}=current;
 const {tick,top,before,witness,turn}=info;
 const tie=v===tick;
 if(Math.abs(base-dot(initial,info.base))>1e-10 || Math.abs(base+phi.reduce((s,z)=>s+z,0)-info.raw)>1e-8)
   throw Error("Нарушена сумма вкладов или средний логит");
 $("path").value=v;
 $("path").setAttribute("aria-valuetext",pct(t));
 $("portion").textContent=pct(t);
 $("pointer").innerHTML=graph.point(v,phi);
 $("first").textContent=names[pair[0]]+" "+fmt(Math.abs(phi[pair[0]]));
 $("rival").textContent=names[pair[1]]+" "+fmt(Math.abs(phi[pair[1]]));
 $("offset").textContent=fmt(base,4);
 $("right").textContent=fmt(info.raw,4);
 $("sum").textContent=fmt(phi.reduce((s,z)=>s+z,0),4);
 for(const [id,k] of [["start",0],["tie",tick],["continue",1000]])
   $(id).setAttribute("aria-pressed",v===k);
 q.forEach((weight,i)=>{
   $("bar"+i).style.width=(weight*200)+"%";
   $("q"+i).textContent=fmt(weight*100,2)+" %";
   $("q"+i).title=fmt(weight,12);
 });
 const ranks=tie?leaders.filter(j=>!pair.includes(j)):leaders;
 phi.forEach((val,j)=>{
   const m=50*val/scale,bar=$("fill"+j);
   bar.style.width=Math.abs(m)+"%";bar.style.left=(50+Math.min(0,m))+"%";
   bar.style.background=val<0?"var(--red)":"var(--green)";
   $("rank"+j).textContent=tie&&pair.includes(j)?"=":ranks.includes(j)?ranks.indexOf(j)+1:"";
   const e=$("effect"+j);
   e.textContent=signed(val);e.title=fmt(val,10);e.className=val<0?"drag":val>0?"boost":"";
 });
 const lost=top.filter(j=>!leaders.includes(j)), gained=leaders.filter(j=>!top.includes(j));
 const sign=top.some(j=>phi[j]*before[j]<=0);
 const labels=js=>js.map(j=>names[j]).join(", ");
 $("trio").innerHTML=(tie?pair:leaders).map(j=>'<span class="chip '+
  (j===pair[0]?"lost":j===pair[1]?"added":"")+'">'+names[j]+'</span>').join(tie?' = ':'');
 $("now").textContent=tie?"На границе":"Сейчас";
 $("badge").textContent=tie?"Ничья":lost.length?"Смена тройки":sign?"Смена знака":"Состав сохранён";
 const message=tie?("По модулю "+names[pair[0]]+" и "+names[pair[1]]+" равны. Строгого преимущества больше нет."):
   lost.length?(lost.length===1?labels(gained)+" теперь в тройке вместо "+labels(lost)+".":"Вышли из тройки "+labels(lost)+". Вошли "+labels(gained)+"."):
   sign?"Хотя бы один из исходных вкладов утратил знак.":
   witness?(v<tick?names[pair[0]]+" и "+names[pair[1]]+" сравняются по модулю при "+pct(info.radius)+".":
       "Сейчас исходные поля снова впереди."):
   "На допустимых весах ничья недостижима.";
 $("state").innerHTML="<b>Старт · "+labels(top)+".</b> "+message+
    (turn&&v>tick?" После границы направление переноса изменилось.":"");
}
function move(e){
 const u=(e.clientX-$("plot").getBoundingClientRect().left-graph.L)/(graph.R-graph.L);
 if(info.limit>0)seek(Math.round(1000*Math.max(0,Math.min(1,u))));
}
$("plot").onpointerdown=e=>{$("plot").setPointerCapture(e.pointerId);move(e)};
$("plot").onpointermove=e=>{if($("plot").hasPointerCapture(e.pointerId))move(e)};
$("path").oninput=e=>seek(Number(e.target.value));
$("start").onclick=()=>seek(0);
$("tie").onclick=()=>seek(info.tick);
$("continue").onclick=()=>seek(1000);
$("review").onclick=()=>document.querySelector(".panel").scrollIntoView();
$("cases").onclick=e=>{const b=e.target.closest("[data-idx]");if(b)choose(examples[b.dataset.idx].x)};
$("params").onclick=e=>{
 const b=e.target.closest("[data-col]");
 if(b){const y=x.slice();y[b.dataset.col]=Number(b.dataset.v);choose(y)}
};
window.addEventListener("resize",draw);
choose(examples[home].x);
</script>
</body></html>
"""


def render() -> bytes:
    data = json.dumps(_model(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (PAGE.replace("__MODEL__", data).replace("__ENGINE__", ENGINE)
            .replace("__AUDIT__", AUDIT).replace("__REFS__", json.dumps(REFERENCES))
            .replace("__DEFAULT__", str(DEFAULT)).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = render()
    if args.build:
        OUTPUT.write_bytes(page)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != page:
        raise SystemExit("Missing or changed Select.html")
    print("Built" if args.build else "Verified", OUTPUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
