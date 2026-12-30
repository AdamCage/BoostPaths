"""Generate and byte-check the standalone two-model AngleBoost explainer."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.angle245 import portable


OUTPUT = portable.OUT / "Explain.html"

# This block also runs independently in the numerical tests with Node.js.
ENGINE = r"""
"use strict";
function encode(model, x) {
  if (x.length!==model.names.length || !x.every(Number.isFinite)) throw Error("Неверные значения");
  return x.map((v,j)=>{
    const cuts=model.thresholds[j];
    let l=0,h=cuts.length;
    while(l<h){
      const m=(l+h)>>1;
      if(v>cuts[m])l=m+1; else h=m;
    }
    return l;
  });
}
function leaf(rules,bins,steps=null){
  let k=0;
  while(k<rules.length&&rules[k][0]>=0){
    const rule=rules[k], i=Number(bins[rule[0]]>rule[1]), j=Number(bins[rule[2]]>rule[3]);
    const side=(rule[4]>>(2*i+j))&1, next=2*k+1+side;
    if(steps)steps.push({k,rule,i,j,side,next});
    k=next;
  }
  return k;
}
function path(model,x,t){
  const steps=[], index=leaf(model.rules[t],encode(model,x),steps);
  return {steps,index,value:model.values[t][index]};
}
function predictBins(model,bins){
  let total=model.intercept;
  for(let t=0;t<model.rules.length;t++){
    total+=model.values[t][leaf(model.rules[t],bins)];
  }
  return total;
}
function probability(z){
  const r=Math.exp(-Math.abs(z));
  return z>=0 ? 1/(1+r) : r/(1+r);
}
function explain(model,x,reference){
  const a=encode(model,x), b=encode(model,reference), d=a.length, n=1<<d;
  const game=new Float64Array(n), sizes=new Uint8Array(n), bins=new Int32Array(d);
  for(let s=0;s<n;s++){
    sizes[s]=sizes[s>>1]+(s&1);
    for(let j=0;j<d;j++)bins[j]=(s&(1<<j))?a[j]:b[j];
    game[s]=predictBins(model,bins);
  }
  // For each player, average gains at each predecessor count with equal weight.
  const phi=[], marginal=[];
  for(let j=0;j<d;j++){
    const bit=1<<j, sums=new Float64Array(d), counts=new Int32Array(d);
    for(let s=0;s<n;s++)if(!(s&bit)){
      const k=sizes[s];
      sums[k]+=game[s|bit]-game[s];
      counts[k]++;
    }
    const means=Array.from(sums,(z,k)=>z/counts[k]);
    marginal.push(means);
    phi.push(means.reduce((u,v)=>u+v,0)/d);
  }
  const base=game[0], raw=game[n-1], sum=phi.reduce((u,v)=>u+v,0);
  return {base,raw,sum,phi,marginal,n,game,prob:probability(raw),refProb:probability(base),
          error:Math.abs(raw-base-sum)};
}
"""


def render() -> bytes:
    models = portable.load()
    payload = json.dumps(models, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__MODELS__", payload).replace("__ENGINE__", ENGINE).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>AngleBoost · Из чего складывается прогноз</title>
<style>
:root{
 --nav:#112c3f;--ink:#172e3e;--muted:#526978;--line:#d7e2e8;--soft:#f1f5f8;--paper:#fff;
 --blue:#2653b4;--blue2:#e9f0fd;--pos:#00725e;--neg:#ad4624;--pos-bg:#dff4ef;--neg-bg:#fbe9df;
 --shadow:0 2px 6px #16394e07;
}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:var(--ink);font:14px/1.45 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
header{background:var(--nav);color:white}
header>div,main{max-width:1340px;margin:auto;padding:0 clamp(16px,3vw,40px)}
header>div,.brand,nav,.hero,.row,.segment,.chip,.pathHead,.ruleTop,.control,.foot,.formula,.under,.chartHead,.banner{display:flex;align-items:center;gap:12px}
header>div,.row,.hero,.pathHead,.foot,.under,.ruleTop,.chartHead{justify-content:space-between}
header>div{min-height:51px}
.brand{font-size:17px;font-weight:650;letter-spacing:-.4px;gap:9px}
.brand span{border-left:1px solid #79919c;padding-left:13px;font-size:12px;letter-spacing:.04em;font-weight:500;color:#d4e4ee;margin-left:4px}
nav{gap:20px}
a{color:inherit;text-underline-offset:3px}
nav a{text-decoration:none;color:#eef6fa;font-size:13px}
nav a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,2.55vw,34px);line-height:1.16;font-weight:650;letter-spacing:-.034em}
h2{font-size:20px;letter-spacing:-.025em;line-height:1.25;font-weight:640}
h3{font-size:16px;font-weight:620;letter-spacing:-.02em}
.small,.label,.lead,.caption,.foot,.hint{color:var(--muted)}
.lead{font-size:14px;margin-top:6px;max-width:820px}
.small,.caption,.foot{font-size:12.5px}
.label,.hint{font-size:12px}
.eyebrow{font-size:11.5px;letter-spacing:.085em;text-transform:uppercase;font-weight:650;color:#44617a}
.mono{font:12px/1.45 Consolas,monospace;overflow-wrap:anywhere}
button,select,input,summary{font:inherit;color:inherit}
button,select,summary,input[type=range]{cursor:pointer}
input,select,button{background:white;border:1px solid #c9d7e0;border-radius:7px;min-width:0;max-width:100%}
button,select{font-size:12.5px;line-height:1.35;font-weight:560;padding:6px 10px}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #81a8e8;outline-offset:2px}
button:hover,select:hover{border-color:#90a8c1;background:#f0f5fb}
button[aria-pressed=true]{color:var(--blue);background:var(--blue2);border-color:#ccdcfa}
button:disabled{opacity:.5;cursor:default}
button svg{vertical-align:middle}
.hero{margin:20px 0 16px;gap:20px}
.segment{border:1px solid #ccdbe4;background:#fff;border-radius:10px;padding:3px;gap:2px;width:fit-content}
.segment button{border:0;color:#435d70;padding:6px 13px;border-radius:7px;white-space:nowrap;line-height:1.45}
.segment button[aria-pressed=true]{background:var(--blue);color:#fff}
#tasks button{font-size:14px;padding:8px 18px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow);min-width:0}
.workspace{display:grid;grid-template-columns:1fr 1.06fr;gap:15px;align-items:stretch}
.row,.under,.chartHead,.ruleTop,.control,.foot,.pathHead{flex-wrap:wrap}
.chip{display:inline-flex;font-size:11.5px;color:#36567b;background:#eef3f9;padding:4px 8px;line-height:1.4;border-radius:6px;font-weight:620;gap:5px}
.chip:before{content:"";width:6px;height:6px;border-radius:50%;background:#4778b5}
.tools{display:flex;align-items:center;gap:5px}
.tools button{padding:5px 8px}
.fields{margin:10px -6px 7px}
.field{display:grid;grid-template-columns:1.48fr 1fr 1fr;gap:10px;align-items:center;padding:5px 6px;border-radius:7px}
.head{padding-top:2px;padding-bottom:7px;border-radius:0;border-bottom:1px solid #e6edf2;margin-bottom:3px}
.head label{display:grid;gap:4px;font-size:12px;color:var(--muted);font-weight:550;min-width:0}
.head label:first-of-type{color:var(--blue)}
.head select{width:100%;font-size:12.5px;padding:6px}
.head p{line-height:1.45}
.field:not(.head):hover{background:#f6f9fb}
.field[data-active=true]{background:#edf3fd}
.field input{width:100%;padding:6px 9px;text-align:right;font-size:14px;letter-spacing:.01em;font-weight:510}
.field input[data-side=x]{color:#1b489f;font-weight:620;border-color:#bbcee9}
.field input[aria-invalid=true]{border:2px solid #be451e;background:#fff4ed}
.field input[data-out=true]{border-color:#cf7a47;background:#fff9f3}
.fieldName{display:grid;gap:1px;text-align:left;background:none;border:0;border-radius:4px;padding:0 2px;font-size:13.5px;line-height:1.28;font-weight:560}
.fieldName:hover{background:none;color:var(--blue)}
.fieldName span{color:var(--muted);font-size:11.5px;font-weight:450}
.field[data-active=true] .fieldName{color:var(--blue)}
.hint,.panel,.notice{line-height:1.48;font-size:12.5px}
.panel{padding:10px 12px;border-radius:9px;background:var(--soft);color:#405a6b;margin-top:10px;overflow-wrap:anywhere}
.panel b,.hint b{font-weight:610;color:var(--ink)}
.notice{border-left:3px solid #b75e2c;background:#fff3e8;color:#793c1b;margin-top:10px;padding:9px 11px;border-radius:4px 8px 8px 4px;overflow-wrap:anywhere}
.kpis{display:grid;grid-template-columns:1fr 1fr 1fr;gap:9px;margin:12px 0}
.kpi{background:var(--soft);padding:10px 12px;border-radius:9px;display:grid;gap:2px;align-content:center}
.kpi span{font-size:12px;color:#536776}
.kpi b{font-size:clamp(21px,1.8vw,26px);font-weight:630;line-height:1.2;letter-spacing:-.025em;white-space:nowrap}
.kpi.focus{background:#e8f0fc;color:#1f4aa6}
.kpi.focus span{color:#31527e}
.kpi.last b{font-size:clamp(17px,1.45vw,22px)}
.formula{justify-content:space-evenly;gap:4px;margin:11px 0;text-align:center;padding:10px;border:1px solid #e0e8ed;border-radius:9px}
.formula span{display:grid;gap:1px;color:var(--muted);font-size:11.5px;line-height:1.3}
.formula b{font-size:16px;color:var(--ink);font-weight:610}
.formula label{font-size:18px;color:var(--muted)}
.formula span:last-child b{color:#194da5}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.chartHead{margin:12px 0 5px}
.chartHead .caption{font-size:11.5px}
.graph{--label:30%;--val:73px;--gap:8px}
.line,.legend{display:grid;grid-template-columns:var(--label) minmax(0,1fr) var(--val);gap:var(--gap);align-items:center}
.line{width:100%;border:1px solid transparent;padding:4px 6px;margin:0;text-align:left;font-size:13px;font-weight:490;line-height:1.23;min-height:31px}
.line[aria-pressed=true]{background:#f0f5fb;border-color:#e4ecf8;color:var(--ink)}
.line>span:last-child{text-align:right;font-size:13px;font-weight:580}
.bar{height:14px;position:relative}
.bar:after{content:"";position:absolute;left:50%;height:160%;top:-30%;width:1px;background:#a5b6c1}
.bar i{position:absolute;height:100%;background:#13846f;border-radius:3px}
.bar i.minus{background:#c36540}
.legend{padding:1px 7px 4px;font-size:11px;color:var(--muted)}
.scale{gap:1px;display:grid;grid-template-columns:1fr 1fr 1fr;text-align:center}
.scale span:first-child{text-align:left}.scale span:last-child{text-align:right}
#impact{margin-top:7px}
#impact strong{font-weight:620}
.under{margin-top:10px;gap:8px;font-size:12px;color:var(--muted)}
section{scroll-margin-top:12px}
details{margin-top:13px;border-top:1px solid var(--line)}
summary{font-weight:600;list-style:none;padding:12px 1px 5px}
summary::-webkit-details-marker{display:none}
summary:after{content:"+";float:right;font-weight:450;color:#4f6578;font-size:22px;line-height:1}
details[open] summary:after{content:"−"}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:7px;font-size:13.5px;color:#405a6b}
.notes p{margin:4px 0 10px}
.notes b{color:var(--ink);font-weight:600}
.proof{display:grid;grid-template-columns:1fr 1.06fr;gap:24px;padding-top:10px}
.proof>div{min-width:0}
.proof h3{margin-bottom:5px}
.proof .row{gap:7px;margin-bottom:8px}
.switches{display:flex;gap:5px;flex-wrap:wrap;margin:13px 0}
.switches button{font-size:12px;padding:6px 9px}
.switches button[aria-pressed=true]:before{content:"✓ "}
.means{display:grid;gap:2px;margin-top:8px}
.means>div,.means>button{display:grid;grid-template-columns:44px 68px minmax(0,1fr) 70px;gap:7px;padding:4px 8px;align-items:center;text-align:center;border:1px solid transparent;line-height:1.4}
.means>button{font-weight:520;font-size:13px}
.means>button[aria-pressed=true]{border-color:#cfdef8}
.means>div{font-size:11.5px;color:var(--muted)}
.means span:last-child{text-align:right}
.means .bar{height:11px}
.witnessNumber{font-size:19px;font-weight:625;margin:4px 0}
.major{margin-top:23px}
.major h2{margin-top:4px;font-size:23px}
.pathHead{margin-bottom:13px;gap:9px}
.pathHead .segment button{font-size:13px}
.pathControls{display:grid;grid-template-columns:1fr 1.17fr;gap:24px;align-items:center;margin-bottom:14px;padding-bottom:14px;border-bottom:1px solid var(--line)}
.control{gap:6px}
.control button{font-size:12.5px}
.control .arrow{font-size:16px;padding:4px 10px}
.control select{padding:6px}
#treeRange{width:100%;height:17px;accent-color:var(--blue);display:block;margin:10px 0 0}
.treeFacts{display:grid;grid-template-columns:1fr 1fr 1fr;gap:7px}
.treeFacts>div{padding:8px 10px;border-radius:8px;background:var(--soft);font-size:12px;color:var(--muted)}
.treeFacts b{display:block;color:var(--ink);font-size:17px;font-weight:610}
.treeFacts .current{background:var(--blue2)}
.treeFacts .current b{color:var(--blue)}
.pathBody{display:grid;grid-template-columns:1fr 1.17fr;gap:24px}
.pathBody>div,.pathControls>div{min-width:0}
.pathList{display:grid;gap:4px;margin:10px 0}
.pathList button{width:100%;border-color:#e2eaf0;border-radius:8px;display:grid;align-items:center;grid-template-columns:24px 60px 1fr 28px;text-align:left;gap:6px;padding:6px 8px;line-height:1.3;font-size:13px;font-weight:500}
.pathList button[aria-pressed=true]{border-color:#97b3ef;background:#edf3ff}
.dot{display:grid;align-items:center;justify-content:center;aspect-ratio:1;border:1px solid #cbd9e5;background:#f2f6fa;font-size:12px;line-height:1;border-radius:50%;color:#526a80}
[aria-pressed=true] .dot{background:#2653b4;color:white;border:0}
.tag{display:inline-block;border-radius:5px;background:#e6eff9;color:#315d99;font-size:11px;font-weight:650;padding:3px 4px;text-align:center}
.tag.xor{color:#6c429b;background:#f2e9fc}.tag.solo{color:#576c7b;background:#ecf0f3}
.pathList .direction{font-size:12px;color:#445d70;font-weight:650;text-align:right}
.leaf{border-left:3px solid #79a899;border-radius:4px 7px 7px 4px;padding:9px 12px;background:#eef7f4;color:#235a50;font-size:13px}
.inspect{background:#f7f9fb;border:1px solid #dfe7ed;border-radius:10px;padding:14px}
.ruleTop h3{font-size:17px}
.testBit{border:1px solid #dce5eb;background:#fff;padding:9px 12px;border-radius:8px;margin-top:9px;display:grid;grid-template-columns:1fr auto;align-items:center;gap:8px}
.testBit p{overflow-wrap:anywhere;font-size:14px}
.testBit .label{margin-top:2px}
.testBit .tools{flex-wrap:wrap}
.testBit .tools button{font-size:11.5px}
.testBit .bit{display:inline-block;color:var(--blue);font-weight:660;white-space:nowrap}
.truth{display:grid;margin:10px 0;gap:5px;grid-template-columns:.73fr 1fr 1fr;align-items:stretch;text-align:center}
.truth.one{grid-template-columns:1fr 1fr}
.truth span{font-size:12px;display:grid;align-content:center;padding:5px 7px;border-radius:6px;color:#516778}
.truth .out{background:white;padding:7px 6px;border:1px solid #e2e9ee;color:#4a6275;font-weight:560}
.truth .out.right{background:#eceafb;border-color:#e0e2f6;color:#4c4181}
.truth .out.on{background:#2351ac;color:white;border-color:#2351ac;font-weight:640}
.truth .out.on:before{content:"✓ ";display:inline}
#decision{font-size:13px;overflow-wrap:anywhere}
#movement{margin:7px 0 3px}
.foot{padding:15px 0 22px}
.banner{display:none}
@media(max-width:1110px){
 .card{padding:15px}.workspace{gap:12px}.hero{gap:16px}
 .field{gap:7px}.fieldName{font-size:13px}.fields{margin-top:11px}
 .kpi{padding:9px 8px}.kpi b{font-size:21px}.kpis{gap:5px}
 .graph{--label:29%;--val:65px;--gap:6px}.line{padding:5px;font-size:12.5px}
 .line>span:last-child{font-size:12px}
 .pathBody,.pathControls{grid-template-columns:1fr 1.1fr;gap:16px}
 .testBit{grid-template-columns:1fr}.testBit .tools{gap:7px}
}
@media(max-width:920px){
 .workspace,.proof{grid-template-columns:1fr}.notes{gap:16px}.proof{gap:16px}
 .graph{--label:26%;--val:75px}.field{grid-template-columns:1.1fr 1fr 1fr}
 .hero{align-items:flex-start;display:grid;gap:11px}.hero .segment button{font-size:13px}
 .hero{margin:14px 0}
 .banner{display:flex;position:sticky;top:0;z-index:5;justify-content:space-between;padding:8px 12px;color:white;background:var(--nav);border-radius:9px;margin-bottom:8px;font-size:12.5px}
 .banner span{font-size:13px;font-weight:630}
 section,input,button{scroll-margin-top:58px}.pathBody,.pathControls{grid-template-columns:1fr}
 .treeFacts>div{padding:7px 10px}.pathList button{grid-template-columns:24px 65px 1fr 32px}
 .testBit{grid-template-columns:1fr auto}
}
@media(max-width:650px){
 main,header>div{padding-left:12px;padding-right:12px}.brand{font-size:15px}.brand span{display:none}
 nav{gap:12px}nav a{font-size:12px}h1{font-size:26px}h2{font-size:18px}.lead{font-size:13.5px}
 .card{padding:13px}.row{gap:7px}.field{grid-template-columns:1.27fr 1fr 1fr;gap:6px;padding:4px}
 .fields{margin:8px -4px 4px}.field input{font-size:16px;padding:7px 6px;font-weight:480}
 .fieldName{font-size:12px}.fieldName span{font-size:10.5px}.head p{font-size:11px}
 .head select{font-size:12px;padding:6px 3px}.head label{font-size:11.5px}
 .tools{gap:4px}.tools button{font-size:11.5px;padding:6px 7px}
 .small,.caption,.hint,.foot,.panel{font-size:12px}.kpi b{font-size:19px}.kpi span{font-size:11px}
 .kpi{padding:8px}.kpi.last b{font-size:16px}.formula{gap:3px;padding:9px 4px}
 .formula b{font-size:15px}.formula span{font-size:11px}.graph{--label:32%;--val:62px;--gap:5px}
 .line{font-size:12px;padding:6px 3px;min-height:35px}.line>span:last-child{font-size:12px}
 .legend{padding-left:4px;padding-right:4px;font-size:10.5px}.bar{height:12px}
 .notes{grid-template-columns:1fr;gap:0}.major h2{font-size:21px}
 .switches button{padding:5px 7px}.means>div,.means>button{grid-template-columns:36px 53px minmax(0,1fr) 60px;gap:4px;padding:5px 3px}
 .witnessNumber{font-size:16px}
 .pathList button{gap:5px;font-size:12.5px;padding:7px;grid-template-columns:22px 51px 1fr 24px}
 .pathHead .segment button{padding:6px 10px}.treeFacts b{font-size:15px}.treeFacts>div{font-size:11px;padding:7px}
 .testBit{grid-template-columns:1fr;padding:9px}.inspect{padding:10px}
 .ruleTop h3{font-size:15px}.truth{gap:4px}.truth span{font-size:11.5px;padding:5px 3px}
 .caption#rangeNote{font-size:11.5px}
}
@media(max-width:390px){
 .brand svg{display:none}header>div{min-height:46px}.brand{font-size:14px}nav{gap:9px}
 .card{padding:11px}.field{grid-template-columns:1.23fr 1fr 1fr;gap:5px}
 .field input{padding:6px 4px;font-size:15px}.fieldName{font-size:11.5px}
 .kpi b{font-size:16px}.kpi span{font-size:10.5px}.kpi.last b{font-size:13.5px}.kpi{padding:7px 5px}
 .formula span{font-size:10px}.formula b{font-size:13px}.treeFacts b{font-size:13px}
 .chip{font-size:10.5px;padding:4px 6px}
 .graph{--val:56px;--gap:3px}.line{font-size:11.5px}.line>span:last-child{font-size:11.5px}
 .banner{font-size:11.5px;gap:5px;padding:9px}.banner span{font-size:12px}
 #tasks{display:grid;grid-template-columns:1fr 1fr;width:100%}#tasks button{padding:7px 6px;font-size:13px}
 .control button{font-size:12px}.treeFacts{gap:4px}.treeFacts>div{padding:6px}
}
@media print{body{background:white}.banner,nav,.tools,.control,header{display:none}.card{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div>
 <div class="brand"><svg width="29" height="27" viewBox="0 0 30 27" aria-hidden="true"><path d="M3 23L25 3" stroke="#dcbeff" fill="none" stroke-width="2.6"/><path d="M3 23H29" stroke="#91dcde" stroke-width="2.6"/><path d="M14 23A11 11 0 0 0 11.14 15.60" stroke="white" fill="none" stroke-width="1.7"/></svg>AngleBoost <span>Исследование 245</span></div>
 <nav aria-label="Разделы"><a href="#inputs">Ввод</a><a href="#prediction">Вклады</a><a href="#tree">Дерево</a></nav>
</div></header>
<main>
 <div class="hero">
  <div><h1>Из чего складывается прогноз</h1><p class="lead" id="question"></p></div>
  <div id="tasks" class="segment" role="group" aria-label="Выбор модели">
   <button data-task="nino">Ветер · El Niño</button><button data-task="video">Ролик · Video</button>
  </div>
 </div>
 <noscript>Включите JavaScript для расчёта по встроенным деревьям. Страница работает без интернета.</noscript>
 <div class="banner"><span id="compact"></span><a id="shortcut" href="#prediction">К вкладам ↓</a></div>
 <div class="workspace">
  <section id="inputs" class="card">
   <div class="row"><h2>Два профиля</h2>
    <div class="tools"><button id="swap" title="Поменять объект и опору местами">Поменять местами</button><button id="copy" title="Скопировать объект в опору">Объект → опора</button><button id="reset">Сбросить</button></div>
   </div>
   <p class="caption" style="margin-top:5px">Примеры придуманы. Меняйте значения в обеих колонках. Опора задаёт точку отсчёта для вкладов.</p>
   <div class="fields">
    <div class="field head">
     <p class="small">Поле<br>Диапазон обучения</p>
     <label>Объект<select id="px" aria-label="Пример объекта"></select></label>
     <label>Опора<select id="pr" aria-label="Пример опоры"></select></label>
    </div>
    <div id="editor"></div>
   </div>
   <div class="notice" role="alert" id="warning" hidden></div>
   <p id="rangeNote" class="caption"></p>
   <div id="interval" class="panel"></div>
  </section>
  <section id="prediction" class="card">
   <div class="row"><h2>Прогноз модели</h2><span class="chip" id="count"></span></div>
   <div id="answer">
    <div class="kpis" aria-live="polite">
     <div class="kpi focus"><span>Объект</span><b id="objectProb"></b></div>
     <div class="kpi"><span>Опора</span><b id="baseProb"></b></div>
     <div class="kpi last"><span>Изменение</span><b id="probDiff"></b></div>
    </div>
    <div class="chartHead"><h3>Вклады Шепли</h3><span class="caption">В единицах логита</span></div>
    <div class="graph">
     <div class="legend"><span>Поле</span><span class="scale"><span id="low"></span><span>0</span><span id="high"></span></span><span style="text-align:right">Вклад</span></div>
     <div id="bars" role="group" aria-label="Поле для подробного сравнения"></div>
    </div>
    <div class="formula">
     <span>Логит опоры<b id="base"></b></span><label>+</label>
     <span>Все вклады<b id="sum"></b></span><label>=</label>
     <span>Логит объекта<b id="raw"></b></span>
    </div>
    <div class="under"><span id="games"></span><span id="error"></span></div>
    <div id="impact" class="panel"></div>
   </div>
   <p class="notice" hidden id="invalid">Расчёт приостановлен. Введите конечное число в каждую выделенную ячейку.</p>
  </section>
 </div>
 <details id="witness">
  <summary>Проверить вклад одного поля по подмножествам</summary>
  <div class="card proof">
   <div>
    <div class="row"><h3>Одно изменение</h3><select id="target" aria-label="Поле для проверки"></select></div>
    <p class="small">Начните с опоры. Выберите поля, которые уже взяты у объекта. Остальные пока остаются как у опоры.</p>
    <div class="switches" id="subset" role="group" aria-label="Поля, уже взятые у объекта"></div>
    <div class="tools"><button id="empty">Снять все</button><button id="all">Выбрать все</button></div>
    <div class="panel" id="oneGain" aria-live="polite"></div>
   </div>
   <div>
    <h3>Средние изменения логита</h3>
    <p class="small">Каждая строка объединяет наборы с одинаковым числом уже взятых полей. Выберите строку для примера.</p>
    <div class="means" id="means"></div>
    <p class="panel" id="allGain"></p>
   </div>
  </div>
 </details>
 <details>
  <summary>Как проверить объяснение и что оно означает</summary>
  <div class="notes">
   <div>
    <p><b>Оценка события.</b> Складываем начальный логит и значение одного листа каждого дерева. Получаем логит f. Вероятность равна 1 / (1 + exp(−f)). Опора влияет на вклады, а прогноз объекта зависит только от его полей. На экране числа округлены. Ошибка суммы рассчитана до округления.</p>
    <p><b>Что означает знак.</b> Положительный вклад увеличивает логит относительно опоры, отрицательный уменьшает. Единица вклада умножает шансы на e. Процентные пункты вверху относятся ко всему изменению вероятности.</p>
   </div>
   <div>
    <p><b>Перебор всех подмножеств.</b> Начинаем с опоры и подставляем поля объекта по одному. Вклад поля равен среднему изменению логита по всем порядкам подстановки. Для каждого возможного числа уже подставленных полей берём среднее по всем их наборам, затем усредняем эти средние с одинаковым весом.</p>
    <p><b>Условность.</b> Объясняем конкретную модель относительно одной опоры. При другом выборе опоры могут поменяться знаки и порядок вкладов. Гибридные профили могут быть нереалистичны. Вклады не доказывают причинного влияния.</p>
   </div>
  </div>
 </details>
 <section class="major" id="tree">
  <div class="pathHead">
   <div><div class="eyebrow">Внутри ансамбля</div><h2>Как дерево выбирает лист</h2></div>
   <div class="segment" role="group" aria-label="Профиль для просмотра пути">
    <button data-route="x">Объект</button><button data-route="r">Опора</button>
   </div>
  </div>
  <div class="card" id="trace">
   <div class="pathControls">
    <div>
     <div class="control">
      <button class="arrow" id="prev" aria-label="Предыдущее дерево">‹</button>
      <select aria-label="Номер дерева" id="treeSelect"></select>
      <button class="arrow" id="next" aria-label="Следующее дерево">›</button>
      <button id="findXor" title="Найти следующий путь с исключающим ИЛИ">Найти XOR</button>
     </div>
     <input type="range" min="1" value="1" id="treeRange" aria-label="Дерево ансамбля">
    </div>
    <div class="treeFacts">
     <div id="leafX">Лист объекта<b></b></div>
     <div id="leafR">Лист опоры<b></b></div>
     <div>Разность<b id="leafDiff"></b></div>
    </div>
   </div>
   <div class="pathBody">
    <div>
     <div class="row"><h3 id="trailTitle"></h3><span id="length" class="small"></span></div>
     <div class="pathList" id="route" role="group" aria-label="Выбрать шаг пути"></div>
     <div class="leaf" id="leaf"></div>
     <p class="small" style="margin-top:8px">Выберите шаг, чтобы разобрать его правило. Номера узлов идут по уровням слева направо, начиная с 1. В итоговый логит входит значение выбранного листа. Шаг обучения уже учтён.</p>
    </div>
    <div class="inspect" id="inspect">
     <div class="ruleTop"><h3 id="gate"></h3><span class="chip" id="node"></span></div>
     <div id="bits"></div>
     <p class="hint" id="movement">Равенство порогу даёт бит 0. Кнопки изменяют только выбранный профиль и пересчитывают весь путь.</p>
     <div class="truth" id="truth"></div>
     <p id="decision"></p>
    </div>
   </div>
  </div>
 </section>
 <details>
  <summary>Данные, ограничения и проверка модели</summary>
  <div class="notes">
   <div><p id="scope"></p><p id="inputsNote"></p></div>
   <div>
    <p id="modelNote"></p>
    <p><b>Контрольная сумма структуры SHA-256</b></p>
    <p class="mono" id="digest"></p>
    <p>Профили придуманы для демонстрации. Введённые числа остаются на устройстве. Страница работает без сети.</p>
   </div>
  </div>
 </details>
 <footer class="foot"><span>AngleBoost · Исследование 245</span><span>Две встроенные модели · Точный расчёт для одной опоры</span></footer>
</main>
<script type="application/json" id="models">__MODELS__</script>
<script id="engine">__ENGINE__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const models=JSON.parse($("models").textContent);
const info={
 nino:{
  question:"Какова вероятность, что зональная компонента ветра направлена на восток? Входы измерены одновременно.",
  probes:["170° в. д.","236° в. д.","Экватор","Пропуски"],
  fields:[["Год","",1],["День года","",1],["Широта","°",.01],["Долгота","° в. д.",.01],
    ["Ветер по меридиану","м/с",.1],["Влажность","%",.1],["Температура воздуха","°C",.01],["Температура воды","°C",.01]],
  note:"Долгота задана на шкале 0–360°. Для влажности и двух температур можно указать −999, если замер отсутствует.",
  scope:"<b>UCI 122 · El Niño.</b> Тихоокеанские буи, полное обучение на 122 034 наблюдениях 1980–1996 годов. Модель восстанавливает знак скрытой компоненты ветра в тот же момент. Для прогноза погоды или наступления Эль-Ниньо эта постановка не подходит.",
  caution:"Первые два поля задают дату. Положительная широта означает север, положительная меридиональная компонента направлена на север. Температура воды измерена у поверхности моря. Дерево может использовать сам факт пропуска. Охват измерениями менялся во времени."
 },
 video:{
  question:"Какова вероятность категории Music? Используем только параметры кодирования ролика. Содержимое звука и изображения модели недоступно.",
  probes:["65 секунд","4 минуты","15 минут","34 секунды"],
  fields:[["Длительность","с",1],["Общий битрейт","кбит/с",1],["Битрейт видео","кбит/с",1],
    ["Поле height","пикс.",1],["Поле width","пикс.",1],["Частота кадров","кадр/с",.01],
    ["Оценка частоты","кадр/с",.01]],
  note:"В архиве обычно первым идёт большее число, например height = 1280 и width = 720. Порядок сохранён.",
  scope:"<b>UCI 335 · Online Video Characteristics.</b> Модель оценивает принадлежность к одной категории Music среди 16 категорий архива по семи числовым полям. Обучение на 104 622 записях. У одного ролика возможны разные профили кодирования.",
  caution:"Поля height и width показаны в порядке архива без автоматического разворота. Значение height больше width в 100 997 строках обучения (96,54 %). По двум полям нельзя достоверно восстановить ориентацию изображения. Битрейт видео не превышал общий. Для других форматов и периодов результат может отличаться."
 }
};
let task,model,spec,side,field,tree,level,state,mask;
const sign=x=>x>0?"+" : x<0?"−":"";
const fmt=(x,n=4)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",").replace("-","−");
const signed=(x,n=4)=>Math.abs(x)<.5*10**(-n)?fmt(0,n):sign(x)+fmt(Math.abs(x),n);
const num=v=>String(v).replace(".",",").replace("-","−");
const style=x=>x>0?"pos":x<0?"neg":"";
const name=j=>spec.fields[j][0];
const number=s=>{
  const str=s.trim().replace("−","-").replace(",",".");
  return /^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(str)?Number(str):NaN;
};
const profile=s=>s==="x"?"Объект":"Опора";
const pressed=(sel,key,idx)=>document.querySelectorAll(sel).forEach(b=>b.setAttribute("aria-pressed",b.dataset[key]===String(idx)));
function presetOptions(){
 return spec.probes.map((title,i)=>'<option value="'+i+'">'+title+'</option>').join("")+
        '<option value="custom" disabled>Свой</option>';
}
function setProfile(s,idx){
 model.probes[idx].forEach((value,j)=>$(s+j).value=num(value));
 $("p"+s).value=String(idx);
}
function profileValues(s){
 return spec.fields.map((_,j)=>number($(s+j).value));
}
function mount(t){
 task=t;model=models[t];spec=info[t];side="x";field=0;tree=0;level=0;mask=0;
 const n=model.rules.length;
 pressed("[data-task]","task",task);
 $("question").textContent=spec.question;
 $("count").textContent=n+" деревьев · "+spec.fields.length+" полей";
 $("rangeNote").textContent=spec.note;
 $("scope").innerHTML=spec.scope;
 $("inputsNote").textContent=spec.caution;
 $("digest").textContent=model.structure_hash;
 $("modelNote").innerHTML="<b>AnglePath · "+model.key[3]+".</b> Выбор на валидации, затем переобучение на всех обучающих строках. Начальный логит "+
   fmt(model.intercept,6)+". Деревьев "+n+". Все решения зависят от строгих сравнений с порогами. Вне диапазона число попадает в крайний интервал. Достоверность такого переноса не установлена.";
 $("px").innerHTML=$("pr").innerHTML=presetOptions();
 $("target").innerHTML=spec.fields.map(([label],j)=>'<option value="'+j+'">'+label+'</option>').join("");
 $("editor").innerHTML=spec.fields.map(([label,unit],j)=>{
   const bounds=model.ranges[j].map(num).join(" … ");
   const input=s=>'<input type="text" inputmode="decimal" id="'+s+j+'" data-side="'+s+'" data-id="'+j+'" aria-label="'+
       profile(s)+'. '+label+' '+unit+'" autocomplete="off" spellcheck="false">';
   return '<div class="field" id="field'+j+'"><button class="fieldName" data-field="'+j+'">'+label+
      '<span>'+bounds+(unit?" "+unit:"")+'</span></button>'+input("x")+input("r")+'</div>';
 }).join("");
 $("treeSelect").innerHTML=model.rules.map((_,i)=>'<option value="'+i+'">Дерево '+(i+1)+' из '+n+'</option>').join("");
 $("treeRange").max=n;
 setProfile("x",1);setProfile("r",0);
 refresh(true);
}
function warn(x,r){
 const errors=[],warnings=[];
 for(const [s,v] of [["x",x],["r",r]]){
   const out=[];
   v.forEach((value,j)=>{
     const input=$(s+j),[lo,hi]=model.ranges[j];
     const missing=task==="nino"&&j>=5&&value===-999;
     const invalid=!Number.isFinite(value), outside=!invalid&&!missing&&(value<lo||value>hi);
     input.setAttribute("aria-invalid",invalid);
     input.dataset.out=outside;
     if(invalid)errors.push(profile(s)+" · "+name(j));
     if(outside)out.push(name(j));
   });
   if(out.length)warnings.push(profile(s)+" вне диапазона обучения ("+out.join(", ")+").");
   if(task==="video"){
     if(v[1]<v[2])warnings.push(profile(s)+". Битрейт видео превышает общий.");
     if(!Number.isInteger(v[3])||!Number.isInteger(v[4]))warnings.push(profile(s)+". Размеры заданы дробными числами.");
   }else{
     const year=v[0], day=v[1], leap=year%4===0&&(year%100!==0||year%400===0);
     if(!Number.isInteger(year)||!Number.isInteger(day)||day<1||day>(leap?366:365))
       warnings.push(profile(s)+". Проверьте календарную дату.");
   }
 }
 const messages=errors.length?["Введите число. "+errors.join(", ")+"."]:warnings;
 if(!errors.length&&warnings.length)messages.push("Оценка условна. Значения не исправлялись.");
 $("warning").hidden=!messages.length;
 $("warning").textContent=messages.join(" ");
 return !errors.length;
}
function refresh(auto=false){
 const x=profileValues("x"),r=profileValues("r"), valid=warn(x,r);
 $("answer").hidden=$("trace").hidden=$("interval").hidden=$("witness").hidden=!valid;
 $("invalid").hidden=valid;
 if(!valid){state=null;$("compact").textContent="Проверьте ввод";banner();return}
 const a=explain(model,x,r);
 state={x,r,a};
 if(auto)field=a.phi.reduce((best,v,i)=>Math.abs(v)>Math.abs(a.phi[best])?i:best,0);
 const object=fmt(100*a.prob,2)+" %";
 $("compact").textContent="Объект "+object;
 $("objectProb").textContent=object;
 $("baseProb").textContent=fmt(100*a.refProb,2)+" %";
 $("probDiff").textContent=signed(100*(a.prob-a.refProb),2)+" п. п.";
 $("probDiff").className=style(a.prob-a.refProb);
 $("raw").textContent=fmt(a.raw);
 $("sum").textContent=a.sum<-.00005?"("+fmt(a.sum)+")":fmt(a.sum);
 $("base").textContent=fmt(a.base);
 $("games").textContent="Проверено подмножеств · "+a.n;
 $("error").textContent="Ошибка суммы "+(a.error<1e-12?"< 10⁻¹²":num(a.error.toExponential(2)));
 const scale=Math.max(...a.phi.map(Math.abs),.01);
 $("low").textContent="−"+fmt(scale,2);
 $("high").textContent="+"+fmt(scale,2);
 $("bars").innerHTML=a.phi.map((v,j)=>({v,j})).sort((u,v)=>Math.abs(v.v)-Math.abs(u.v)).map(({v,j})=>{
  const width=50*Math.abs(v)/scale;
  return '<button class="line" data-field="'+j+'" title="'+name(j)+' · '+num(v)+'"><span>'+name(j)+'</span>'+
    '<span class="bar"><i class="'+(v<0?"minus":"")+'" style="left:'+(v<0?50-width:50)+'%;width:'+width+
    '%"></i></span><span class="'+style(v)+'">'+signed(v)+'</span></button>';
 }).join("");
 insight(field);
 renderPath();
 banner();
}
function insight(j){
 field=j;
 pressed("[data-field]","field",field);
 spec.fields.forEach((_,i)=>$("field"+i).dataset.active=String(j===i));
 if(!state)return;
 const {x,r,a}=state, cuts=model.thresholds[j];
 const interval=v=>{
   const i=encode(model,v)[j];
   return "("+(i?num(cuts[i-1]):"−∞")+"; "+(i<cuts.length?num(cuts[i])+"]":"+∞)");
 };
 $("interval").innerHTML="<b>"+name(j)+" · отсечек "+cuts.length+".</b> Интервал объекта "+interval(x)+
     ", опоры "+interval(r)+". Значение на пороге остаётся в нижнем интервале.";
 const gains=a.marginal[j];
 $("impact").innerHTML="<b>"+name(j)+" · "+num(r[j])+" → "+num(x[j])+".</b> "+
   (interval(x)===interval(r)?"Оба значения дают одинаковые биты во всех деревьях. Вклад нулевой.":
   "Если заменить поле первым, логит изменится на "+signed(gains[0])+", последним на "+signed(gains[gains.length-1])+
    ". По всем порядкам среднее <strong class='"+style(a.phi[j])+"'>"+signed(a.phi[j])+"</strong>.")+
   " Выберите другое поле для разбора.";
 witness();
}
function witness(){
 const {x,r,a}=state, d=x.length, bit=1<<field;
 mask&=~bit;
 $("target").value=field;
 const count=Array(d).fill(0);
 for(let i=0;i<d;i++)count[i]=i?count[i-1]*(d-i)/i:1;
 let k=0, buttons="";
 for(let j=0;j<d;j++)if(j!==field){
   const on=!!(mask&(1<<j));k+=Number(on);
   buttons+='<button data-id="'+j+'" aria-pressed="'+on+'">'+name(j)+'</button>';
 }
 $("subset").innerHTML=buttons;
 const before=a.game[mask], after=a.game[mask|bit], diff=after-before, values=a.marginal[field];
 $("oneGain").innerHTML="<b>"+name(field)+" · "+num(r[field])+" → "+num(x[field])+"</b>"+
    "<p>Логит до подстановки "+fmt(before)+", после "+fmt(after)+".</p>"+
    '<div class="witnessNumber '+style(diff)+'">'+signed(diff,5)+'</div>Уже взято полей — '+k+
    ". Таких наборов — "+count[k]+". Гибридные сочетания значений могут быть невозможны в реальности.";
 const scale=Math.max(...values.map(Math.abs))||1;
 $("means").innerHTML='<div><span>Полей</span><span>Наборов</span><span>− &nbsp; 0 &nbsp; +</span><span>Среднее</span></div>'+
   values.map((v,i)=>{
     const w=50*Math.abs(v)/scale;
     return '<button data-size="'+i+'" aria-pressed="'+(k===i)+'"><span>'+i+'</span><span>'+count[i]+
       '</span><span class="bar"><i class="'+(v<0?"minus":"")+'" style="left:'+(v<0?50-w:50)+'%;width:'+w+
       '%"></i></span><span class="'+style(v)+'">'+signed(v)+'</span></button>';
   }).join("");
 $("allGain").innerHTML="Среднее по "+d+" строкам с одинаковым весом даёт вклад Шепли <b>"+signed(a.phi[field],5)+
   "</b>. При случайном порядке каждая позиция поля равновероятна.";
}
$("target").onchange=e=>insight(+e.target.value);
$("subset").onclick=e=>{
 const b=e.target.closest("[data-id]");
 if(b){mask^=1<<+b.dataset.id;witness()}
};
$("means").onclick=e=>{
 const b=e.target.closest("[data-size]");
 if(!b)return;
 let left=+b.dataset.size;mask=0;
 for(let i=0;left&&i<model.names.length;i++)if(i!==field){mask|=1<<i;left--}
 witness();
};
$("empty").onclick=()=>{mask=0;witness()};
$("all").onclick=()=>{mask=state.a.n-1;witness()};
function banner(){
 if(window.innerWidth>920)return;
 const destination=!state||$("tree").getBoundingClientRect().top<110?["#inputs","К полям ↑"]:
   $("prediction").getBoundingClientRect().top<110?["#tree","К дереву ↓"]:["#prediction","К вкладам ↓"];
 if($("shortcut").getAttribute("href")!==destination[0]){
   $("shortcut").href=destination[0];$("shortcut").textContent=destination[1];
 }
}
window.addEventListener("scroll",banner,{passive:true});
window.addEventListener("resize",banner);
function gateKind(c){
 return c===12?"Порог":c===6?"XOR":"Угол";
}
function gateName(rule){
 const [a,u,b,v,c]=rule;
 return c===12?name(a):name(a)+" · "+name(b);
}
function pickTree(t,at=0){
 tree=t;level=at;
 if(state)renderPath();
}
function renderPath(){
 $("movement").textContent="Равенство порогу даёт бит 0. Кнопки изменяют только выбранный профиль и пересчитывают весь путь.";
 const px=path(model,state.x,tree), pr=path(model,state.r,tree);
 const route=side==="x"?px:pr, steps=route.steps;
 const n=steps.length;
 level=Math.max(0,Math.min(level,n-1));
 pressed("[data-route]","route",side);
 $("treeSelect").value=tree;
 $("treeRange").value=tree+1;
 $("prev").disabled=tree===0;
 $("next").disabled=tree+1===model.rules.length;
 for(const [id,p,selected] of [["leafX",px,side==="x"],["leafR",pr,side==="r"]]){
   $(id).querySelector("b").textContent=signed(p.value,6);
   $(id).classList.toggle("current",selected);
 }
 $("leafDiff").textContent=signed(px.value-pr.value,6);
 $("trailTitle").textContent=side==="x"?"Путь объекта":"Путь опоры";
 $("length").textContent="Узлов с двумя полями · "+steps.filter(s=>s.rule[4]!==12).length+" из "+n;
 $("route").innerHTML=steps.map(({rule,side},i)=>{
   const c=rule[4],dest=side?"Вправо":"Влево";
   return '<button data-level="'+i+'" aria-pressed="'+(i===level)+'" aria-label="Шаг '+(i+1)+', '+gateKind(c)+', '+
    gateName(rule)+', '+dest+'"><span class="dot">'+(i+1)+'</span><span class="tag '+(c===6?"xor":c===12?"solo":"")+
    '">'+gateKind(c)+'</span><span>'+gateName(rule)+'</span><span class="direction" title="'+dest+'">'+(side?"П":"Л")+'</span></button>';
 }).join("");
 $("leaf").innerHTML="Лист № "+(route.index+1)+" &nbsp;·&nbsp; Прибавка к логиту <b>"+signed(route.value,6)+"</b>";
 $("inspect").hidden=!n;
 if(!n)return;
 const step=steps[level];
 const [a,u,b,v,mask]=step.rule;
 const single=mask===12, xor=mask===6;
 const kind=single?"Обычный порог":xor?"Исключающее ИЛИ":"Один угол";
 const text=single?"Если A = 1, идём вправо.":xor?"Вправо ведут разные биты.":
  "Вправо ведут только A = "+((Math.log2(mask)>>1)&1)+" и B = "+(Math.log2(mask)&1)+".";
 $("gate").textContent="Шаг "+(level+1)+" · "+kind;
 $("node").textContent="Узел № "+(step.k+1);
 function condition(code,j,index,flag){
   const cut=model.thresholds[j][index];
   return '<div class="testBit"><div><p><b>'+code+' · '+name(j)+'</b></p><p>'+num(state[side][j])+
     ' &gt; '+num(cut)+' &nbsp; <span class="bit">'+(flag?"да · 1":"нет · 0")+'</span></p></div>'+
     '<div class="tools"><button data-cut="'+code+'" data-above="0">Ровно порог</button>'+
       '<button data-cut="'+code+'" data-above="1">Выше на шаг</button></div></div>';
 }
 $("bits").innerHTML=condition("A",a,u,step.i)+(single?"":condition("B",b,v,step.j));
 const box=(right,on)=>'<span class="out '+(right?"right":"")+(on?" on":"")+'">'+(right?"Вправо":"Влево")+'</span>';
 let html="";
 if(single){
   html='<span>A = 0</span><span>A = 1</span>'+box(0,!step.i)+box(1,step.i);
 }else{
   html='<span>A ↓ B →</span><span>B = 0</span><span>B = 1</span>';
   for(let i=0;i<2;i++){
     html+='<span>A = '+i+'</span>';
     for(let j=0;j<2;j++)html+=box((mask>>(2*i+j))&1,step.i===i&&step.j===j);
   }
 }
 $("truth").className=single?"truth one":"truth";
 $("truth").innerHTML=html;
 $("decision").innerHTML=text+" <strong>"+profile(side)+" идёт "+(step.side?"вправо":"влево")+
   " к "+(step.next===route.index?"листу":"узлу")+" № "+(step.next+1)+".</strong> В списке Л означает левую ветвь, П — правую.";
}
function findXor(){
 if(!state)return;
 const n=model.rules.length;
 for(let shift=1;shift<=n;shift++){
   const t=(tree+shift)%n;
   const hit=path(model,state[side],t).steps.findIndex(s=>s.rule[4]===6);
   if(hit>=0){pickTree(t,hit);return}
 }
 $("length").textContent="На этих путях нет XOR.";
}
function setThreshold(code,above){
 const step=path(model,state[side],tree).steps[level], idx=code==="A"?0:2;
 const j=step.rule[idx],cut=model.thresholds[j][step.rule[idx+1]];
 const next=cut===-999?model.ranges[j][0]:Number((cut+spec.fields[j][2]).toFixed(8));
 $(side+j).value=num(above?next:cut);
 $("p"+side).value="custom";
 field=j;
 refresh();
}
$("bits").onclick=e=>{
 const b=e.target.closest("[data-cut]");
 if(!b)return;
 const code=b.dataset.cut;
 setThreshold(code,b.dataset.above==="1");
 $("movement").textContent=profile(side)+" изменён. Вероятность "+fmt(100*(side==="x"?state.a.prob:state.a.refProb),2)+
   " %. Путь вычислен заново. Поле на раннем шаге тоже могло изменить ветвь.";
};
$("editor").oninput=e=>{
 const s=e.target.dataset.side;
 if(!s)return;
 $("p"+s).value="custom";field=+e.target.dataset.id;
 refresh();
};
$("editor").onfocusin=e=>{
 if(e.target.dataset.id!==undefined)insight(+e.target.dataset.id);
};
document.querySelectorAll("[data-task]").forEach(b=>b.onclick=()=>mount(b.dataset.task));
document.querySelectorAll("[data-route]").forEach(b=>b.onclick=()=>{
 side=b.dataset.route;level=0;if(state)renderPath();
});
for(const id of ["editor","bars"])$(id).onclick=e=>{
 const b=e.target.closest("[data-field]");
 if(b)insight(+b.dataset.field);
};
for(const s of ["x","r"])$("p"+s).onchange=e=>{setProfile(s,+e.target.value);refresh(true)};
$("swap").onclick=()=>{
 spec.fields.forEach((_,j)=>{const a=$("x"+j),b=$("r"+j);[a.value,b.value]=[b.value,a.value]});
 [$("px").value,$("pr").value]=[$("pr").value,$("px").value];refresh();
};
$("copy").onclick=()=>{
 spec.fields.forEach((_,j)=>$("r"+j).value=$("x"+j).value);
 $("pr").value=$("px").value;refresh();
};
$("reset").onclick=()=>mount(task);
$("prev").onclick=()=>pickTree(tree-1);
$("next").onclick=()=>pickTree(tree+1);
$("treeRange").oninput=e=>pickTree(+e.target.value-1);
$("treeSelect").onchange=e=>pickTree(+e.target.value);
$("findXor").onclick=findXor;
$("route").onclick=e=>{
 const b=e.target.closest("[data-level]");
 if(b){
   level=+b.dataset.level;renderPath();
   if(window.innerWidth<=920)$("inspect").scrollIntoView({block:"nearest"});
 }
};
mount("nino");
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Create the page only if absent")
    mode.add_argument("--check", action="store_true", help="Compare existing page to both exports")
    args = parser.parse_args()
    page = render()
    if args.build:
        with OUTPUT.open("xb") as file:
            file.write(page)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != page:
        raise SystemExit("Missing or changed Explain.html")
    print("Built" if args.build else "Verified", OUTPUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
