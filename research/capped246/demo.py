"""Explore the recorded validation incumbents under a CPU constraint, offline."""
import argparse
import json
from math import isfinite
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.capped246 import ledger


OUTPUT = ledger.OUT / "Budget.html"
METRICS = ("loss", "auc", "brier", "valid")
CLOCKS = ("both", "one", "two")
FIELDS = ("used", "winner", *CLOCKS, *METRICS, "rounds")


def _number(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def _validated(data):
    """Check the dashboard contract and serialize only the required fields."""
    require = ledger.require
    require(set(data) == set(ledger.TASKS), "Wrong panel")
    panel = {}
    for key in ledger.TASKS:
        item = data[key]
        title, n = item["title"], item["n"]
        require(type(title) is str and title.strip() and len(n) == 3 and
                all(type(i) is int and i > 0 for i in n), "Invalid panel metadata")
        require(set(item["paths"]) == set(ledger.POLICIES), "Incomplete procedures")
        paths = {}
        for policy in ledger.POLICIES:
            line = item["paths"][policy]
            require(len(line) == ledger.N, "Expected twelve completed trials")
            steps = []
            for slot, step in enumerate(line, 1):
                r = {k: step[k] for k in FIELDS}
                require(type(r["used"]) is int and r["used"] == slot and
                        type(r["rounds"]) is int and 1 <= r["rounds"] <= ledger.CAP and
                        type(r["winner"]) is int and 1 <= r["winner"] <= slot, "Invalid trial indices")
                require(all(_number(r[k]) for k in (*CLOCKS, *METRICS)) and
                        max(r["auc"], r["brier"]) <= 1, "Invalid score or CPU")
                require(r["both"] == max(r["one"], r["two"]), "Wrong combined clock")
                if steps:
                    prev = steps[-1]
                    require(all(r[k] >= prev[k] for k in CLOCKS), "Non-cumulative CPU")
                    if r["winner"] == prev["winner"]:
                        require(all(r[k] == prev[k] for k in (*METRICS, "rounds")),
                                "Incumbent changed without a new winner")
                    else:
                        require(r["winner"] == slot and r["valid"] < prev["valid"],
                                "A new winner must improve raw validation loss")
                if policy != ledger.mode(policy):
                    raw = paths[ledger.mode(policy)][slot-1]
                    require(all(raw[k] == r[k] for k in ("winner", "rounds", "valid"))
                            and all(r[k] >= raw[k] for k in CLOCKS),
                            "Calibration must preserve model selection and include search cost")
                steps.append(r)
            paths[policy] = steps
        low, cap = (max(line[i]["both"] for line in paths.values()) for i in (0, 2))
        require(cap >= low > 0 and item["start"] == low and item["cap"] == cap,
                "Unexpected common budget")
        panel[key] = dict(title=title, n=list(n), cap=cap, start=low, paths=paths)
    return panel


def render(data: dict | None = None) -> bytes:
    if data is None:
        from research.capped246.tables import interactive
        data = interactive()
    payload = json.dumps(_validated(data), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace("&", r"\u0026")
    return PAGE.replace("__CORE__", CORE).replace("__PANEL__", payload).encode("utf-8")


# Retain the full clock resolution here. Display formatting never feeds a decision.
CORE = r"""
"use strict";
const raw=["flat","jump","catboost","lightgbm","xgboost"];
const views={
 raw, global:["relay",...raw.map(m=>m+"_global")], relay:["relay","flat","flat_global"]
};
const metrics={
 loss:["Log Loss","Тест","↓"],auc:["AUC","Тест","↑"],brier:["Brier","Тест","↓"],
 valid:["Log Loss","Валидация","↓"]
};
const tol=1e-12;
function pick(path,cpu,clock="both"){
 for(let i=path.length-1;i>=0;i--)if(path[i][clock]<=cpu)return path[i];
 throw Error("Бюджет меньше времени первой пробы");
}
function select(panel,policy,cut="matched",clock="both"){
 const path=panel.paths[policy];
 return cut==="matched"?pick(path,panel.cap,clock):path[Number(cut)-1];
}
function mean(values){
 let total=0,carry=0;
 for(const x of values){
   const z=total+x;
   carry+=Math.abs(total)>=Math.abs(x)?(total-z)+x:(x-z)+total;
   total=z;
 }
 return (total+carry)/values.length;
}
function overview(panel,view="raw",cut="matched",clock="both"){
 const methods=views[view];
 const chosen=methods.map(name=>Object.values(panel).map(item=>select(item,name,cut,clock)));
 return methods.map((name,i)=>{
   const records=chosen[i], deltas=records.map((e,j)=>chosen[0][j].loss-e.loss);
   const wins=deltas.filter(x=>x < -tol).length, losses=deltas.filter(x=>x>tol).length;
   return {name,records,deltas,wins,losses,ties:records.length-wins-losses,
     loss:mean(records.map(e=>e.loss)),diff:mean(deltas),
     cpu:mean(records.map(e=>e[clock])),used:mean(records.map(e=>e.used)),
     finished:records.filter(e=>e.used===12).length};
 });
}
function limits(task,methods,clock,full){
 const start=task.start,cap=task.cap;
 const finish=Math.max(cap,...methods.map(m=>task.paths[m][11][clock]));
 const end=full?finish:cap;
 const prices=[start,cap,end];
 for(const m of methods)for(const e of task.paths[m])if(e[clock]>=start&&e[clock]<=end)prices.push(e[clock]);
 return {start,cap,finish,end,ticks:[...new Set(prices)].sort((a,b)=>a-b)};
}
function stairs(line,clock,start,end){
 // A set of simultaneous completions admits the longest completed prefix.
 const out=[{at:start,step:pick(line,start,clock)}];
 for(const step of line){
   const at=step[clock];
   if(at<=start||at>end)continue;
   if(at===out[out.length-1].at)out.pop();
   out.push({at,step});
 }
 return out;
}
function extent(lines,metric){
 const ys=lines.flatMap(line=>line.map(r=>r.step[metric])),lo=Math.min(...ys),hi=Math.max(...ys);
 const pad=Math.max((hi-lo)*.125,1e-7);
 return [Math.max(0,lo-pad),hi+pad];
}
"""


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Бюджет подбора · Flat и Jump · Исследование 246</title>
<style>
:root{
 --ink:#142d40;--muted:#526978;--base:#132d40;--line:#dce5eb;--wash:#f3f6f9;--paper:#fff;
 --blue:#2551ac;--teal:#007361;--rust:#ae482a;--bluebg:#edf3ff;--light:#eff4f7;
 --shadow:0 2px 6px #20384905;
}
*{box-sizing:border-box}
body{margin:0;background:#f2f5f8;font:14px/1.45 "Segoe UI",Roboto,Arial,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
nav,main{max-width:1360px;margin:auto;padding:0 clamp(16px,3vw,40px)}
header{background:var(--base);color:#fff}
nav,.brand,.links,.row,.seg,.hero,.tools,.clock,.model,.legend,.bar,.info,.chooser,.summaryfoot,.caption,.times,.reading,.key,footer{display:flex;align-items:center;gap:12px}
nav,.row,.hero,.chooser,.summaryfoot,.times,.reading,.caption,footer{justify-content:space-between}
.row,.legend,.tools,.bar,.clock,.chooser,.info,.summaryfoot,.times,.reading,.caption,footer{flex-wrap:wrap}
nav{min-height:51px}
.brand{font-size:17px;font-weight:650;letter-spacing:-.3px;gap:9px}
.brand span{border-left:1px solid #728692;padding-left:13px;font-size:12px;letter-spacing:.025em;font-weight:480;color:#d4e4ee;margin-left:4px}
.links{gap:20px}
a{color:inherit;text-underline-offset:3px}
nav a{text-decoration:none;color:#f1f7fa;font-size:13px}
nav a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,2.4vw,34px);line-height:1.13;font-weight:640;letter-spacing:-.036em}
h2{font-size:20px;letter-spacing:-.024em;font-weight:640;line-height:1.25}
h3{font-size:16px;letter-spacing:-.015em;font-weight:620;line-height:1.3}
.subtitle,.muted,.small,.label,.caption,.info,.summaryfoot,footer{color:var(--muted)}
.label{font-size:12px}.small,.caption,.info,.summaryfoot,footer{font-size:12.5px}
.subtitle{margin-top:5px;font-size:14px;max-width:800px}
.eyebrow{font-size:11.5px;text-transform:uppercase;letter-spacing:.09em;font-weight:660;color:#4a6680}
section{scroll-margin-top:12px}
.hero{margin:19px 0 15px;gap:18px}
button,input,select,summary{font:inherit;color:inherit;cursor:pointer}
button,select{background:white;border:1px solid #cbd9e3;border-radius:7px;min-width:0;max-width:100%;padding:6px 11px;font-size:13px;line-height:1.38;font-weight:550}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible,#plot:focus-visible{outline:3px solid #81a8e8;outline-offset:2px}
button:hover,select:hover{border-color:#9bb3cb;background:#f1f6fc}
button[aria-pressed=true]{color:var(--blue);background:var(--bluebg);border-color:#c5d6ef}
button:disabled{opacity:.48;cursor:default}
button svg{vertical-align:middle}
.seg{padding:3px;width:fit-content;gap:2px;background:#fff;border:1px solid #cedbe4;border-radius:9px}
.seg button{font-size:12.5px;line-height:1.4;padding:5px 10px;border:0;border-radius:6px;white-space:nowrap;color:#475f72}
.seg button[aria-pressed=true]{background:var(--blue);color:#fff}
.card{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:16px 19px;box-shadow:var(--shadow);min-width:0}
.toolbar{gap:6px 12px}
.toolbar label{display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:600}
.toolbar select{font-size:13px;background:#fff;padding:7px 10px}
.scope{display:flex;gap:7px;align-items:center;flex-wrap:wrap}
.tag{background:var(--bluebg);color:#315395;padding:4px 9px;border-radius:6px;font-size:11.5px;font-weight:600}
.tag.alt{background:#f4eefa;color:#744495}
#overview{margin-top:10px}
#overview .row{gap:8px}
#summary{margin-top:9px}
.summaryrow{display:grid;grid-template-columns:1.33fr 1.05fr 1.03fr 1.22fr 2fr .9fr .88fr .8fr;align-items:center;gap:12px;text-align:right;font-size:13.5px;border-bottom:1px solid #e8eef2;min-height:37px;padding:4px 10px}
.summaryrow>*{min-width:0}
.summaryrow.base{background:#f2f8f6;border-radius:6px}
.summaryrow.head{min-height:30px;font-size:12px;color:#516779}
.summaryrow.head>:first-child{text-align:left}
.summaryrow.head>:nth-child(4),.summaryrow.head>:nth-child(5){text-align:center}
.model{gap:7px;text-align:left;font-weight:580;white-space:nowrap}
.mark{display:inline-flex;width:13px;min-width:13px;height:13px;align-items:center;justify-content:center}
.score{font-weight:640}
.win{color:var(--teal)}.loss{color:var(--rust)}
.counts{display:grid;grid-template-columns:1fr 1fr 1fr;gap:2px;text-align:center;padding:0 10%;font-weight:540}
.counts span:nth-child(2){border:solid #dbe3eb;border-width:0 1px;color:#657c8d}
.cells{display:grid;grid-template-columns:repeat(11,1fr);gap:3px;align-items:center}
.cells span{font-size:10px;text-align:center}
.cells button{min-width:0;padding:0;height:22px;border-radius:4px;background:#edf2f5;color:#516779;border:1px solid transparent;font-size:12px;line-height:1;font-weight:600}
.cells button.win{background:#d9efe8;color:#006852}
.cells button.loss{background:#fae3d8;color:#a1391e}
.cells button[aria-pressed=true]{border-color:#42658f;box-shadow:0 0 0 1px #42658f}
.cells button:hover{border-color:#537a9d}
.cells .index{background:transparent;height:15px;color:var(--muted);font-size:10px;font-weight:500;cursor:pointer}
.summaryfoot{margin-top:9px;gap:6px 20px}
.key{gap:12px;flex-wrap:wrap}
.key b{font-weight:620}
#gridnote{min-height:18px;font-size:12px;color:#405b72}
#study{margin-top:21px}
.chooser{margin-bottom:10px;gap:8px 18px}
.chooser h2{margin-top:3px;font-size:23px}
#tasks{gap:5px;margin-bottom:10px;display:grid;grid-template-columns:repeat(11,1fr)}
#tasks button{padding:7px 4px;line-height:1.3;font-size:12.5px;font-weight:560}
#tasks button span{font-size:10px;color:#607486;margin-right:5px;font-weight:500}
#tasks button[aria-pressed=true]{background:var(--base);color:white;border-color:var(--base)}
#tasks button[aria-pressed=true] span{color:#c3d6e1}
.info{gap:8px 15px;margin-top:3px}
.info b{color:var(--ink);font-weight:600}
.taskrow{gap:8px}
.taskrow h3{font-size:18px}
.taskrow .row{gap:8px}
.instrument{display:grid;grid-template-columns:minmax(0,1.56fr) minmax(365px,1fr);gap:22px;margin-top:12px;align-items:start}
.instrument>div{min-width:0}
.graph{border-right:1px solid var(--line);padding-right:21px}
.legend{gap:4px 10px;margin-bottom:6px}
.legend button{font-size:12px;font-weight:550;padding:4px 6px;display:flex;align-items:center;gap:6px;border-color:transparent;background:white;color:var(--ink)}
.legend button[aria-pressed=false]{background:#f2f5f7;color:#526370;text-decoration:line-through}
.legend button[aria-pressed=true]:hover{border-color:#adbfcb}
.legend button[aria-pressed=false] svg{filter:grayscale(1);opacity:.5}
.legend button.all{border-color:#cfdae5;color:#375978}
.frame{position:relative}
#plot{width:100%;height:304px;display:block;touch-action:pan-y;cursor:crosshair;outline-offset:2px}
#plot text{font:11.5px "Segoe UI",Arial,sans-serif;fill:var(--muted)}
#plot text.axis{font-size:12px;font-weight:580;fill:#3f596c}
#plot text.flag{font-size:12px;fill:white;font-weight:610}
#plot text.bound{font-weight:610;fill:#2f5597}
.slide{margin:0 0 0;display:block;height:18px;accent-color:var(--blue);width:100%}
.times{margin:7px 0;align-items:center;gap:5px 10px}
.times .tools{gap:5px}
.times button{padding:5px 9px}
#amount{font-size:19px;font-weight:650;letter-spacing:-.015em;color:#1b499e}
#amount span{font-size:12px;font-weight:500;color:var(--muted);margin-left:7px}
.caption{margin-top:5px;gap:8px}
.reading{margin:4px 0 8px;gap:5px}
.reading h3{font-size:17px}
#stamp{color:#224c94;background:#edf3fb;padding:4px 8px;font-size:12px;font-weight:590;border-radius:6px}
.snap{display:grid;grid-template-columns:1.27fr .58fr .67fr .89fr 1fr;align-items:center;gap:7px;min-height:39px;border:1px solid transparent;border-bottom-color:#e1e9ee;font-size:13px;padding:5px 7px;text-align:right;border-radius:0;width:100%;font-weight:470}
.snap.head{color:var(--muted);font-size:11.5px;min-height:30px}
.snap.head span:first-child{text-align:left}
.snap[aria-pressed=true]{background:var(--bluebg);color:var(--ink);border-color:#ccdcfa;border-radius:6px}
.snap.off .mark{opacity:.35}
.snap.off .model{color:var(--muted)}
.detail{margin-top:10px;background:#f2f6f9;border-radius:9px;padding:11px 12px}
.detail .row{gap:5px}
.detail .row .model{font-size:14px}
.detail p{font-size:12.5px;line-height:1.45;color:#455e70}
.detail p b{color:var(--ink);font-weight:600}
.values{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:9px 0 8px}
.values div{display:grid;gap:2px;font-size:11.5px;color:var(--muted)}
.values b{font-weight:615;color:var(--ink);font-size:13px}
.big{margin-top:11px}
details{border-top:1px solid #d6e0e7;margin-top:14px}
summary{font-weight:605;list-style:none;padding:11px 2px 4px}
summary::-webkit-details-marker{display:none}
summary:after{content:"+";float:right;font-weight:450;color:#4f6578;font-size:21px;line-height:1}
details[open] summary:after{content:"−"}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:8px;font-size:13.5px;color:#425969}
.notes p{margin:5px 0 10px}
.notes b{color:var(--ink);font-weight:615}
.gridrow{display:grid;grid-template-columns:.87fr 1fr 1fr .8fr 1fr 1fr 1fr 1fr;gap:7px;align-items:center;text-align:right;width:100%;padding:6px 9px;font-size:13px;border:1px solid transparent;border-bottom-color:#e3eaf0;border-radius:0;min-height:34px;font-weight:440}
.gridrow.head{font-size:12px;color:var(--muted)}
.gridrow>span:first-child{text-align:left}
.gridrow.new>span:nth-child(3){font-weight:650;color:#234e91}
.gridrow[aria-pressed=true]{font-weight:620;background:#e4edff;color:var(--ink);border-color:#cbdbf8}
.gridrow.future{color:#536b7d;background:#fbfcfd}
.gridrow:disabled{opacity:1;color:#596e7d;background:#f7f9fa}
.gridrow .label{display:none}
.gridrow:hover{background:#eef4fb}
footer{padding:16px 0 24px}
@media(max-width:1190px){
 .card{padding:15px}.summaryrow{gap:8px;font-size:13px;padding:4px 8px}
 .summaryrow.head{font-size:11.5px}
 #tasks{grid-template-columns:repeat(6,1fr)}
 .instrument{grid-template-columns:minmax(0,1.44fr) minmax(348px,1fr);gap:15px}
 .graph{padding-right:14px}.snap{gap:5px;font-size:12.5px;padding:5px 6px}
 .snap .model{font-size:12.5px;gap:4px}
 .values b{font-size:12px}.values div{font-size:11px}
 .legend{gap:3px 4px}.legend button{padding:4px 4px}
 .cells{gap:2px}.cells button{height:20px}.counts{padding:0 5%}
}
@media(max-width:960px){
 .instrument{grid-template-columns:1fr}
 .graph{border-right:0;border-bottom:1px solid var(--line);padding:0 0 13px}
 .summaryrow{grid-template-columns:1.28fr 1fr 1fr 1.05fr 1.85fr .8fr 1fr;gap:8px;padding:5px 7px}
 .summaryrow>:last-child{display:none}
 .model{gap:5px}.counts{padding:0}.cells button{height:21px}
 .seg button{padding:5px 8px;font-size:12px}
 .hero{margin:17px 0 13px}
 #plot{height:294px}.snap{font-size:13px;min-height:36px}
 .snap .model,.values b{font-size:13px}
 .gridrow{font-size:12px;padding:6px 5px}
}
@media(max-width:790px){
 .summaryrow{grid-template-columns:1.2fr 1fr 1.1fr 1fr .8fr .87fr}
 .summaryrow>.cells{display:none}
 #tasks{grid-template-columns:repeat(4,1fr)}
 .notes{grid-template-columns:1fr;gap:0}
 .brand span{display:none}.brand{font-size:16px}
 .links{gap:13px}.links a{font-size:12px}
 .hero{align-items:flex-start;display:grid;gap:9px}
 .toolbar{gap:8px}.toolbar select{font-size:12px}
 .small,.caption,.summaryfoot{font-size:12px}
 .gridrow{grid-template-columns:.75fr .96fr .76fr .86fr 1fr 1fr}
 .gridrow>:nth-child(7),.gridrow>:nth-child(8){display:none}
}
@media(max-width:610px){
 main,nav{padding-left:12px;padding-right:12px}
 .card{padding:13px}.brand{font-size:14px}.brand span,.links a:first-child{display:none}
 h1{font-size:26px}h2{font-size:18px}.subtitle{font-size:13px}
 #overview{margin-top:10px}.row,.chooser{gap:7px}
 .summaryrow{grid-template-columns:1.2fr 1fr 1fr 1.05fr;gap:7px;padding:6px 2px;font-size:12px}
 .summaryrow>:nth-child(6),.summaryrow>:nth-child(7){display:none}
 .summaryrow.head{font-size:11px}
 .model{font-size:12px;gap:3px}.mark{width:11px;min-width:11px}
 .summaryfoot{font-size:11.5px}.key{gap:6px}
 #study{margin-top:17px}.chooser h2{font-size:20px}
 #tasks{grid-template-columns:repeat(3,1fr);gap:4px}
 #tasks button{padding:7px 2px;font-size:12px}
 #tasks button span{font-size:10px;margin-right:4px}
 .info{font-size:12px;gap:3px 9px}.taskrow h3{font-size:17px}
 .toolbar label{font-size:12px}.clock{gap:7px}
 .scope{gap:4px}.legend button{font-size:11.5px}
 .legend svg{width:24px}
 #plot{height:275px}.times button{padding:6px 8px;font-size:12px}
 .snap{gap:4px;padding:5px 4px;font-size:12px;grid-template-columns:1.31fr .69fr .72fr .9fr 1fr}
 .snap.head{font-size:11px}.snap .model{font-size:12px;gap:4px}
 .detail{padding:10px}.values b{font-size:12px}.values{gap:5px}
 .gridrow{padding:6px 3px;grid-template-columns:1fr 1fr 1fr;gap:7px}
 .gridrow.head{display:none}.gridrow .label{display:block;font-size:10.5px;font-weight:430}
 .gridrow>span:nth-child(4){text-align:left}
 .gridrow>:nth-child(7),.gridrow>:nth-child(8){display:none}
 .caption{font-size:11.5px}footer{font-size:12px}
}
@media(max-width:415px){
 .card{padding:10px}.brand svg{display:none}
 .seg button{font-size:11.5px;padding:5px 7px}.summaryrow{gap:4px;font-size:11.5px}
 .summaryrow.head{font-size:10.5px}.summaryrow .model{font-size:11.5px}
 .counts{gap:0}.counts span{padding:0 1px}.key{gap:5px}
 #tasks button span{display:none}.snap{font-size:11.5px}.snap .model{font-size:11px}
 .snap.head{font-size:10.5px}
 .values{grid-template-columns:1fr 1fr}.label{font-size:11.5px}
 #plot{height:263px}#amount{font-size:17px}
 #plot text{font-size:10.5px}#plot text.axis{font-size:11px}
}
@media print{body{background:white}.card{break-inside:avoid}nav,.toolbar{display:none}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><nav>
 <div class="brand"><svg aria-hidden="true" width="31" height="25" viewBox="0 0 31 25"><path d="M1 22H10V15H20V5H30" fill="none" stroke="#90dfce" stroke-width="2.7"/><path d="M1 4H12V9H24V19H30" fill="none" stroke="#a9c5ff" stroke-width="2.4"/><circle cx="20" cy="5" r="3" fill="white"/></svg>Flat &amp; Jump<span>Исследование 246</span></div>
 <div class="links"><a href="#overview">Сводка</a><a href="#study">График</a><a href="#method">Методика</a></div>
</nav></header>
<main>
 <div class="hero">
  <div><h1>Как меняется качество с бюджетом CPU</h1>
   <p class="subtitle">На каждом шаге доступна модель с лучшей валидационной Log Loss среди завершённых проб. На внешнем тесте её качество может меняться в обе стороны.</p></div>
 </div>
 <noscript>Для расчёта по встроенным данным нужен JavaScript. Страница работает без подключения к сети.</noscript>
 <div class="row toolbar">
  <div class="seg" role="group" aria-label="Состав сравнения">
   <button data-view="raw">Без калибровки</button><button data-view="global">С калибровкой</button><button data-view="relay">Flat и Relay</button>
  </div>
  <div class="clock"><label>Учёт CPU<select id="clock" aria-label="Учёт времени CPU"></select></label>
   <button id="reset">Сбросить</button></div>
 </div>
 <section class="card" id="overview">
  <div class="row">
   <div class="scope"><h2>11 задач с равным весом</h2><span class="tag" id="kind"></span></div>
   <div class="seg" role="group" aria-label="Сравнение по всем задачам">
    <button data-cut="matched">Бюджет B</button><button data-cut="1">1 проба</button><button data-cut="3">3 пробы</button><button data-cut="12">12 проб</button>
   </div>
  </div>
  <p class="small" id="definition" style="margin-top:5px"></p>
  <div id="summary" role="table" aria-label="Средние и парные разности на внешних тестах"></div>
  <div class="summaryfoot">
   <div class="key" id="signs"></div><span id="gridnote" aria-live="polite"></span>
  </div>
  <p id="criterion" class="small" style="margin-top:5px"></p>
 </section>
 <section id="study">
  <div class="chooser">
   <div><div class="eyebrow">Отдельная задача</div><h2>Какая модель уже доступна?</h2></div>
   <div class="tools">
    <select id="panel" aria-label="Задача"></select>
    <select id="family" aria-label="Методы для сравнения"></select>
    <select id="timer" aria-label="Проход для сравнения"></select>
   </div>
  </div>
  <div id="tasks" role="group" aria-label="Задачи в порядке реестра"></div>
  <div class="card">
   <div class="row taskrow">
    <div><h3 id="title"></h3><div id="samples" class="info"></div></div>
    <div class="row">
     <select id="metric" aria-label="Метрика на вертикальной оси"></select>
     <div class="seg" role="group" aria-label="Диапазон оси времени">
      <button data-span="matched">До B</button><button data-span="full">Все 12</button>
     </div>
    </div>
   </div>
   <div class="instrument">
    <div class="graph">
     <div class="legend" id="legend" role="group" aria-label="Показать или скрыть линии"></div>
     <div class="frame">
      <svg id="plot" role="img" aria-labelledby="graphTitle" aria-describedby="hint"></svg>
      <input id="budget" class="slide" type="range" min="0" max="1" step="any" value="1" aria-label="Доступный бюджет CPU, секунды">
     </div>
     <div class="times">
      <div id="amount"></div>
      <div class="tools">
       <button id="first">Начало</button><button id="back" title="Предыдущее завершение" aria-label="Предыдущее завершение">←</button>
       <button id="forward" title="Следующее завершение" aria-label="Следующее завершение">→</button>
       <button id="cap">К B</button>
      </div>
     </div>
     <p class="small" id="hint">Проведите по графику или сдвиньте ползунок. Стрелки переходят к соседнему завершению. Кнопки над графиком скрывают линии. Сводка по 11 задачам остаётся на своём срезе.</p>
    </div>
    <div>
     <div class="reading"><h3>На выбранной отметке</h3><span id="stamp"></span></div>
     <div id="snapshot" role="group" aria-label="Модель для подробного разбора"></div>
     <div id="detail" class="detail" aria-live="polite"></div>
     <p class="small" style="margin-top:9px">«Лидер» — номер пробы с лучшей Log Loss на валидации до калибровки. CPU — суммарное время завершённых проб. Выберите строку для разбора.</p>
    </div>
   </div>
   <details id="history">
    <summary id="historyLabel"></summary>
    <p class="small" id="historyHint"></p>
    <div id="steps" class="big"></div>
   </details>
  </div>
 </section>
 <details id="method" open>
  <summary>Как читать эксперимент</summary>
  <div class="notes">
   <div>
    <h3>Участники и порядок проб</h3>
    <p><b>Flat</b> назначает постоянную плату за парное условие в узле. У <b>Jump</b> тот же штраф на разность между ветвями, но только одиночные пороги. У этих двух методов одинаковые настройки каждой из 12 проб. У библиотек свои фиксированные последовательности.</p>
    <p>Проба идёт до 1 536 итераций или до 50 шагов без строгого улучшения. Берётся первый минимум валидационной Log Loss. При равенстве двух проб сохраняется более ранняя. У LightGBM число итераций иногда превышает число построенных деревьев. Обучение и валидация не объединяются для переобучения.</p>
    <p><b>С калибровкой.</b> Ко всему прогнозу в логитах добавляют поправку со сдвигом и изменением масштаба. Relay дополнительно корректирует первый парный переход в каждом дереве и последующие скачки. Обучение поправок использует ранее задействованную валидацию и может переобучиться. Модель выбирается до калибровки. Цена калибровки учитывается только при смене лидера.</p>
   </div>
   <div>
    <h3>Что означает бюджет B</h3>
    <p>Для каждой задачи получаем два полных замера времени CPU процесса. На каждом шаге берём больший из двух накопленных расходов. Складывать отдельные максимумы нельзя. Начало графика — максимальная цена первой пробы. Бюджет B — максимальная цена первых трёх проб. Оба максимума берутся по всем 11 процедурам, включая калибровки. При просмотре одного прохода границы B и начала сохраняются.</p>
    <p>Доступны только полностью завершённые пробы. Качество в момент завершения уже учитывает эту пробу. Учитываются обучение, внутренняя проверка и сохранение лучшего варианта. Подготовка данных, компиляция перед замером, внешние оценки и объяснения оплачиваются отдельно. Время CPU не измеряет задержку отдельного прогноза.</p>
    <p>Это срезы полного журнала с расходами вплоть до 12-й пробы. У каждой задачи один внешний тест, оба замера воспроизводят один и тот же подбор. Подвижный бюджет и калибровки служат диагностике. Описательные разности не устанавливают статистическую значимость или превосходство на других данных.</p>
   </div>
  </div>
 </details>
 <footer><span>Исследование 246 · Локальная копия расчётов</span><span>11 задач · 5 методов · 12 проб на метод</span></footer>
</main>
<script type="application/json" id="archive">__PANEL__</script>
<script id="core">__CORE__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const panel=JSON.parse($("archive").textContent), tasks=Object.keys(panel);
const names={flat:"Flat",jump:"Jump",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost",relay:"Relay"};
const modes={raw:"Без калибровки",global:"С калибровкой",relay:"Flat и Relay"};
const clocks={both:"Максимум двух",one:"Проход 1",two:"Проход 2"};
const labels={mot:"MOT",fanrpm:"FanRPM",metropt:"MetroPT",pgcb:"PGCB",i94flow:"I-94",ndvi:"NDVI",ijcnn1:"IJCNN1",svmguide1:"SVMguide1",nba:"NBA",txhousing:"TX Housing",clarklake:"Clark/Lake"};
const colors={
 flat:["#007463","",0],jump:["#5e48ab","7 3",1],catboost:["#ab550e","3 3",2],
 lightgbm:["#1767b5","9 3 2 3",3],xgboost:["#bb3458","10 4",4],relay:["#8b4093","5 2",5],
};
let view="raw",clock="both",cut="matched",task=tasks[0],metric="loss",full=false;
let chosen="flat",point=panel[task].cap,hidden=new Set(),chart=null,drag=null;
const el=(s)=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=(x,n=4)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace(".",",").replace("-","−");
const exact=x=>String(x).replace(".",",");
const signed=(x,n=6)=>Math.abs(x)<=tol?fmt(0,n):(x>0?"+":"−")+
 (Math.abs(x)<.5*10**(-n)?Math.abs(x).toExponential(2).replace(".",","):fmt(Math.abs(x),n));
const amount=(x,d=3)=>x>0&&x<.5*10**(-d)?exact(x.toExponential(2)):fmt(x,d);
const sec=x=>amount(x)+" с";
const dirs=x=>Math.abs(x)<=tol?"":x<0?"win":"loss";
const integer=n=>String(n).replace(/\B(?=(\d{3})+(?!\d))/g," ");
const base=m=>m.split("_")[0];
const name=m=>names[base(m)]+(view==="relay"&&m==="flat_global"?" · К":"");
const spec=m=>view==="relay"&&m==="flat_global"?["#1f66ac","7 3",3]:colors[base(m)];
const current=()=>panel[task];
const group=()=>views[view];
const visible=()=>group().filter(m=>!hidden.has(m));
const range=()=>limits(current(),group(),clock,full);
const selected=m=>pick(current().paths[m],point,clock);
function pressed(key,value){
 document.querySelectorAll("[data-"+key+"]").forEach(b=>b.setAttribute("aria-pressed",b.dataset[key]===value));
}
function options(obj,caption){
 return Object.entries(obj).map(([k,v])=>'<option value="'+el(k)+'">'+el(caption?caption(v,k):v)+'</option>').join("");
}
function symbol(shape,x,y,r,color){
 const polygon=points=>'<polygon points="'+points.map(([a,b])=>(x+a*r)+","+(y+b*r)).join(" ")+'" fill="'+color+'"/>';
 switch(shape){
 case 0:return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+color+'"/>';
 case 1:return polygon([[-1,-1],[1,-1],[1,1],[-1,1]]);
 case 2:return polygon([[0,-1.23],[-1.23,.97],[1.23,.97]]);
 case 3:return polygon([[0,-1.23],[-1.23,0],[0,1.23],[1.23,0]]);
 case 4:return polygon([[-1.18,-.9],[1.18,-.9],[0,1.23]]);
 default:return polygon([[-1,0],[-.5,-1],[.5,-1],[1,0],[.5,1],[-.5,1]]);
 }
}
function mark(m,line=false){
 const [c,d,s]=spec(m),w=line?30:13;
 return '<svg aria-hidden="true" width="'+w+'" height="13" viewBox="0 0 '+w+' 13">'+
 (line?'<line x1="0" x2="'+w+'" y1="6.5" y2="6.5" stroke="'+c+'" stroke-width="1.8" stroke-dasharray="'+(d||"none")+'"/>':"")+
 symbol(s,w/2,6.5,4.4,c)+'</svg>';
}
function label(m){
 return '<span class="model"><span class="mark">'+mark(m)+'</span>'+name(m)+'</span>';
}
function overviewCaption(){
 const anchor=name(group()[0]);
 const primary=view==="raw"&&clock==="both"&&cut==="matched";
 $("kind").textContent=primary?"Основной срез":"Дополнительный срез";
 $("kind").className=primary?"tag":"tag alt";
 $("definition").textContent=(cut==="matched"?
    "У каждой задачи свой общий лимит B. Он покрывает первые три пробы всех 11 процедур. При том же лимите более быстрые могут завершить больше.":
    cut==="1"?"После первой пробы у каждого участника. У Flat и Jump одинаковые настройки, расход CPU может отличаться.":
    "После "+cut+" завершённых проб у каждого участника. Расход CPU у методов различается.")+
   (view==="global"?" Все методы с общей калибровкой, у Relay есть дополнительные поправки.":
    view==="relay"?" Flat · К — обычная калибровка. Время поправки может изменить число доступных проб.":"");
 $("criterion").textContent=primary?"Критерий для Flat против каждой из трёх библиотек — меньшая средняя Log Loss и не менее 6 побед из 11. Сравнение с Jump проверяет роль парных условий.":
  "Этот срез показывает чувствительность к выбранным условиям. Для основного среза выберите «Без калибровки», «Максимум двух» и «Бюджет B».";
 $("signs").innerHTML="<span>Δ = "+anchor+" минус метод.</span><span><b class='win'>✓ Победы</b> / = ничьи / <b class='loss'>× поражения</b> "+anchor+".</span>";
 $("gridnote").textContent=gridCaption;
}
const gridCaption="Ничья при |Δ| ≤ 10⁻¹². Меньшая потеря лучше.";
function cellNote(e){
 const cell=e.target.closest("[data-cell]");
 $("gridnote").textContent=cell?cell.title.split(" · Открыть")[0]:gridCaption;
}
function drawOverview(){
 overviewCaption();
 pressed("view",view);pressed("cut",cut);
 $("clock").value=$("timer").value=clock;$("family").value=view;
 const summary=overview(panel,view,cut,clock);
 const anchor=name(group()[0]);
 const head='<div class="summaryrow head" role="row"><span>Метод</span><span>Log Loss ↓</span><span>Δ к методу</span><span>П / Н / Пор.</span>'+
   '<div class="cells">'+tasks.map((t,i)=>'<span>'+(i+1)+'</span>').join("")+'</div><span title="Среднее число завершённых проб">Проб</span><span title="Среднее время завершённых проб">CPU, с</span><span title="На скольких задачах завершились все пробы">Все 12</span></div>';
 $("summary").innerHTML=head+summary.map((m,i)=>{
   const cells=m.deltas.map((x,j)=>{
     const t=tasks[j];
     const text=(j+1)+". "+labels[t]+" · "+anchor+(i?" − "+name(m.name)+" = "+signed(x):" "+fmt(m.records[j].loss,6))+" · Открыть график на B";
     return '<button data-cell="'+t+'" data-rival="'+m.name+'" title="'+el(text)+'" aria-label="'+el(text)+'" class="'+(i?dirs(x):"index")+
       '" aria-pressed="'+(t===task)+'">'+(i?(Math.abs(x)<=tol?"=":x<0?"✓":"×"):(j+1))+'</button>';
   }).join("");
   const counts=i?'<span class="win">'+m.wins+'</span><span>'+m.ties+'</span><span class="loss">'+m.losses+'</span>':'<span></span><span>—</span><span></span>';
   return '<div class="summaryrow '+(i?"":"base")+'" role="row">'+label(m.name)+'<span class="score">'+fmt(m.loss,6)+
     '</span><span class="'+dirs(m.diff)+'">'+(i?signed(m.diff):"База")+'</span><span class="counts">'+counts+
     '</span><div class="cells">'+cells+'</div><span>'+fmt(m.used,2)+'</span><span>'+amount(m.cpu,2)+'</span><span>'+m.finished+' / 11</span></div>';
 }).join("");
 document.querySelectorAll(".summaryrow>*").forEach(cell=>cell.setAttribute("role",cell.parentElement.classList.contains("head")?"columnheader":"cell"));
}
function budgetNote(){
 const item=current(), [a,b,c]=item.n;
 $("title").textContent=labels[task]+" · "+item.title;
 $("samples").innerHTML="<span>Обучение <b>"+integer(a)+"</b></span><span>Валидация <b>"+integer(b)+
  "</b></span><span>Тест <b>"+integer(c)+"</b></span><span title='"+exact(item.cap)+"'>B <b>"+sec(item.cap)+"</b></span>";
 $("panel").value=task;
 pressed("task",task);pressed("cell",task);
}
function legend(){
 $("legend").innerHTML=group().map(m=>'<button data-line="'+m+'" aria-pressed="'+(!hidden.has(m))+
  '" title="Показать или скрыть линию '+name(m)+'">'+mark(m,true)+name(m)+'</button>').join("")+
  '<button class="all" id="all">Все линии</button>';
}

function axisLabel(x,y,text,anchor="middle",style=""){
 return '<text x="'+x+'" y="'+y+'" class="'+style+'" text-anchor="'+anchor+'">'+text+'</text>';
}
function segment(x,y,x2,y2,c,dashed="none"){
 return '<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-dasharray="'+dashed+'"/>';
}
function graph(){
 const svg=$("plot"),w=svg.clientWidth,h=svg.clientHeight;
 const {start,cap,end,ticks}=range(),delta=end-start,solo=delta===0;
 const methods=visible(),lines=methods.map(m=>stairs(current().paths[m],clock,start,end));
 const [lo,hi]=extent(lines,metric),[title,part,arrow]=metrics[metric];
 const digits=(d,min)=>Math.max(min,Math.min(9,Math.ceil(-Math.log10(d))+1));
 const decimals=digits((hi-lo)/4,3);
 const L=56+Math.max(0,decimals-4)*6,R=w-13,T=38,B=h-30;
 const x=t=>solo?(L+R)/2:L+(R-L)*(t-start)/delta;
 const y=v=>B-(B-T)*(v-lo)/(hi-lo);
 chart={start,end,cap,x,y,L,R,T,B,w,ticks};
 let str='<title id="graphTitle">'+el(current().title)+' · '+part+' · '+title+' '+arrow+
   ' по времени CPU в секундах. Соседняя таблица показывает значения на выбранной отметке.</title>';
 str+=axisLabel(4,17,part+" · "+title+" "+arrow,"start","axis")+axisLabel(w-2,17,"CPU, с","end","axis");
 if(end>cap){
   str+='<rect x="'+x(cap)+'" y="'+T+'" width="'+(R-x(cap))+'" height="'+(B-T)+'" fill="#f3f6fa"/>';
   str+=segment(x(cap),T,x(cap),B,"#8395ac","5 4");
   str+=axisLabel(x(cap),T-5,"B","middle","bound");
 }
 for(let i=0;i<=4;i++){
   const v=lo+(hi-lo)*i/4;
   str+=segment(L,y(v),R,y(v),i?"#dce4ec":"#a7bac9");
   str+=axisLabel(L-8,y(v)+4,fmt(v,decimals),"end");
 }
 const dx=digits(delta/4,1),length=fmt(end,dx).length;
 const count=Math.max(1,Math.min(5,Math.floor((R-L)/(10*length+10))));
 const times=solo?[start]:Array.from({length:count+1},(_,i)=>start+delta*i/count);
 times.forEach((v,i)=>{
   str+=segment(x(v),B,x(v),B+4,"#9ba7b6");
   str+=axisLabel(x(v),B+18,solo?amount(v):fmt(v,dx),solo?"middle":i===0?"start":i===count?"end":"middle");
 });
 const order=methods.filter(m=>m!==chosen).concat(chosen);
 for(const m of order){
   const [c,d,s]=spec(m),line=lines[methods.indexOf(m)];
   let p="M"+x(start)+" "+y(line[0].step[metric]),dots="";
   line.forEach(({step,at},i)=>{
     const yy=y(step[metric]);
     if(i)p+="H"+x(at)+"V"+yy;
     if(!i||step.winner!==line[i-1].step.winner)dots+=symbol(s,x(at),yy,3.3,c);
   });
   p+="H"+x(end);
   str+='<g opacity="'+(m===chosen?1:.87)+'"><path d="'+p+'" stroke="'+c+'" stroke-width="'+
     (m===chosen?2.8:1.9)+'" stroke-dasharray="'+(d||"none")+'" fill="none" stroke-linejoin="round"/>'+dots+"</g>";
 }
 svg.setAttribute("viewBox","0 0 "+w+" "+h);
 svg.innerHTML=str+'<g id="cursor"></g>';
 const input=$("budget");
 input.style.marginLeft=(L-7)+"px";input.style.width=(R-L+14)+"px";
 input.disabled=solo;
 input.min=start;input.max=end;
 $("first").disabled=solo;
 $("hint").textContent=solo?"На этом срезе доступен один момент. Выберите «Все 12» для просмотра полной истории.":
   "Проведите по графику или сдвиньте ползунок. Стрелки переходят к соседней отметке. Маркеры показывают начальное значение и смену лидера. Кнопки над графиком скрывают линии. Сводка остаётся на своём срезе.";
}
function cursor(){
 const {x,y,T,B,start,end,cap}=chart,at=x(point);
 let s=segment(at,T-3,at,B+4,"#234f9b");
 const order=visible().filter(m=>m!==chosen).concat(chosen);
 for(const m of order){
   const [color,,shape]=spec(m),yy=y(selected(m)[metric]);
   s+=symbol(shape,at,yy,6,"white")+symbol(shape,at,yy,4.3,color);
 }
 $("cursor").innerHTML=s;
 $("budget").value=point;
 $("budget").setAttribute("aria-valuetext",exact(point)+" с");
 $("amount").innerHTML=sec(point)+'<span>'+(point===cap?"Бюджет B":point===start?"Начало":fmt(point/cap,2)+" × B")+"</span>";
 $("amount").title=exact(point)+" с";
 $("stamp").textContent=sec(point);
 $("back").disabled=point<=start;$("forward").disabled=point>=end;
 $("cap").disabled=point===cap;
 $("budget").title=exact(point)+" с";
}
function keepFocus(id,body){
 const key=document.activeElement?.dataset;
 const target=key?.method?"[data-method='"+key.method+"']":
  key?.used?"[data-used='"+key.used+"']":key?.line?"[data-line='"+key.line+"']":null;
 const focused=target&&$(id).contains(document.activeElement);
 $(id).innerHTML=body;
 if(focused)$(id).querySelector(target)?.focus({preventScroll:true});
}
function snapshot(){
 const [title,part,arrow]=metrics[metric];
 const last=metric==="valid"?"Вал. LL":title;
 const header=["Метод","Проб","Лидер","CPU, с",last+" "+arrow];
 const head='<div class="snap head">'+header.map(t=>"<span>"+t+"</span>").join("")+"</div>";
 const body=group().map(m=>{
   const e=selected(m);
   const desc=name(m)+". Завершено "+e.used+". Лидер "+e.winner+". CPU "+exact(e[clock])+" с. "+
     part+" · "+title+" "+exact(e[metric]);
   return '<button class="snap'+(hidden.has(m)?" off":"")+'" title="'+desc+'" aria-label="'+desc+'" data-method="'+m+
     '" aria-pressed="'+(m===chosen)+'">'+label(m)+"<span>"+e.used+"</span><span>№ "+e.winner+"</span><span>"+
     amount(e[clock])+'</span><span class="score">'+fmt(e[metric],6)+'</span></button>';
 }).join("");
 keepFocus("snapshot",head+body);
 const line=current().paths[chosen],e=selected(chosen),next=line[e.used];
 const read=[["Вал. Log Loss",e.valid],["Тест · LL",e.loss],["Тест · AUC",e.auc],["Тест · Brier",e.brier]];
 $("detail").innerHTML='<div class="row">'+label(chosen)+'<p>Проба <b>№ '+e.winner+'</b> · Итераций <b>'+
   integer(e.rounds)+'</b></p></div><div class="values">'+read.map(([key,v])=>
   '<div title="'+key+" "+exact(v)+'">'+key+"<b>"+fmt(v,6)+"</b></div>").join("")+
   '</div><p>'+(next?'До завершения пробы № '+next.used+' нужно ещё <b>'+sec(next[clock]-point)+'</b>.':
     'Все 12 проб завершены. Дальнейших измерений нет.')+'</p>';
 $("historyLabel").textContent="Все 12 проб · "+name(chosen)+" · "+clocks[clock];
 if($("history").open)historyRows();
}
function historyRows(){
 const e=selected(chosen);
 const titles=["Проба","CPU, с","Лидер","Итераций","LL вал.","LL тест","AUC тест","Brier тест"];
 $("historyHint").textContent="В каждой строке показан лидер после указанной пробы. Валидационная Log Loss дана до калибровки. "+
   "Строки раньше общего начала показывают ход поиска. Выберите любую строку после начала, чтобы перейти к её времени. "+
   "При одинаковом времени доступны все пробы на этой отметке.";
 const header='<div class="gridrow head">'+titles.map(s=>"<span>"+s+"</span>").join("")+"</div>";
 const lines=current().paths[chosen].map(step=>{
   const muted=step.used>e.used?" future":"",fresh=step.winner===step.used?" new":"";
   const vals=[step.used,amount(step[clock]),step.winner,integer(step.rounds),...["valid","loss","auc","brier"].map(k=>fmt(step[k],6))];
   const earlier=step[clock]<current().start;
   const desc=titles.map((s,i)=>s+" "+(i===1?exact(step[clock]):vals[i])).join(" · ")+(earlier?". До общего начала.":"");
   return '<button class="gridrow'+muted+fresh+'" data-used="'+step.used+'" aria-pressed="'+(step.used===e.used)+
     '" title="'+desc+'" aria-label="'+desc+'" '+(earlier?"disabled":"")+'>'+
     vals.map((v,i)=>'<span><span class="label">'+titles[i]+"</span>"+v+"</span>").join("")+"</button>";
 });
 keepFocus("steps",header+lines.join(""));
}
function move(t){
 point=Math.max(chart.start,Math.min(chart.end,t));
 cursor();snapshot();
}
function redraw(){
 pressed("span",full?"full":"matched");
 legend();graph();move(point);
}
function setTask(t){
 task=t;
 point=current().cap;
 budgetNote();redraw();
}
function configure(v,k){
 if(v!==view){
   if(!views[v].includes(chosen))chosen=views[v].find(m=>base(m)===base(chosen))||views[v][0];
   hidden.clear();
 }
 view=v;clock=k;point=current().cap;
 drawOverview();budgetNote();redraw();
}
function toggleLine(m){
 if(hidden.has(m))hidden.delete(m);
 else if(visible().length>1)hidden.add(m);
 if(hidden.has(chosen))chosen=visible()[0];
 pressedLine();graph();move(point);
}
function pressedLine(){
 document.querySelectorAll("[data-line]").forEach(b=>b.setAttribute("aria-pressed",!hidden.has(b.dataset.line)));
}
function jump(forward){
 const ticks=chart.ticks;
 const next=forward?ticks.find(t=>t>point):ticks.slice().reverse().find(t=>t<point);
 if(next!==undefined)move(next);
}
function fromPointer(e){
 const {L,R,w,start,end,ticks,x}=chart,rect=$("plot").getBoundingClientRect();
 const px=(e.clientX-rect.left)*w/rect.width;
 const nearest=ticks.reduce((a,t)=>Math.abs(x(t)-px)<Math.abs(x(a)-px)?t:a);
 move(Math.abs(x(nearest)-px)<=3?nearest:start+(end-start)*(px-L)/(R-L));
}
function init(){
 $("panel").innerHTML=options(panel,(v,k)=>labels[k]+" · "+v.title);
 $("timer").innerHTML=$("clock").innerHTML=options(clocks);
 $("family").innerHTML=options(modes);
 $("metric").innerHTML=options(metrics,([a,b,c])=>b+" · "+a+" "+c);
 $("tasks").innerHTML=tasks.map((t,i)=>'<button data-task="'+t+'" title="'+el(panel[t].title)+
  '" aria-label="'+el(labels[t]+" · "+panel[t].title)+'"><span>'+(i+1)+'</span>'+labels[t]+"</button>").join("");
 $("panel").onchange=e=>setTask(e.target.value);
 $("summary").onmouseover=$("summary").onfocusin=cellNote;
 $("summary").onmouseleave=$("summary").onfocusout=()=>{$("gridnote").textContent=gridCaption};
 $("family").onchange=e=>configure(e.target.value,clock);
 $("clock").onchange=$("timer").onchange=e=>configure(view,e.target.value);
 $("metric").onchange=e=>{metric=e.target.value;graph();move(point)};
 $("history").ontoggle=()=>{if($("history").open)historyRows()};
 $("budget").oninput=e=>move(e.target.valueAsNumber);
 $("budget").onkeydown=e=>{
   if(["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)){
     e.preventDefault();jump(e.key==="ArrowRight"||e.key==="ArrowUp");
   }
 };
 $("plot").onpointerdown=e=>{
   if(e.button!==0)return;
   drag=e.pointerId;$("plot").setPointerCapture(drag);fromPointer(e);
 };
 $("plot").onpointermove=e=>{if(e.pointerId===drag)fromPointer(e)};
 $("plot").onlostpointercapture=()=>{drag=null};
 document.addEventListener("click",e=>{
   const b=e.target.closest("button");if(!b||b.disabled)return;
   const d=b.dataset;
   if(d.view)configure(d.view,clock);
   if(d.cut){cut=d.cut;drawOverview()}
   if(d.cell){
     chosen=d.rival;hidden.delete(chosen);metric="loss";$("metric").value=metric;
     setTask(d.cell);
     $("study").scrollIntoView();
   }
   if(d.task)setTask(d.task);
   if(d.span){full=d.span==="full";redraw()}
   if(d.line)toggleLine(d.line);
   if(d.method){
     chosen=d.method;hidden.delete(chosen);pressedLine();graph();move(point);
   }
   if(d.used){
     const t=current().paths[chosen][Number(d.used)-1][clock];
     if(t>chart.end){full=true;point=t;redraw()}else move(t);
   }
   switch(b.id){
     case "first":move(chart.start);break;
     case "back":jump(false);break;
     case "forward":jump(true);break;
     case "cap":move(chart.cap);break;
     case "all":hidden.clear();pressedLine();graph();move(point);break;
     case "reset":
       task=tasks[0];chosen="flat";cut="matched";metric="loss";hidden.clear();full=false;
       $("metric").value=metric;$("history").open=false;configure("raw","both");break;
   }
 });
 configure(view,clock);
 const resize=()=>{graph();cursor()};
 if(typeof ResizeObserver==="function")new ResizeObserver(resize).observe($("plot"));
 else window.addEventListener("resize",resize);
}
init();
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Budget.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as f:
            f.write(html)
        print("Created", OUTPUT.name)
    else:
        ledger.require(OUTPUT.read_bytes() == html, "Budget.html differs from archive")
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
