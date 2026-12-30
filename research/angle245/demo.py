"""Build the standalone AngleBoost geometry and results explorer, or verify its bytes."""
import argparse
import csv
from fractions import Fraction
import json
from math import comb, isfinite, log, sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "results/245"
SUMMARY = FOLDER / "summary.csv"
OUTPUT = FOLDER / "Angles.html"
TASKS = ("main", "year", "sgemm", "cook", "jannis", "transfer", "nino", "video")
MODELS = ("axis", "canopy", "free", "jump", "flat", "open", "angle", "residual",
          "catboost", "lightgbm", "xgboost")
FIELDS = ("logloss", "auc", "brier", "cpu", "size", "half", "reserve", "fixed_05", "fixed_10")


def _read(source):
    """Include just the specified fields. Fail on missing or ambiguous rows."""
    rows = {task: {} for task in TASKS}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if any((reader.fieldnames or []).count(k) != 1 for k in ("task", "model", *FIELDS)):
            raise ValueError("Invalid column set")
        for row in reader:
            t, m = row["task"], row["model"]
            if t not in rows or m not in MODELS or m in rows[t]:
                raise ValueError(("Unknown or repeated row", t, m))
            values = {k: float(row[k]) for k in FIELDS}
            if not all(isfinite(x) and x >= 0 and (k in ("logloss", "cpu") or x <= 1)
                       for k, x in values.items()):
                raise ValueError(("Out of range", t, m))
            rows[t][m] = values
    if any(set(a) != set(MODELS) for a in rows.values()):
        raise ValueError("Incomplete panel")
    return {t: {m: rows[t][m] for m in MODELS} for t in TASKS}


def _certificate():
    """Union bound in the fixed 512-pair example. No simulation or fitted scores."""
    n = 512
    rho = 1 - 2/n
    fee = 2*log(5*n)*sqrt(1-rho*rho)
    first = next(k for k in range(n+1) if 8*(k+1)/n > fee)
    # L + n is binomial(2n, 0.7). Compare the sum of both tails as integers.
    bad = sum(comb(2*n, j)*7**j*3**(2*n-j) for j in range(n+first)) + 91**n
    bound = Fraction(bad, 100**n)
    if first != 88 or bound >= Fraction(4, 10**15):
        raise ValueError("The worked example has changed")
    return first, bound


CORE = r"""
"use strict";
function geometry(m,lambda,d,kind){
 const n=512, h=n/4, v=h/2;
 // Row groups A=0, A=1. C marks m points in each. B sends the unmarked
 // points of A=1 right and (XOR only) also sends the marked ones of A=0.
 const b0=kind==="xor"?m/4:0, b1=(n-m)/4;
 const p=b0/h,q=b1/h,w=(b0+b1)*((2*h-b0-b1)/(2*h));
 const a=v/(v+lambda),b=w/(w+lambda);
 const r=h*p*(1-p)+h*q*(1-q);
 const sin2=Math.min(1,r/w), cos=Math.abs((q-p)*Math.sqrt(v/w));
 const theta=Math.atan2(Math.sqrt(sin2),cos);
 const angle=(b-a+Math.sqrt((b-a)**2+4*a*b*sin2))/2;
 const residual=r>0?r/(r+lambda*Math.max(0,1-(p-q)**2)):0;
 const tau=2*Math.log(5*(d-1));
 const charges={angle,residual,flat:1,open:0};
 return {m,n,d,kind,lambda,v,w,p,q,r,a,b,sin2,cos,theta,angle,residual,tau,
   changed:kind==="xor"?2*m:m,charges};
}
function example(L) {
 const g=geometry(1,3,513,"xor");
 // One reversed pair changes the difference of the two success counts by 2.
 const A=2*g.a*L*L/g.n, B=2*g.a*(L+2)**2/g.n;
 const truth=2*g.a*(.4*g.n)**2/g.n;
 return {g,A,B,benefit:B-A,truth,population:truth*(g.cos**2-1),
   angle:g.tau*g.angle,residual:g.tau*g.residual,flat:g.tau};
}
"""


def _page(panel):
    threshold, _ = _certificate()
    encoded = json.dumps(panel, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return (PAGE.replace("__THRESHOLD__", str(threshold)).replace("__DATA__", encoded)
            .replace("__CORE__", CORE).encode("utf-8"))


def render() -> bytes:
    return _page(_read(SUMMARY))


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>AngleBoost · Сколько стоит изменить разбиение?</title>
<style>
:root{--ink:#172a38;--muted:#506476;--soft:#667783;--nav:#182e43;--line:#dce4e9;--wash:#edf2fc;--blue:#2554ae;--a:#1e6386;--b:#784397;--good:#006959;--red:#ae4321;--tint:#f3f6f9;--copper:#b95924}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f3f6f8;font:14px/1.46 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:var(--nav);color:white}
main,header>div{max-width:1340px;margin:auto;padding:0 clamp(16px,3vw,42px)}
header>div,.brand,nav,.line,.row,.segment,.read,.setting,.sublabel,.step,.key,.badges,.compare,.move,.chips,.info,.wtext,.splitTitle,.time,.labels,footer{display:flex;align-items:center;gap:12px}
header>div,.line,.read,.sublabel,.compare,.move,.labels,footer{justify-content:space-between}
header>div{min-height:51px}
.brand{font-size:17px;font-weight:650;gap:9px;letter-spacing:-.3px}
.brand span{margin-left:4px;padding-left:13px;border-left:1px solid #6f8394;font-weight:450;font-size:12px;color:#cedee8;letter-spacing:.03em}
nav{gap:20px}
nav a{font-size:13px;font-weight:520;color:#e3edf6;text-decoration:none}
nav a:hover{text-decoration:underline;text-underline-offset:4px}
button,input,select,summary{font:inherit;color:inherit;cursor:pointer}
button,select{border:1px solid #cdd9e0;font-size:13px;background:white;font-weight:560;border-radius:7px;padding:5px 11px}
select{max-width:100%;min-width:0;text-overflow:ellipsis}
button:hover,select:hover{border-color:#b1bfcc;background:#f2f6fc}
button[aria-pressed=true]{color:var(--blue);background:#e8effe;border-color:#cddcf9}
input[type=range]{accent-color:var(--blue);width:100%;margin:0;display:block;height:19px}
input:focus-visible,summary:focus-visible,select:focus-visible,button:focus-visible,a:focus-visible{outline:3px solid #83a2e3;outline-offset:3px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3vw,40px);font-weight:640;line-height:1.13;letter-spacing:-.04em}
h2{font-size:clamp(21px,1.9vw,27px);line-height:1.22;letter-spacing:-.03em;font-weight:640}
h3{font-size:17px;letter-spacing:-.015em;font-weight:640}
.hero{margin:20px 0 16px}
.hero p,.lead{margin-top:7px;font-size:15px;max-width:960px;color:var(--muted)}
.row,.line{flex-wrap:wrap}
.caption,.label,.muted,.note,footer{font-size:12.5px;line-height:1.46;color:var(--muted)}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;min-width:0;padding:17px 19px}
.label{font-size:12px}
.badge{font-size:12px;font-weight:650;background:#e8eff8;color:#315482;padding:4px 10px;border-radius:6px;white-space:nowrap;display:inline-flex}
.eyebrow{font-size:11.5px;text-transform:uppercase;letter-spacing:.09em;font-weight:670;color:#476785}
.step{align-items:flex-start;gap:10px}
.step>span{display:inline-flex;align-items:center;justify-content:center;min-width:27px;height:27px;border-radius:8px;font-size:14px;font-weight:630;line-height:1;color:#dbeaf3;background:var(--nav)}
.step p{margin:4px 0 0}
.segment{border:1px solid #cfdae2;border-radius:8px;background:white;padding:3px;gap:1px}
.segment button{border:0;background:transparent;padding:5px 12px;border-radius:5px;font-weight:580;font-size:13px;color:var(--muted);white-space:nowrap}
.segment button:hover{background:#eef3fa}
.segment button[aria-pressed=true]{background:var(--blue);color:white}
.controls{display:grid;grid-template-columns:1.15fr 1.12fr .86fr .92fr;gap:25px;padding:13px 18px;align-items:center}
.controls>div{min-width:0}
.controls .segment{margin-top:4px;display:inline-flex}
.setting{justify-content:space-between;font-size:13px;font-weight:560;gap:3px;line-height:1.15;min-height:26px}
.setting output{color:var(--blue);font-size:16px;font-weight:620;white-space:nowrap}
.controls .caption{margin-bottom:5px}
.shortcuts{margin:10px 0 13px;gap:6px}
.shortcuts button{font-size:12px;padding:4px 10px}
.shortcuts .muted{margin:0 6px 0 2px}
.geometry{display:grid;grid-template-columns:1.01fr 1fr 1.12fr;gap:13px}
.prism{display:grid;grid-template-columns:.7fr 1fr 1fr;gap:5px;align-items:stretch;margin-top:12px;font-size:12px;text-align:center}
.prism .guide{display:grid;align-content:center;color:var(--muted);padding:3px}
.prism .guide strong{font-size:13px;color:var(--ink);font-weight:580}
.prism .cell{display:grid;align-content:center;border-radius:8px;min-height:75px;border:1px solid transparent;gap:3px;background:#eff3f6}
.prism .cell.one{background:#eae5f5}
.prism .cell.changed{border:1.5px dashed var(--copper)}
.prism b{font-size:23px;line-height:1.05;font-weight:620}
.prism .cell span{color:#425564;font-weight:550}
.prism .cell.changed span{color:#983b17}
.prism .cell.empty{opacity:.5}
.prism .guide:first-child{font-family:Georgia,serif;font-size:14px;color:#4e6677}
#arc{display:block;width:100%;height:207px;margin-top:6px}
.move{margin:13px 0 5px;border-top:1px solid var(--line);padding-top:10px}
.move b{font-size:19px;font-weight:620;white-space:nowrap}
.move i{font-style:normal;color:var(--muted);font-size:13px}
.read{margin:3px 0 10px}
.read>div{display:grid;gap:2px}
.read b{font-size:21px;font-weight:630;letter-spacing:-.025em}
.read>div:last-child{text-align:right}
.price{display:grid;gap:5px;margin:12px 0;font-size:13px}
.track{height:8px;position:relative;background:#eef2f5;border-radius:6px}
.track i{position:absolute;height:100%;background:#a1b3c2;border-radius:6px;left:0}
.price.focus .track i{background:var(--blue)}
.price.focus .line{color:#194da2;font-weight:600}
.price.residual .track i{background:#9872b3}
.explain{color:var(--muted);font-size:13px;padding:10px 12px;border-radius:8px;background:var(--tint);margin-top:10px}
.explain strong{color:var(--ink);font-weight:630}
details{margin-top:11px;border-top:1px solid #d5dfe6}
summary{font-size:14px;font-weight:610;cursor:pointer;list-style:none;padding:11px 1px 5px}
summary:after{content:"+";float:right;font-size:20px;line-height:1;color:#587087}
summary::-webkit-details-marker{display:none}
details[open] summary:after{content:"−"}
.proof{display:grid;grid-template-columns:1fr 1fr;gap:22px;font-size:14px;color:#475c6c;padding:7px 2px}
.proof h3{color:var(--ink);font-size:15px}
.proof p{margin:7px 0}
.formula,em{font-family:Georgia,"Times New Roman",serif;font-size:17px;color:var(--ink)}
section.major{margin-top:26px;scroll-margin-top:12px}
.major h2{margin-top:5px}
.case{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;margin-top:14px}
.scene{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin:9px 0 16px}
.scene>div{background:var(--tint);padding:9px 11px;border-radius:8px;display:grid;gap:3px}
.scene strong{font-size:19px;font-weight:600}
.scene .signal{background:#eaf1fa;color:var(--blue)}
.case .setting{margin-top:10px}
.case .chips{margin-top:10px;gap:5px;flex-wrap:wrap}
.case .chips button{font-size:12px}
.caseTable{display:grid;grid-template-columns:1.1fr 1fr 1.1fr 1fr;align-items:center;text-align:right;font-size:13px}
.caseTable>span{padding:9px 6px;border-bottom:1px solid #e6ecf0}
.caseTable>span:nth-child(4n+1){text-align:left;font-weight:590}
.caseTable:not(#exampleRows)>span:nth-child(-n+4){font-size:12px;color:var(--muted);font-weight:470}
.caseTable .pick{background:var(--wash);font-weight:590}
.good{color:var(--good)}.bad{color:var(--red)}
.callout{border-left:3px solid #8e5432;background:#fcf4ec;border-radius:4px 9px 9px 4px;color:#654126;padding:10px 12px;margin:12px 0 0;font-size:13px}
.results{margin-top:14px}
.panelSelect{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.panelSelect button{font-size:13px;padding:6px 12px}
.panelSelect .split{height:22px;width:1px;background:#cfd9e0;margin:0 5px}
.panelSelect button[aria-pressed=true]{color:#fff;background:var(--blue);border-color:var(--blue)}
.readout{padding:12px 2px 6px}
.readout .line{gap:8px}
.order{display:grid;grid-template-columns:minmax(110px,1.4fr) 1fr 1.4fr .95fr .8fr .87fr .9fr .91fr .91fr;align-items:center;gap:9px;border-radius:6px;font-size:13.5px;text-align:right;padding:8px 10px;width:100%;min-height:39px}
.order>span:first-child{text-align:left}
.order .model{display:flex;gap:9px;align-items:center;font-weight:570;white-space:nowrap}
.num{font-size:12px;color:#586e81;min-width:18px;text-align:center}
.order.main{background:var(--wash);color:#16498f;font-weight:640}
button.order{border:none;border-bottom:1px solid #e7edf1;border-radius:0;font-weight:440}
button.order:hover{background:#f5f8fc}
button.order[aria-pressed=true]{box-shadow:inset 3px 0 var(--blue);background:#f5f8fc}
button.order.main{background:var(--wash);color:#16498f;font-weight:605}
.primary{font-weight:650}
.delta{position:relative;padding-bottom:7px}
.delta .track{height:3px;position:absolute;left:0;bottom:1px;width:100%;background:linear-gradient(to right,transparent 49.5%,#8da0af 49.5% 50.5%,transparent 50.5%)}
.delta .track i{background:currentColor}
.headers{color:var(--muted);font-size:12px}
.summary{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:12px}
.summary .cell{border:1px solid var(--line);border-radius:9px;background:#f9fbfc;padding:9px 12px;min-width:0}
.summary .cell b{display:block;font-size:16px;font-weight:590;margin:4px 0}
footer{padding:12px 0 20px;flex-wrap:wrap}
@media(max-width:1110px){
 .card{padding:14px}.geometry{gap:10px}.controls{gap:16px;grid-template-columns:1.04fr 1.06fr .94fr 1fr}
 .segment button{padding:5px 8px;font-size:12px}.setting{font-size:12px}.setting output{font-size:14px}
 .order{gap:6px;grid-template-columns:1.32fr .95fr 1.12fr .86fr .68fr .77fr .77fr .84fr .84fr;font-size:12.5px}
 .order .model{gap:6px}.headers{font-size:11.5px}.summary .cell{padding:9px}
 .summary .cell b{font-size:14px}.scene{gap:6px}.scene>div{padding:8px}.scene strong{font-size:16px}
}
@media(max-width:945px){
 .controls{grid-template-columns:1fr 1fr;gap:12px 25px}.geometry{grid-template-columns:1fr 1fr}
 .geometry>section:last-child{grid-column:span 2}.prices{display:grid;grid-template-columns:1fr 1fr;gap:10px 24px;margin-top:12px}
 .price{margin:0}.case{grid-template-columns:1fr}.results .line{flex-wrap:wrap}
 .order{grid-template-columns:minmax(105px,1.3fr) 1fr 1.25fr 1fr 1fr 1fr 1fr}
 .order>span:nth-child(7),.order>span:nth-child(8){display:none}
 .summary{grid-template-columns:1fr 1fr}.summary .cell:last-child{grid-column:span 2}
}
@media(max-width:735px){
 .brand span{display:none}.brand{font-size:15px}nav{gap:9px}nav a{font-size:12px}
 .hero p,.lead{font-size:14px}.hero{margin:17px 0 12px}.proof{grid-template-columns:1fr;gap:4px}
 .card{padding:13px}.step{gap:7px}.step>span{min-width:24px;height:24px}
 .read b{font-size:18px}h3{font-size:16px}.controls{gap:10px 14px}
 .order{grid-template-columns:minmax(103px,1.3fr) 1fr 1.15fr 1fr 1fr}
 .order>span:nth-child(6),.order>span:nth-child(9){display:none}
}
@media(max-width:590px){
 main,header>div{padding-left:12px;padding-right:12px}nav{gap:10px}nav a:first-child{display:none}
 .geometry{grid-template-columns:1fr}.geometry>section:last-child{grid-column:auto}
 .controls{grid-template-columns:1fr 1fr}.controls .setting{flex-wrap:wrap;gap:3px}
 .controls>div:first-child,.controls>div:nth-child(2){grid-column:span 2}
 .controls .segment{display:flex}.controls .segment button{flex:1}
 .setting{font-size:12px}.controls>div:nth-child(3) .setting,.controls>div:nth-child(4) .setting{display:grid;min-height:44px}
 .shortcuts{gap:5px}.shortcuts .muted{display:none}.shortcuts button{font-size:11.5px;padding:5px 6px}
 .prism .cell{min-height:64px}#arc{height:187px}.read{margin-top:5px}
 .prices{column-gap:13px}.price{font-size:12px}.price .line{gap:4px}
 .caseTable{font-size:12px}.caseTable>span{padding:8px 4px}.caseTable:not(#exampleRows)>span:nth-child(-n+4){font-size:11px}
 .panelSelect button{padding:6px 9px;font-size:12px}.panelSelect .split{display:none}
 .order{grid-template-columns:minmax(95px,1.15fr) 1fr 1.1fr;font-size:12.5px;gap:6px;padding:8px 5px}
 .order>span:nth-child(4),.order>span:nth-child(5){display:none}.order .model{gap:4px}.num{font-size:11.5px;min-width:16px}
 .headers{font-size:11.5px}.summary{grid-template-columns:1fr;gap:6px}.summary .cell:last-child{grid-column:auto}
 .summary .cell b{margin:1px 0}.summary .cell{padding:7px 10px}.case .chips button{font-size:11.5px;padding:5px 8px}
 .scene .label{font-size:11.5px}.scene strong{font-size:16px}
}
@media(max-width:380px){
 .card{padding:11px}h1{font-size:24px}.price .line{flex-wrap:wrap}
 .brand{font-size:14px}.brand svg{display:none}.caseTable>span{padding:8px 2px}
 .order{gap:4px;font-size:12px;grid-template-columns:95px 1fr 1.1fr}.headers{font-size:11px}
 .scene>div{padding:6px}.scene{gap:4px}.scene .label{font-size:10px}
 .hero p,.lead{font-size:13px}.control .row{flex-wrap:wrap}
}
@media print{body{background:white}header{color:var(--ink);background:white}nav,.brand span{display:none}.card{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div>
 <div class="brand"><svg width="30" height="27" viewBox="0 0 30 27" aria-hidden="true"><path d="M3 23L25 3" stroke="#dcbeff" fill="none" stroke-width="2.6"/><path d="M3 23H29" stroke="#91dcde" stroke-width="2.6"/><path d="M14 23A11 11 0 0 0 11.14 15.60" stroke="white" fill="none" stroke-width="1.7"/></svg>AngleBoost <span>Исследование 245</span></div>
 <nav aria-label="Разделы"><a href="#geometry">Геометрия</a><a href="#counter">Контрпример</a><a href="#results">Сравнение</a></nav>
</div></header>
<main>
 <section class="hero" id="geometry">
  <h1>Сколько стоит изменить разбиение?</h1>
  <p>Если правило на двух полях почти повторяет обычный порог, AngleBoost снижает плату за его выбор. Меняйте число строк, которые переходят в другую ветвь, и сравнивайте способы назначить цену.</p>
 </section>
 <noscript>Для графиков и расчётов включите JavaScript. Страница работает без сети.</noscript>
 <section class="card controls">
  <div>
   <div class="label">Парное правило B</div>
   <div class="segment" id="kind" role="group" aria-label="Парное правило">
    <button data-kind="xor">Диагональ XOR</button><button data-kind="corner">Один угол</button>
   </div>
  </div>
  <div>
   <label class="setting" for="marks">Метки C на каждой стороне <output id="m"></output></label>
   <input id="marks" type="range" min="0" max="256" value="1">
  </div>
  <div>
   <label class="setting" for="reg">Штраф за скачок λ <output id="lambda"></output></label>
   <input id="reg" type="range" min="0" max="8" value="3" step=".25">
  </div>
  <div>
   <label class="setting" for="width">Всего полей d <output id="fields"></output></label>
   <input id="width" type="range" min="2" max="513" value="513">
  </div>
 </section>
 <div class="row shortcuts"><span class="muted">Сценарии</span>
  <button data-preset="same">Совпадение</button><button data-preset="near">Почти совпадают</button>
  <button data-preset="tilt">Угол 60°</button><button data-preset="right">Угол 90°</button><button data-preset="corner">Четверть узла</button>
 </div>
 <div class="geometry">
  <section class="card">
   <div class="step"><span>1</span><div><h3>Какие строки меняют ветвь</h3><p class="caption">В узле 1 024 строки равного веса. У исходного порога A по 512 строк слева и справа.</p></div></div>
   <div class="prism">
    <div class="guide">A ↓ C →</div>
    <div class="guide"><strong>C = 0</strong>Без метки</div>
    <div class="guide"><strong>C = 1</strong>С меткой</div>
    <div class="guide"><strong>A = 0</strong>Слева</div><div class="cell" id="cell0"></div><div class="cell" id="cell1"></div>
    <div class="guide"><strong>A = 1</strong>Справа</div><div class="cell" id="cell2"></div><div class="cell" id="cell3"></div>
   </div>
   <div class="move"><span class="label">Перешли в другую ветвь</span><b id="moved"></b></div>
   <p id="rule" class="caption"></p>
  </section>
  <section class="card">
   <div class="step"><span>2</span><div><h3>Угол между разбиениями</h3><p class="caption">Каждый луч задаёт нормированное распределение строк по ветвям после центрирования.</p></div></div>
   <svg role="img" aria-label="Горизонтальный луч A и луч B под углом к A" id="arc"></svg>
   <div class="read"><div><span class="label">Угол θ</span><b id="theta"></b></div>
    <div><span class="label">|cos θ|</span><b id="rho"></b></div><div><span class="label">sin θ</span><b id="sine"></b></div></div>
   <p class="caption">Угол измеряет близость решений о ветвлении. При обмене названий ветвей он сохраняется.</p>
  </section>
  <section class="card">
   <div class="step"><span>3</span><div><h3>Сколько нужно выиграть</h3><p class="caption">Чтобы заменить порог A, пара B должна выиграть у него больше начисленной платы.</p></div></div>
   <div class="prices" id="fees"></div>
   <div class="explain" id="feeNote"></div>
   <p class="caption" style="margin-top:8px">Шкала от 0 до полной платы τ. Сравнение относится к одному узлу и не измеряет итоговую Log Loss на тесте.</p>
  </section>
 </div>
 <details>
  <summary>Как вычисляются угол и плата</summary>
  <div class="proof">
   <div><h3>Бинарные решения как направления</h3>
    <p>В каждой строке порог A и условие на втором поле C дают по биту. Вариант B = A XOR C переводит в правую ветвь строки с одним единичным битом. Выбранный угол B = A(1 − C) оставляет справа только строки с A = 1 и C = 0.</p>
    <p>В общем случае вклад строки определяется её текущим гессианом hᵢ. В демонстрации у всех hᵢ = ¼. Для бита S берём массу H = Σhᵢ, долю правой ветви p и V = Hp(1−p). Координаты единичного направления равны √hᵢ (Sᵢ−p) / √V.</p>
    <p>Для локальных сумм отрицательного градиента G и Gᵣ во всём узле и справа балл равен (Gᵣ − pG)²/(V + λ). Штраф λ действует на разность между значениями потомков. Коэффициент сжатия c = V/(V + λ).</p>
   </div>
   <div><h3>Две оценки одного преимущества</h3>
    <p>Пусть a и b — коэффициенты сжатия A и B. Косинус θ равен модулю скалярного произведения их направлений. Угловой множитель — максимальная разность баллов B и A на единицу квадратичной энергии нормированных градиентов.</p>
    <p class="formula">α = (b − a + √((b − a)² + 4ab sin² θ)) / 2</p>
    <p>Для остатка, ортогонального A, своя нормировка. При разных направлениях её множитель равен ab sin² θ / (a − b cos² θ). При совпадении разбиений оба множителя равны нулю. Проверка residual служит отдельной диагностикой.</p>
    <p>Общая шкала τ = 2 ln(5(d−1)) учитывает четыре угла и диагональ для каждого другого поля. Она не учитывает все пороги. Уровень ложных срабатываний не гарантирован. В коде новый балл после оплаты должен превысить текущий лучший более чем на 10⁻¹⁰.</p>
    <p id="details" class="explain"></p>
   </div>
  </div>
 </details>
 <section id="counter" class="major">
  <div class="eyebrow">Контрпример · Отдельный расчёт</div>
  <h2>Пара меняет всего две строки и выигрывает на шуме</h2>
  <p class="lead">Здесь метка зависит только от A. Истинная вероятность единицы равна 0,3 слева и 0,7 справа. Среди 512 возможных вторых полей каждое отмечает свою пару строк, по одной с каждой стороны.</p>
  <div class="case">
   <div class="card">
    <div class="line"><h3>Одна пара с обратными метками</h3><span class="badge">λ = 3 · d = 513</span></div>
    <p class="caption" style="margin-top:6px">Слева выпала единица, справа ноль. Правило XOR меняет эти две строки местами. Угол с A равен 5,07°.</p>
    <div class="scene">
     <div><span class="label">Единиц слева</span><strong id="left"></strong></div>
     <div><span class="label">Единиц справа</span><strong id="right"></strong></div>
     <div class="signal"><span class="label">Разность с XOR</span><strong id="switched"></strong></div>
    </div>
    <label class="setting" for="gap">Разность числа единиц справа и слева L <output id="difference"></output></label>
    <input id="gap" type="range" min="0" max="510" step="2" value="204">
    <div class="chips">
     <button data-gap="40">Слабый сигнал</button><button data-gap="88">Порог · 88</button><button data-gap="204">Пример · 204</button><button data-gap="510">Почти без ошибок</button>
    </div>
    <div class="explain" id="advantage"></div>
   </div>
   <div class="card">
    <h3>Что останется после платы за замену</h3>
    <p class="caption" style="margin-top:5px">В столбцах показана разность баллов пары и оси за вычетом платы. Положительное число означает, что эта пара опережает ось.</p>
    <div class="caseTable">
     <span>Правило</span><span>Плата</span><span>На выборке</span><span>По средним</span>
    </div>
    <div class="caseTable" id="exampleRows"></div>
    <p class="callout" id="lesson"></p>
   </div>
  </div>
  <details>
   <summary>Почему это систематический эффект при поиске по 512 полям</summary>
   <div class="proof">
    <div>
     <h3>Расчёт для фиксированных пар</h3>
     <p>Рассмотрим первый шаг при рабочей вероятности ½ для всех строк. Каждое второе поле выделяет только две строки. При минимуме 16 строк в потомке такой порог сам по себе недопустим. Основное поле A делит узел пополам. Обозначим N = 512 и c = (N/8)/(N/8 + 3).</p>
     <p>Балл A равен 2cL²/N. У выбранной пары с обратными метками разность L увеличивается на 2, а разбиение остаётся сбалансированным. Превышение равно 8c(L+1)/N. Оно строго больше угловой платы для всех целых L ≥ __THRESHOLD__.</p>
     <p>При подстановке истинных средних вместо меток балл такой диагонали равен баллу оси, умноженному на (1 − 2/N)². Этот множитель меньше единицы. Это расчёт градиентов по средним, а не наблюдавшаяся тестовая метрика.</p>
    </div>
    <div>
     <h3>Вероятность выбрать лишнее поле</h3>
     <p>Пусть все 1 024 ответа независимы с заданными выше вероятностями. Тогда L + N имеет биномиальное распределение с параметрами 1 024 и 0,7. Вероятность обратных меток в одной паре равна 0,09. Между разными парами эти события независимы.</p>
     <p>С вероятностью не менее 1 − P(L &lt; __THRESHOLD__) − 0,91⁵¹² выполняются оба достаточных условия. Разность велика, и хотя бы одна пара с обратными метками найдена. Сумма двух вычитаемых меньше 4 × 10⁻¹⁵. Зависимость условий между собой учтена оценкой через объединение.</p>
     <p>Тогда хотя бы одна диагональ выигрывает у A после угловой платы. Полный поиск может выбрать и другую пару. Пример опровергает универсальную защиту от ложных замен при наличии осевого сигнала. Из него нельзя вывести частоту потерь на реальных задачах.</p>
    </div>
   </div>
  </details>
 </section>
 <section id="results" class="major">
  <div class="eyebrow">Внешняя оценка · 11 методов</div>
  <h2>Качество, время и устойчивость объяснений</h2>
  <p class="lead">Выберите источник и показатель. Старые задачи, Jannis и перенос на два новых источника показаны отдельно.</p>
  <div class="card results">
   <div class="panelSelect" id="panels" role="group" aria-label="Задачи">
    <button data-panel="main">Основные 3</button><button data-panel="year">Year</button>
    <button data-panel="sgemm">SGEMM</button><button data-panel="cook">Cook</button>
    <span class="split"></span><button data-panel="jannis">Jannis</button><span class="split"></span>
    <button data-panel="transfer">Перенос 2</button><button data-panel="nino">El Niño</button>
    <button data-panel="video">Video</button>
   </div>
   <div class="readout">
    <div class="line"><h3 id="task"></h3><select id="sort" aria-label="Показатель для сравнения"></select></div>
    <p class="note" style="margin-top:5px" id="coverage"></p>
   </div>
   <div class="order headers"><span>Метод</span><span id="metric"></span><span>Δ к Angle</span><span>Log Loss</span><span>CPU, с</span><span>Поля 90 %</span><span>2 + 2</span><span>4 + 4</span><span>Фикс. 10 %</span></div>
   <div id="ranking" role="group" aria-label="Метод для подробного сравнения"></div>
   <p class="caption" id="legend" style="margin-top:9px"></p>
   <div id="comparison" class="summary" aria-live="polite"></div>
   <p class="explain" id="detail"></p>
  </div>
  <details>
   <summary>Как читать показатели и сравнивать методы</summary>
   <div class="proof">
    <div>
     <h3>Разрезы и бюджеты</h3>
     <p>Сначала усредняются разрезы внутри задачи, затем задачи с одинаковым весом. Ранги в таблице вычислены по выбранному показателю после такого усреднения. При равенстве показателей методы получают средний ранг. Для Log Loss, Brier и времени лучше меньшие значения. Для AUC и совпадений троек лучше большие.</p>
     <p>CPU — среднее время на один разрез с учётом всех проверочных проб и одного полного обучения. Секунды ранее использованных подгонок входят в стоимость. Время подготовки данных, прогноза и объяснений в эту величину не входит.</p>
     <p>Семь собственных вариантов выбирают по валидационной Log Loss среди трёх наборов глубины, темпа и L2. У residual один фиксированный набор E. Библиотеки на знакомых данных используют подбор 244, на новых данных получают по пять проб. Общее ограничение — 1 536 шагов. Время CPU не выравнивалось.</p>
    </div>
    <div>
     <h3>Объяснение логита</h3>
     <p>Для каждого разреза взяты одни и те же 32 объекта. Значения Шепли рассчитаны по деревьям и заданным опорам. «Поля 90 %» — средняя доля столбцов, достаточная для 90 % суммы абсолютных вкладов. Меньшая доля означает более концентрированное объяснение. Она не доказывает удобство для человека.</p>
     <p>«2 + 2» и «4 + 4» — размер пересечения ведущих троек, делённый на три. Сравниваются соответственно первые две опоры со следующими двумя или первые четыре с резервными четырьмя. В этих показателях знак не учитывается.</p>
     <p>«Фикс. 5 %» и «Фикс. 10 %» — доля объектов, на которых исходная тройка и знаки строго защищены при переносе до указанной массы на резерв с сохранением среднего логита. Вес каждой опоры ограничен четвертью. Проверка допускает разные изменения для разных объектов.</p>
    </div>
   </div>
  </details>
 </section>
 <footer><span>AngleBoost · Исследование 245</span><span>Геометрия и контрпример вычисляются локально. Таблица результатов встроена в страницу.</span></footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script id="core">__CORE__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const fmt=(x,k=3)=>(Math.abs(x)<.5*10**(-k)?0:x).toFixed(k).replace(".",",").replace("-","−");
const signed=(x,k=3)=>x!==0&&Math.abs(x)<.5*10**(-k)?(x<0?"−":"+")+Math.abs(x).toExponential(1).replace(".",","): (x>0?"+":"")+fmt(x,k);
const money=x=>fmt(x,3);
const pressed=(sel,key,value)=>document.querySelectorAll(sel).forEach(b=>b.setAttribute("aria-pressed",b.dataset[key]===String(value)));
const presets={same:[0,"xor"],near:[1,"xor"],tilt:[128,"xor"],right:[256,"xor"],corner:[256,"corner"]};
let kind="xor",g;
function diagram(){
 const {theta}=g, svg=$("arc"), w=svg.clientWidth,h=svg.clientHeight;
 const L=40,B=h-31,R=Math.min(w-L-45,B-23), a=L+R,b=B;
 const ux=L+R*Math.cos(theta), uy=B-R*Math.sin(theta);
 const A="#1e6386",F="#784397",muted="#53687b";
 const line=(u,v,U,V,col="#e1e7eb",z=1,dash="none",end="none")=>'<line x1="'+u+'" x2="'+U+'" y1="'+v+'" y2="'+V+
  '" stroke="'+col+'" stroke-width="'+z+'" stroke-dasharray="'+dash+'" marker-end="'+end+'"/>';
 const word=(x,y,s,c=muted,size=12,weight=450,where="start")=>'<text x="'+x+'" y="'+y+
  '" font-weight="'+weight+'" font-size="'+size+'" fill="'+c+'" text-anchor="'+where+'">'+s+'</text>';
 const bow=(radius,theta,color,fill="none",dash="none")=>'<path d="M'+(L+radius)+' '+B+' A '+radius+' '+radius+
  ' 0 0 0 '+(L+radius*Math.cos(theta))+' '+(B-radius*Math.sin(theta))+(fill==="none"?"":" L"+L+" "+B+" Z")+
  '" fill="'+fill+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
 const defs=[["ma",A],["mb",F]].map(([id,c])=>'<marker id="'+id+'" markerWidth="5" markerHeight="5" refX="4.3" refY="2.5" orient="auto"><path d="M0 0L5 2.5L0 5Z" fill="'+c+'"/></marker>').join("");
 let html='<defs>'+defs+'</defs>';
 html+=line(L,11,L,B,"#96aaba")+line(L,B,w-12,B,"#96aaba");
 html+=bow(R,Math.PI/2,"#a8b7c8","none","3 4");
 html+=word(14,B-R/2,"Поперёк A",muted,11,460,"middle").replace('<text ','<text transform="rotate(-90 14 '+(B-R/2)+')" ');
 html+=word(L+R/2,B+23,"Вдоль A",muted,11,460,"middle");
 html+=line(ux,uy,ux,B,"#aa8abf",1.3,"3 3");
 html+=line(L,uy,ux,uy,"#b8c2cd",1,"3 3");
 if(theta>.001) html+=bow(R*.45,theta,"#aac1cc","#e5eff5");
 html+=line(L,B,a,b,A,2.9,"none","url(#ma)");
 html+=line(L,B,ux,uy,F,2.9,theta<.03?"5 5":"none","url(#mb)");
 html+='<circle cx="'+L+'" cy="'+B+'" r="3" fill="#33485c"/>';
 html+=word(a+9,B+5,"A",A,13,650);
 html+=word(ux+7,uy-8,"B",F,13,650);
 if(theta>.45)html+=word(L+R*.53*Math.cos(theta/2),B-R*.53*Math.sin(theta/2)+4,"θ","#345665",15,650);
 html+=word(w-6,19,fmt(theta*180/Math.PI,2)+"°",F,19,600,"end");
 if(w>=265){
   html+=word(w-6,46,"A · порог",A,12,580,"end")+word(w-6,65,"B · пара",F,12,580,"end");
 }
 svg.setAttribute("viewBox","0 0 "+w+" "+h);
 svg.innerHTML=html;
}
function update(){
 const m=+$("marks").value,lambda=+$("reg").value,d=+$("width").value;
 g=geometry(m,lambda,d,kind);
 $("m").textContent=m+" из 512";$("lambda").textContent=fmt(lambda,2);$("fields").textContent=d;
 pressed("[data-kind]","kind",kind);
 const active=Object.entries(presets).find(([,x])=>x[0]===m&&x[1]===kind);
 pressed("[data-preset]","preset",active?active[0]:"");
 for(let i=0;i<4;i++){
   const a=i>>1,c=i%2,n=c?m:512-m,b=kind==="xor"?a^c:a*(1-c);
   const target=$("cell"+i);
   target.className="cell"+(b?" one":"")+(a!==b&&n?" changed":"")+(!n?" empty":"");
   target.innerHTML="<b>"+n+"</b><span>"+(a===b?(b?"Справа":"Слева"):(b?"Слева → вправо":"Справа → влево"))+"</span>";
 }
 $("moved").innerHTML=g.changed+' <i>из 1 024 · '+fmt(g.changed*100/1024,2)+' %</i>';
 $("rule").textContent=(kind==="xor"?"XOR меняет ветвь у всех отмеченных строк.":"Справа остаются только строки с A = 1 и C = 0.")+
  (m?" Перевод показан пунктирной рамкой.":" При C = 0 совпадение служит предельным примером.");
 $("theta").textContent=fmt(g.theta*180/Math.PI,2)+"°";
 $("rho").textContent=fmt(g.cos,4);$("sine").textContent=fmt(Math.sqrt(g.sin2),4);
 const labels={angle:"Angle · угловая",residual:"Residual · по остатку",flat:"Flat · полная",open:"Open · без платы"};
 $("fees").innerHTML=Object.entries(g.charges).map(([k,v])=>'<div class="price '+(k==="angle"?"focus":k)+'"><div class="line"><span>'+
   labels[k]+'</span><b>'+money(v*g.tau)+'</b></div><div class="track"><i style="width:'+100*v+'%"></i></div></div>').join("");
 $("feeNote").innerHTML=m===0?"<strong>Разбиения совпадают.</strong> Угловой и остаточный множители равны нулю. Поиск пропустил бы постоянное второе условие.":
  '<strong>Угловая плата — '+fmt(100*g.angle,2)+' % полной.</strong> '+
  (kind==="xor"?"Ветви равны по массе. Множитель для Angle равен c sin θ, для Residual равен c = "+fmt(g.a,4)+".":"Массы правых ветвей различаются. Угол и оба коэффициента сжатия влияют на цену.");
 $("details").textContent="Для этого узла Vₐ = "+fmt(g.v)+", Vᵦ = "+fmt(g.w)+", a = "+fmt(g.a,4)+
   ", b = "+fmt(g.b,4)+", α = "+fmt(g.angle,4)+", τ = "+fmt(g.tau,4)+".";
 diagram();
}
document.querySelectorAll("[data-kind]").forEach(b=>b.onclick=()=>{kind=b.dataset.kind;update()});
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{
 const preset=presets[b.dataset.preset];
 $("marks").value=preset[0];kind=preset[1];update();
});
for(const id of ["marks","reg","width"])$(id).oninput=update;
window.addEventListener("resize",diagram);
function counter(){
 const l=+$("gap").value, x=example(l);
 $("difference").textContent=l;
 $("left").textContent=(512-l)/2+" / 512"; $("right").textContent=(512+l)/2+" / 512";
 $("switched").textContent=(l+2)+"";
 pressed("[data-gap]","gap",l);
 $("advantage").innerHTML="Балл порога <strong>"+money(x.A)+"</strong>, балл XOR <strong>"+money(x.B)+
   "</strong>. До платы за пару преимущество XOR равно <strong>"+signed(x.benefit)+"</strong>.";
 const items=[["Angle",x.angle],["Residual",x.residual],["Flat",x.flat],["Open",0]];
 $("exampleRows").innerHTML=items.map(([name,price])=>[name,money(price),signed(x.benefit-price),signed(x.population-price)]
   .map((v,i)=>'<span class="'+(name==="Angle"?"pick ":"")+(i<2?"":(i===2?x.benefit:x.population)>price?"good":"bad")+'">'+v+'</span>').join("")).join("");
 $("lesson").innerHTML="<strong>"+(x.benefit>x.angle?"Угловая плата пропускает ложную замену.":"Угловая плата удерживает ось в этом сравнении.")+
  "</strong> При истинных средних ответах выигрыш XOR до платы равен "+signed(x.population)+". Преимущество пары на выборке вызвано случайными метками.";
}
$("gap").oninput=counter;
document.querySelectorAll("[data-gap]").forEach(b=>b.onclick=()=>{$("gap").value=b.dataset.gap;counter()});
const rows=JSON.parse($("data").textContent);
const names={angle:"Angle",flat:"Flat",open:"Open",jump:"Jump",residual:"Residual",canopy:"Canopy",free:"Free",axis:"Axis",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost"};
const modes={
 angle:"AngleBoost. Штраф за скачок между ветвями, плата за пару зависит от угла и сжатия.",
 flat:"Штраф за скачок тот же. Пара платит полную цену независимо от угла.",
 jump:"Штраф за скачок, разрешены только обычные пороги.",
 open:"Штраф за скачок, пара допускается без платы.",
 residual:"Диагностический вариант со штрафом за скачок и платой по остатку. Проверена одна настройка E.",
 canopy:"CanopyBoost. Регуляризация значений листьев и полная цена за пару.",
 axis:"Регуляризация значений листьев, разрешены только обычные пороги.",
 free:"Регуляризация значений листьев. Пара допускается без платы."
};
const reports={
 main:["Три основные задачи","Равные веса Year, SGEMM и Cook. Внутри каждого источника усреднены два подбора на одном внешнем тесте."],
 year:["Year · Датировка записи","Год выпуска от 2000 включительно по характеристикам тембра. Два подбора на общем тесте UCI."],
 sgemm:["SGEMM · Скорость ядра","Медианное время четырёх замеров не выше 100 мс на одной машине. Два подбора на общем тесте."],
 cook:["Cook · Данные реестра","Отметка о наличии гаража. В едином тесте двух подборов 55 отложенных районов."],
 jannis:["Jannis · Отдельная проверка","Среднее по десяти тестовым блокам. Обучающие выборки перекрываются. Задача не входит в два групповых средних."],
 transfer:["Перенос на два новых источника","El Niño и Video имеют одинаковый вес. У каждого один разрез. Сводка описывает эти две задачи."],
 nino:["El Niño · Направление ветра","По одновременным измерениям определяем, направлена ли зональная компонента ветра на восток. Тест с 1997 года, временной разрыв 31 день."],
 video:["Video · Категория ролика","Категория Music по метаданным кодирования. Одинаковые ID и профили объединены в группы. Один ролик может иметь несколько представлений."]
};
const metrics={
 logloss:["Log Loss","Log Loss",1,"Меньшая логарифмическая потеря лучше."],
 auc:["AUC","AUC",-1,"Большая площадь под ROC-кривой лучше."],
 brier:["Brier","Brier",1,"Меньшая средняя квадратичная ошибка вероятности лучше."],
 cpu:["CPU, с","Время CPU, с",1,"Меньше времени на подбор и повторное обучение за один разрез."],
 size:["Поля 90 %","Доля полей для 90 % массы",1,"Меньшая доля полей означает более концентрированные вклады."],
 half:["2 + 2","Совпадение троек · 2 + 2",-1,"Больше совпадений троек на двух парах опор."],
 reserve:["4 + 4","Совпадение троек · 4 + 4",-1,"Больше совпадений при полной замене четырёх опор."],
 fixed_05:["Фикс. 5 %","Сохранение троек и знаков · 5 %",-1,"Большая доля объектов с гарантией при переносе до 5 % веса."],
 fixed_10:["Фикс. 10 %","Сохранение троек и знаков · 10 %",-1,"Большая доля объектов с гарантией при переносе до 10 % веса."]
};
const fraction=k=>!["cpu","logloss","auc","brier"].includes(k);
const display=(k,x)=>fraction(k)?fmt(100*x,2)+" %":fmt(x,k==="cpu"?2:6);
const delta=(k,x)=>fraction(k)?signed(100*x,2)+" п. п.":signed(x,k==="cpu"?2:6);
const color=(k,x)=>!x?"":metrics[k][2]*x<0?"good":"bad";
const rivals=["jump","flat","canopy","catboost","lightgbm","xgboost"];
let task="main",metric="logloss",chosen="catboost";
$("sort").innerHTML=Object.entries(metrics).map(([k,m])=>'<option value="'+k+'">'+m[1]+'</option>').join("");
function renderRows(){
 const [title,desc,dir,note]=metrics[metric],all=rows[task],base=all.angle;
 $("task").textContent=reports[task][0];
 $("coverage").textContent=reports[task][1];
 pressed("[data-panel]","panel",task);
 const secondary=["logloss","cpu","size","half","reserve","fixed_10","fixed_05"].filter(k=>k!==metric).slice(0,6);
 const headers=document.querySelectorAll(".headers span");
 headers[1].textContent=title+(dir===1?" ↓":" ↑");
 secondary.forEach((k,i)=>headers[i+3].textContent=metrics[k][0]);
 const models=Object.keys(all).sort((a,b)=>dir*(all[a][metric]-all[b][metric]));
 const span=Math.max(...models.map(m=>Math.abs(all[m][metric]-base[metric])));
 $("ranking").innerHTML=models.map(m=>{
   const value=all[m][metric], change=value-base[metric], extent=span?50*Math.abs(change)/span:0;
   const rank=1+models.filter(z=>dir*(all[z][metric]-value)<0).length+(models.filter(z=>all[z][metric]===value).length-1)/2;
   return '<button class="order '+(m==="angle"?"main":"")+'" data-method="'+m+'" aria-pressed="'+(m===chosen)+
     '"><span class="model"><i class="num" style="font-style:normal">'+String(rank).replace(".",",")+'</i>'+names[m]+
     '</span><span class="primary">'+display(metric,value)+'</span><span class="delta '+color(metric,change)+'">'+
     (m==="angle"?"База":delta(metric,change))+'<span class="track"><i style="left:'+(change<0?50-extent:50)+
     '%;width:'+extent+'%"></i></span></span>'+secondary.map(k=>'<span>'+display(k,all[m][k])+'</span>').join("")+'</button>';
 }).join("");
 $("legend").textContent="Δ = метод в строке минус Angle. "+note+" Разности рассчитаны до округления. Выберите строку для подробностей.";
 detail();
}
function detail(){
 const a=rows[task].angle, b=rows[task][chosen], versus=chosen!=="angle";
 pressed("[data-method]","method",chosen);
 const groups=[
   ["Внешний тест","logloss","auc","brier"],
   ["CPU и вклады","cpu","size","half"],
   ["Устойчивость","fixed_10","fixed_05","reserve"]
 ];
 $("comparison").innerHTML=groups.map(([group,k,l,r])=>{
   const value=j=>metrics[j][0]+" "+display(j,b[j]);
   return '<div class="cell"><span class="label">'+names[chosen]+' · '+group+'</span><b>'+value(k)+'</b>'+
     '<span class="caption">'+value(l)+' · '+value(r)+'</span></div>';
 }).join("");
 const compare=versus?" Разность Log Loss относительно Angle "+delta("logloss",b.logloss-a.logloss)+".":" Это основной метод опыта.";
 const extra=task==="main"&&rivals.includes(chosen);
 let mandate="";
 if(extra){
   const wins=["year","sgemm","cook"].filter(t=>rows[t].angle.logloss-rows[t][chosen].logloss < -1e-12).length;
   const yes=a.logloss-b.logloss < -1e-12&&wins>=2;
   mandate=" У Angle меньше Log Loss на "+wins+" из 3 задач. Критерий меньшей средней потери и хотя бы двух побед "+
           (yes?"выполнен":"не выполнен")+" (допуск 10⁻¹²).";
 }
 $("detail").textContent=(modes[chosen]||names[chosen]+". Подбор библиотеки по фиксированному набору проб.")+compare+mandate;
}
document.querySelectorAll("[data-panel]").forEach(b=>b.onclick=()=>{task=b.dataset.panel;renderRows()});
$("ranking").onclick=e=>{const b=e.target.closest("[data-method]");if(b){chosen=b.dataset.method;detail()}};
$("sort").onchange=e=>{metric=e.target.value;renderRows()};
update();counter();renderRows();
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Create the page only if absent")
    mode.add_argument("--check", action="store_true", help="Check the existing page against the summary")
    args = parser.parse_args()
    page = render()
    if args.build:
        with OUTPUT.open("xb") as file:
            file.write(page)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != page:
        raise SystemExit("Missing or changed Angles.html")
    print("Built" if args.build else "Verified", OUTPUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
