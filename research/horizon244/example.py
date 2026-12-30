"""Exact two-field example of a change in ordering under a fixed mean logit."""
import argparse
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/244/Radius.html"
BASE = (0, 0, -1, 2)
GAPS = (1, 1, -3, -3)
X = (5, 5)
INITIAL = (F(1, 2), F(1, 2), F(0), F(0))


def _anchors():
    # For f = x1 + x2 the two orders give identical increments.
    ans = []
    for b, h in zip(BASE, GAPS):
        phi = (F(sum(X) - b + h, 2), F(sum(X) - b - h, 2))
        z = tuple(x - effect for x, effect in zip(X, phi))
        if sum(z) != b or phi[0] - phi[1] != h:
            raise ValueError("Invalid reference")
        ans.append((z, phi))
    return ans


def _state(anchors, percent, even):
    t = F(percent, 100)
    first = (1 - t) / 2 if even else min(F(1, 2), 1 - t)
    q = (first, 1 - t - first, 2*t/3, t/3)
    phi = [sum(w * a[j] for w, (_, a) in zip(q, anchors)) for j in (0, 1)]
    gap = phi[0] - phi[1]
    interior = sum(0 < w < F(1, 2) for w in q)
    if not (sum(q) == 1 and min(q) >= 0 and max(q) <= F(1, 2)
            and sum(w * b for w, b in zip(q, BASE)) == 0
            and sum(abs(w - w0) for w, w0 in zip(q, INITIAL)) / 2 == t
            and sum(phi) == sum(X) and gap == 1 - 4*t
            and (gap == 0) == (percent == 25)
            and (gap != 0 or interior == 3 + int(even))):
        raise ValueError("Invalid witness")
    # Integer ticks are exact on the displayed 1% grid.
    if any((w*600).denominator != 1 for w in q):
        raise ValueError("Off grid")
    return dict(q=[int(w*600) for w in q], weights=list(map(str, q)), interior=interior,
                phi=[float(p) for p in phi], gap=float(gap))


def _example():
    anchors = _anchors()
    pairs = [[i+1, j+1, float(F(BASE[i]+BASE[j], 2))] for i, j in combinations(range(4), 2)]
    if [p[:2] for p in pairs if p[2] == 0] != [[1, 2]]:
        raise ValueError("Unexpected second hard background")
    return dict(points=[dict(z=list(map(float, z)), b=sum(z).numerator,
                             phi=list(map(float, a)), h=(a[0]-a[1]).numerator)
                        for z, a in anchors],
                pairs=pairs, states=[[_state(anchors, i, even) for i in range(76)]
                                     for even in (False, True)])


def render() -> bytes:
    data = json.dumps(_example(), separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__DATA__", data).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Когда меняется главное поле? · Устойчивость вкладов Шепли</title>
<style>
:root{--ink:#172838;--muted:#526574;--line:#dce3e6;--teal:#007264;--rust:#bb4b26;--accent:#4e4e9e;--pale:#eeeffc;--navy:#152f41;--donor:#68869b}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f4f6f7;font:14px/1.45 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:var(--navy);color:#fff}
main,header>div{max-width:1220px;padding:0 clamp(16px,3vw,34px);margin:auto}
header>div,.brand,.intro,.row,.pill,.read,.caption,.control,.modes,.calculation,.hard,.chartTitles,.legend,.foot{display:flex;align-items:center;gap:12px}
header>div,.intro,.row,.read,.caption,.hard,.chartTitles,.foot{justify-content:space-between}
header>div{height:51px}
.brand{font-size:15px;letter-spacing:-.01em;font-weight:630;gap:9px}
.brand span{border-left:1px solid #7590a2;padding-left:12px;margin-left:4px;font-size:13px;font-weight:400;color:#d9e7ef}
header .right{font-size:12px;letter-spacing:.04em;color:#e3edf4}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,2.7vw,37px);letter-spacing:-.04em;font-weight:640;line-height:1.13}
h2{font-size:19px;letter-spacing:-.025em;font-weight:650}
h3{font-size:15px;font-weight:640}
button,summary,input{cursor:pointer;font:inherit;color:inherit}
button{border:none;background:none;padding:0}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #5b7abc;outline-offset:3px}
.intro{margin:22px 0 17px}
.intro p{color:var(--muted);margin-top:7px;max-width:700px}
.formula,em{font-family:Georgia,"Times New Roman",serif}
.formula{font-size:20px;letter-spacing:0;font-style:italic;white-space:nowrap}
.formula sub{font-size:.7em}
.chip{background:#e2ecee;color:#254957;border-radius:8px;white-space:nowrap;padding:9px 16px}
.chip .formula{font-size:19px}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;box-shadow:0 2px 6px #20384905}
.constants{display:grid;align-items:center;grid-template-columns:1fr 1fr 1fr 1.22fr;overflow:hidden}
.fact{padding:12px 20px;display:grid;gap:2px;position:relative}
.fact:last-child{background:#edf0fa;color:#383b80}
.fact:nth-child(-n+2):after{position:absolute;content:"";height:54%;right:0;top:23%;border-right:1px solid var(--line)}
.label{font-size:12px;color:var(--muted)}
.fact:last-child .label{color:#4d5187}
.fact b{font-size:21px;line-height:1.25;font-weight:620;letter-spacing:-.025em}
.fact i{font-size:13px;font-weight:450;font-style:normal;letter-spacing:0}
.grid{display:grid;grid-template-columns:1.08fr 1fr;gap:14px;margin:14px 0}
.grid>.card,.hard{padding:17px 20px;min-width:0}
.live{border-radius:7px;display:inline-flex;align-items:center;justify-content:center;min-height:28px;padding:4px 11px;font-size:13px;font-weight:610;background:var(--pale);color:var(--accent)}
.live.a{background:#e0f3ed;color:var(--teal)}.live.b{background:#fbece3;color:#a24220}
.a{color:var(--teal)}.b{color:var(--rust)}
.read{display:grid;grid-template-columns:1fr 1fr 1fr;margin:12px 0 5px}
.read>div{display:grid;gap:2px}
.read>div:last-child{justify-items:end}
.read b{font-weight:620;font-size:28px;line-height:1.18;letter-spacing:-.025em}
.legend{gap:7px;font-size:13px;font-weight:560}
.legend:before{content:"";width:9px;height:9px;background:currentColor;border-radius:50%}
.legend.b:before{border-radius:1px;transform:rotate(45deg);width:8px;height:8px}
#plot{display:block;width:100%;height:174px;touch-action:pan-y;cursor:crosshair;user-select:none}
.control{justify-content:space-between;margin-top:8px;gap:5px}
.control button{font-size:12.5px;border:1px solid var(--line);font-weight:560;padding:5px 10px;border-radius:7px;background:#fff;color:#3b4e60}
.control button:hover,.modes button:hover{background:#f2f4fb}
.control button[aria-pressed=true],.modes button[aria-pressed=true]{color:var(--accent);border-color:#dbe0f2;background:var(--pale)}
.control .reset{border-color:transparent;font-size:12px;color:var(--muted);padding:4px}
#amount{font-weight:670;color:var(--accent);font-size:17px}
.slider{margin:2px 0;background:#f6f7fa;border-radius:9px;padding:7px 12px 10px}
.slider label{font-size:13px;font-weight:570}
#share{width:calc(100% - 9px);display:block;cursor:pointer;margin:4px 0 0 9px;height:18px;appearance:none;background:transparent;accent-color:var(--accent)}
#share::-webkit-slider-runnable-track{height:6px;border-radius:8px;background:linear-gradient(to right,#526297 var(--pct),#dce2e9 var(--pct))}
#share::-webkit-slider-thumb{appearance:none;display:block;width:18px;height:18px;margin-top:-6px;background:#fff;border-radius:50%;border:5px solid var(--accent);box-shadow:0 1px 3px #3448613b}
#share::-moz-range-track{height:6px;border-radius:8px;background:#dce2e9}
#share::-moz-range-thumb{width:9px;height:9px;background:#fff;border-radius:50%;border:5px solid var(--accent)}
#share::-moz-range-progress{height:6px;background:#526297}
#status{font-size:13px;line-height:1.45;margin-top:10px;color:var(--muted)}
#status strong{color:var(--ink);font-weight:600}
.gapEq{margin-top:11px;padding-top:9px;border-top:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
.gapEq .formula{font-size:17px}
.gapEq #balance{font-size:13px;color:var(--muted)}
.small{color:var(--muted);font-size:13px}
.row{flex-wrap:wrap;gap:6px}
.weights .row:first-child{min-height:28px}
.weights>p{margin-top:8px}
.modes{gap:1px;border-radius:7px;border:1px solid var(--line);padding:3px}
.modes button{min-height:26px;font-size:12px;font-weight:560;padding:3px 9px;border-radius:5px;white-space:nowrap}
.weight{display:grid;grid-template-columns:1.22fr .9fr .45fr .42fr 2fr .65fr;gap:12px;align-items:center;text-align:right;font-size:13px;min-height:42px}
.weight>:first-child{text-align:left}
.weight.header{font-size:11.5px;color:var(--muted);min-height:29px}
.weight.header>span:nth-child(5){text-align:center;white-space:nowrap}
.weight:not(.header){border-top:1px solid #e6eaed}
.weight .id{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--muted);white-space:nowrap}
.id i{display:grid;place-items:center;min-width:22px;height:22px;font-size:12px;font-style:normal;font-weight:600;border-radius:6px;background:#e8eff3;color:#3c6078}
.reserve .id i{color:var(--accent);background:var(--pale)}
.weight .z{white-space:nowrap;font-size:12px;color:var(--muted)}
.bar{height:12px;border-radius:4px;position:relative;background:#eff2f5;overflow:hidden}
.bar i{display:block;height:100%;border-radius:4px;background:var(--donor)}
.reserve .bar i{background:#6464b1}
.weight b{font-size:14px;font-weight:620;white-space:nowrap}
.reserve b{color:var(--accent)}
.weights .caption{margin:6px 0 12px;flex-wrap:wrap;font-size:12px;color:var(--muted);gap:5px}
.weights .caption b{font-weight:620;color:var(--ink)}
.calibration{border-radius:10px;padding:12px 14px;background:#f2f6f7}
.calibration b{font-weight:610}
.calibration .formula{font-size:18px}
.calibration p{font-size:12.5px;line-height:1.5;color:var(--muted);margin-top:4px}
.calculation{justify-content:space-between;font-size:14px;gap:4px;flex-wrap:wrap}
.calculation span:last-child{font-weight:620;color:var(--accent);white-space:nowrap}
.exact{font-size:12.5px;color:var(--muted)}
.hard{gap:20px}
.hard>div:first-child{flex:1}
.hard .small{margin-top:4px}
#pairs{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}
.pair{border-radius:9px;background:#f3f5f7;min-width:59px;text-align:center;padding:6px 8px;display:grid;gap:3px;font-size:12px;color:var(--muted)}
.pair b{font-size:16px;color:var(--ink);font-weight:610}
.pair.active{background:#e2f1ef;color:#006554}
.pair.active b{color:#006554}
details{margin:15px 3px 0;border-top:1px solid #d5dfe6}
summary{list-style:none;padding:11px 1px 6px;font-size:14px;font-weight:600;cursor:pointer}
summary:after{float:right;content:"+";font-size:20px;line-height:1;color:#455f76}
summary::-webkit-details-marker{display:none}
details[open] summary:after{content:"−"}
.proof{display:grid;grid-template-columns:1fr 1fr;gap:24px;padding-top:5px}
.proof h3{margin-bottom:5px}
.proof p{color:#465a6a;margin:5px 0}
.proof .formula{display:block;font-size:18px}
.foot{font-size:12px;color:var(--muted);padding:11px 0 21px}
@media(min-width:1000px) and (max-height:830px){
 header>div{height:44px}.intro{margin:14px 0}.intro p{margin-top:5px}.grid{margin:12px 0}
 .grid>.card,.hard{padding:14px 18px}.fact{padding:9px 18px}.weight{min-height:38px}
 #plot{height:150px}.read{margin-top:9px}.weights .caption{margin-bottom:9px}
}
@media(max-width:1090px){
 .grid{grid-template-columns:1fr 1.03fr;gap:12px}.grid>.card,.hard{padding:14px}
 .weight{gap:7px}.fact{padding:12px 14px}.control button{font-size:12px;padding:5px 8px}
 .control .reset{font-size:11.5px}.weight .z{font-size:11.5px}h2{font-size:18px}
 .modes button{font-size:11.5px;padding:3px 6px}
 .hard{gap:12px}.pair{min-width:52px}
}
@media(max-width:920px){
 .grid{grid-template-columns:1fr;gap:12px}.grid>.card,.hard{padding:17px 20px}
 main,header>div{max-width:760px}.chip{display:none}.weight{gap:12px}
 .intro{margin:17px 0 14px}.fact{padding:11px 12px}.fact b{font-size:19px}
 .hard{flex-direction:column;align-items:stretch}.proof{grid-template-columns:1fr;gap:10px}
 .weight .z{font-size:13px}.control button{padding:5px 12px;font-size:13px}
}
@media(max-width:625px){
 header>div{height:47px}header .right{font-size:11px;letter-spacing:0}.brand{font-size:14px}.brand span{display:none}
 .intro p{font-size:13px}.constants{grid-template-columns:1fr 1fr}.fact{gap:3px;padding:9px 13px}
 .fact:nth-child(-n+2){border-bottom:1px solid var(--line)}.fact:nth-child(2):after{display:none}
 .grid>.card,.hard{padding:14px}.control{gap:5px;flex-wrap:wrap}
 .weight{gap:7px;grid-template-columns:1.04fr 1fr .4fr .4fr 1.2fr .66fr}
 .weight .z,.weight .id{font-size:11.5px}.weight .id{gap:5px}.weight b{font-size:13px}
 .read b{font-size:24px}.read{gap:8px}.live{font-size:12px}
 .control button{padding:5px 8px;font-size:12px}.foot{flex-wrap:wrap;gap:4px}
 #pairs{grid-template-columns:repeat(3,1fr)}.calibration{padding:11px 12px}
 .label{font-size:11.5px}
}
@media(max-width:460px){
 .control{display:grid;grid-template-columns:1fr 1fr}
 .control button{min-height:31px}
}
@media(max-width:420px){
 main,header>div{padding-left:11px;padding-right:11px}.intro{margin:14px 0 12px}
 .grid>.card,.hard{padding:12px}.weight{gap:6px;grid-template-columns:.94fr 1fr .42fr .42fr 1fr minmax(46px,.8fr)}
 .grid{margin:11px 0}.id i{min-width:18px;height:20px}.weight .z,.weight .id{font-size:11px}.weight .id{gap:3px}
 .weight.header{font-size:11px}.weight .bar{height:10px}.weight b{font-size:12px}
 .weight{font-size:12px}.control button{padding:5px 6px;font-size:11.5px}
 .small{font-size:12.5px}#status{font-size:12.5px}.read b{font-size:22px}
 .legend{font-size:12px}h2{font-size:17px}.proof{font-size:13px}
}
@media(max-width:365px){
 .grid>.card,.hard{padding:11px 9px}.weight{gap:4px}.id i{min-width:16px}
 .label{font-size:11px}.legend{gap:4px}.weight.header>span:nth-child(5){font-size:10px}
 .control .reset{grid-column:span 2}.calibration{padding:8px}.fact{padding:9px}.live{padding:3px 7px}
}
@media print{body{background:white}header{background:white;color:var(--ink)}*{print-color-adjust:exact}.card{break-inside:avoid}}
</style>
</head>
<body>
<header><div>
 <div class="brand"><svg width="26" height="24" viewBox="0 0 26 24" aria-hidden="true"><path d="M2 5L24 17" stroke="#76e1cc" stroke-width="2.7"/><path d="M2 17L24 5" stroke="#fba181" stroke-width="2.7"/><circle cx="13" cy="11" r="3" fill="white"/></svg>CanopyBoost <span>Исследование 244</span></div>
 <span class="right">Искусственный пример</span>
</div></header>
<main>
 <section class="intro">
  <div><h1>Когда меняется главное поле?</h1>
   <p>Меняйте веса опор для вкладов Шепли. Прогноз объекта и средний логит фона остаются прежними.</p></div>
  <div class="chip"><span class="formula">f(x) = x₁ + x₂</span></div>
 </section>
 <div class="card constants">
  <div class="fact"><span class="label">Объект x</span><b>(5, 5)</b></div>
  <div class="fact"><span class="label">Логит объекта</span><b>10 <i>= 5 + 5</i></b></div>
  <div class="fact"><span class="label">Средний логит фона</span><b>0 <i>фиксирован</i></b></div>
  <div class="fact"><span class="label">Радиус до ничьей</span><b>25 % <i>веса</i></b></div>
 </div>
 <div class="grid">
  <section class="card">
   <div class="row"><h2>Вклады в логит</h2><span id="leader" class="live" role="status"></span></div>
   <div class="read">
    <div class="a"><span class="legend">Поле x₁</span><b id="v1"></b></div>
    <div class="b"><span class="legend b">Поле x₂</span><b id="v2"></b></div>
    <div><span class="label">Разность φ₁ − φ₂</span><b id="gap"></b></div>
   </div>
   <svg id="plot" role="img" aria-label="Вклад первого поля убывает с 5,5 до 4, второго растёт с 4,5 до 6. Они равны 5 при весе резерва 25 процентов."></svg>
   <div class="slider">
    <div class="row"><label for="share">Доля веса на резервных опорах t</label><output id="amount" for="share"></output></div>
    <input id="share" type="range" min="0" max="75" step="1" value="0">
   </div>
   <div class="control" role="group" aria-label="Примеры распределения веса">
    <button data-t="0">Старт · 0 %</button>
    <button data-t="25">Ничья · 25 %</button>
    <button data-t="50">После · 50 %</button>
    <button data-t="75">Предел · 75 %</button>
   </div>
   <div class="gapEq"><span class="formula">φ₁ − φ₂ = 1 − 4t</span><span id="balance"></span></div>
   <p id="status"></p>
  </section>
  <section class="card weights">
   <div class="row"><h2>Четыре опоры</h2>
    <div class="modes" role="group" aria-label="Как уменьшать веса исходных опор">
     <button data-mode="0">Сначала № 2</button><button data-mode="1">Поровну</button>
    </div>
   </div>
   <p class="small">Снимайте вес с исходных строк 1 и 2. Чтобы сохранить средний логит, резерв получает его в отношении 2 к 1.</p>
   <div class="weight header"><span>Строка</span><span>Точка z</span><span title="Логит опоры">b</span><span title="Разность вкладов при одной опоре">h</span><span>Шкала 0–½</span><span>Вес q</span></div>
   <div id="rows"></div>
   <div class="caption"><span>Сумма весов <b>1</b></span><span>Строго между 0 и ½ <b id="inside"></b></span></div>
   <div class="calibration">
    <div class="calculation"><span class="formula">−q₃ + 2q₄ = 0</span><span id="check"></span></div>
    <p>У первых двух строк логит b равен нулю. Логит третьей равен −1, четвёртой равен 2. Поэтому q₃ = 2t/3 и q₄ = t/3. При t = 75 % вес третьей опоры достигает предела ½.</p>
   </div>
   <p class="exact">Строки 1 и 2 совпадают по координатам. Лимит веса действует отдельно для каждой строки. Способ снятия веса не влияет на вклады.</p>
  </section>
 </div>
 <section class="card hard">
  <div><h2>Если выбирать две строки целиком</h2>
   <p class="small">У каждой выбранной строки вес ½. Из шести возможных пар только исходная даёт средний логит 0. Такой перебор пропускает ничью при частичном переносе веса.</p></div>
  <div id="pairs" role="list" aria-label="Средний логит для шести пар опор"></div>
 </section>
 <details>
  <summary>Откуда берутся вклады и точный радиус ¼</summary>
  <div class="proof">
   <div><h3>Одна опора и смесь опор</h3>
    <p>Модель даёт логит f(x) = x₁ + x₂. Для опоры z добавление поля j всегда меняет логит на 5 − zⱼ, в любом порядке. Это его вклад Шепли. Столбец b показывает сумму координат опоры, а h — разность вкладов полей.</p>
    <p class="formula">φ₁(z) = (10 − b + h) / 2</p>
    <p class="formula">φ₂(z) = (10 − b − h) / 2</p>
    <p>В смесь каждый вклад входит с весом своей строки. Средний логит на опорах равен нулю, поэтому сумма вкладов равна 10. У исходных строк h = 1, у резервных h = −3. В итоге</p>
    <p class="formula">φ₁ − φ₂ = (1 − t) − 3t = 1 − 4t.</p>
   </div>
   <div><h3>Почему смена лидера возможна</h3>
    <p>От исходных весов (½, ½, 0, 0) можно только снять суммарный вес t с первых двух строк и добавить его последним двум. Половина суммы абсолютных изменений весов, то есть расстояние полной вариации, равна t.</p>
    <p>Оба вклада положительны. При t &lt; ¼ первое поле больше по модулю. При t = ¼ оба вклада равны 5. При любом допустимом t &gt; ¼ строго лидирует второе поле. Здесь сравнение точное, без численного допуска.</p>
    <p>В точке ничьей q₃ = ⅙, q₄ = 1/12 и q₁ + q₂ = ¾. Два первых веса не могут оба лежать на границе 0 или ½. Поэтому хотя бы три веса строго внутри интервала. Подходящий пример — (½, ¼, ⅙, 1/12).</p>
   </div>
  </div>
 </details>
 <footer class="foot"><span>Иллюстрация на двух полях с четырьмя строками фона. Здесь нет измерений на обученных моделях.</span><button id="reset">↺ Начать заново</button></footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {points,pairs,states}=JSON.parse($("data").textContent);
const fmt=(x,fixed=false)=>(fixed?x.toFixed(2):String(x)).replace(".",",").replace("-","−");
const signed=(x,fixed=false)=>(x>0?"+":"")+fmt(x,fixed);
const point=z=>"("+z.map(n=>fmt(n)).join("; ")+")";
let mode=0, step=0;
$("rows").innerHTML=points.map(({z,b,h},i)=>
  '<div class="weight '+(i>1?'reserve':'')+'">'+
  '<span class="id"><i>'+(i+1)+'</i>'+(i>1?'Резерв':'Фон')+'</span>'+
  '<span class="z">'+point(z)+'</span><span>'+fmt(b)+'</span><span>'+signed(h)+'</span>'+
  '<span class="bar"><i id="bar'+i+'"></i></span><b id="q'+i+'"></b></div>').join("");
$("pairs").innerHTML=pairs.map(([i,j,b])=>
  '<div class="pair'+(b===0?' active':'')+'" role="listitem"><span>'+i+' и '+j+'</span><b>'+signed(b)+'</b></div>').join("");
function chart(){
 const svg=$("plot"), width=svg.clientWidth, height=svg.clientHeight;
 const top=14,bottom=height-29,left=30,right=width-21;
 const x=t=>left+(right-left)*t/75, y=v=>top+(6-v)*(bottom-top)/2;
 const text=(x,y,s,c="#566877",a="middle")=>'<text x="'+x+'" y="'+y+
   '" text-anchor="'+a+'" fill="'+c+'" font-size="11.5">'+s+'</text>';
 const line=(u,v,U,V,c="#dee5e9",w=1,dash="none")=>'<line x1="'+u+'" x2="'+U+'" y1="'+v+'" y2="'+V+
   '" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
 const teal="#007264",rust="#bb4b26",purple="#4e4e9e";
 let html='';
 for(let v=4;v<=6;v+=.5){
   html+=line(left,y(v),right,y(v))+text(left-8,y(v)+4,fmt(v),"#566877","end");
 }
 for(let t=0;t<=75;t+=25){
   html+=text(x(t),bottom+19,t+" %",t===25?purple:"#566877");
 }
 html+=line(x(25),top-4,x(25),bottom+3,purple,1.3,"3 4");
 html+=line(x(0),y(5.5),x(75),y(4),teal,2.7)+line(x(0),y(4.5),x(75),y(6),rust,2.7);
 html+='<circle cx="'+x(25)+'" cy="'+y(5)+'" r="4.3" stroke="'+purple+'" stroke-width="2" fill="white"/>';
 const [a,b]=states[mode][step].phi;
 const px=x(step);
 html+=line(px,top-5,px,bottom+3,"#24394d",1.3);
 if(step===25){
   html+='<circle cx="'+px+'" cy="'+y(5)+'" r="7" stroke="white" stroke-width="2" fill="'+purple+'"/>';
 }else{
   html+='<circle cx="'+px+'" cy="'+y(a)+'" r="5.6" stroke="white" stroke-width="1.8" fill="'+teal+'"/>';
   html+='<rect x="-4.8" y="-4.8" width="9.6" height="9.6" rx=".7" transform="translate('+px+' '+y(b)+') rotate(45)" fill="'+rust+'" stroke="white" stroke-width="1.8"/>';
 }
 svg.setAttribute("viewBox","0 0 "+width+" "+height);
 svg.innerHTML=html;
}
function display(t){
 step=t;
 const {q,weights,interior,phi,gap}=states[mode][step];
 $("share").value=step;
 $("share").style.setProperty("--pct",step*100/75+"%");
 $("share").setAttribute("aria-valuetext",step+" % веса на резервных опорах");
 $("amount").textContent=step+" %";
 $("v1").textContent=fmt(phi[0],true);
 $("v2").textContent=fmt(phi[1],true);
 $("gap").textContent=signed(gap,true);
 $("balance").textContent=fmt(phi[0],true)+" + "+fmt(phi[1],true)+" = 10";
 $("leader").className="live"+(gap>0?" a":gap<0?" b":"");
 $("leader").textContent=gap>0?"Лидирует x₁":gap<0?"Лидирует x₂":"Ничья";
 $("inside").textContent=interior+" из 4";
 q.forEach((v,i)=>{
   $("bar"+i).style.width=v/3+"%";
   $("q"+i).textContent=weights[i];
 });
 $("check").textContent=t?"−"+weights[2]+" + 2 × "+weights[3]+" = 0":"0 + 2 × 0 = 0";
 const title=gap>0?"До ничьей":gap<0?"После ничьей":"Точная граница";
 const meaning=gap>0?"Первое поле пока впереди. Перенос каждого процентного пункта сокращает его преимущество на 0,04.":
    gap<0?"Теперь второе поле важнее первого по модулю. Сумма вкладов по-прежнему равна 10.":
    "Оба поля дают по 5. Как ни распределить оставшиеся 75 %, хотя бы три веса будут строго между 0 и ½.";
 $("status").innerHTML="<strong>"+title+".</strong> "+meaning;
 document.querySelectorAll("[data-t]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.t)===t));
 document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.mode)===mode));
 chart();
}
$("share").addEventListener("input",e=>display(Number(e.target.value)));
document.querySelectorAll("[data-t]").forEach(b=>b.onclick=()=>display(Number(b.dataset.t)));
document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{mode=Number(b.dataset.mode);display(step)});
$("reset").onclick=()=>{mode=0;display(0)};
function move(e){
 const rect=$("plot").getBoundingClientRect();
 const v=(e.clientX-rect.left-30)/(rect.width-51);
 display(Math.max(0,Math.min(75,Math.round(v*75))));
}
$("plot").onpointerdown=e=>{$("plot").setPointerCapture(e.pointerId);move(e)};
$("plot").onpointermove=e=>{if($("plot").hasPointerCapture(e.pointerId))move(e)};
window.addEventListener("resize",chart);
display(0);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = render()
    if args.build:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(page)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != page:
        raise SystemExit("Missing or changed Radius.html")
    print("Built" if args.build else "Verified", OUTPUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
