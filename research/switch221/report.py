"""Offline view of every binary combination in the first silent fit of 222."""
from itertools import product
import json
from math import comb, exp, isclose, prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"results/221/demo.json"
OUTPUT = ROOT/"results/221/Switch.html"


def check_demo():
    data = json.loads(DATA.read_bytes())
    first = json.loads((ROOT/"results/222/runs.jsonl").read_bytes().splitlines()[0])
    def need(cond, message):
        if not cond:
            raise ValueError(message)
    need(data["pred"] == first["pred"] and data["seed"] == first["seed"] == 222011, "demo fit")
    need(data["weight"] == first["weight"] and data["index"] == first["index"], "demo weight")
    rule = first["info"]["refit"]
    cols = list(rule["columns"]) + [rule[k]["column"] for k in ("left","right")]
    need(data["columns"] == cols and sorted(cols[:4]) == sorted(data["truth"][:4])
         and cols[4:] == data["truth"][4:], "example fields")
    need(data["orientation"] == rule["orientation"] == 1 and
         data["direction"] == [rule[k]["direction"] for k in ("left","right")] == [1,1],
         "illustration assumes positive signs")
    need(len(data["thresholds"])==6 and all(-1<t<1 for t in data["thresholds"]), "cuts")
    rows = data["rows"]
    need(len(rows)==64 and len(data["tree"])==4, "incomplete example")
    def close(a,b):
        return isclose(a,b,abs_tol=1.e-12,rel_tol=0.)
    for m, r in enumerate(rows):
        sign = [1 if (m>>j)&1 else -1 for j in range(6)]
        a = prod(sign[:4]) > 0
        leaf = 2*int(a) + int(sign[4 if a else 5]>0)
        need(leaf==r["leaf"] and len(r["phi"])==6, "route")
        need(close(r["prob"], 1/(1+exp(-r["raw"]))), "probability")
        need(close(rows[0]["raw"]+sum(r["phi"]), r["raw"]), "local accuracy")
        for j in range(6):
            bit = 1<<j
            value = sum((rows[m&(s|bit)]["raw"]-rows[m&s]["raw"])/(6*comb(5,s.bit_count()))
                        for s in range(64) if not s&bit)
            need(close(r["phi"][j],value), "Shapley value")
    print("221 demo verified 64 routes, probabilities and 384 exact feature values.")


def build():
    data = json.dumps(json.loads(DATA.read_bytes()),separators=(",",":"),allow_nan=False)
    return PAGE.replace("@DATA@",data).encode()


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SwitchRouteBoost · Как дерево меняет правило</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e37;--muted:#52666e;--teal:#086756;--tint:#e1f4ec;--line:#d5dfde;--coral:#b44224;--paper:#f4f6f3}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.44 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,94%);margin:24px auto 40px}
header{display:flex;align-items:center;justify-content:space-between;font-size:13px;border-bottom:1px solid #bdcdca;padding-bottom:12px}
header strong{letter-spacing:.07em;color:var(--teal)}
h1,h2,p{margin:0}h1{font-size:clamp(29px,3.8vw,46px);line-height:1.13;letter-spacing:-.036em;margin:19px 0 9px}
h2{font-size:21px;letter-spacing:-.02em;line-height:1.25}
.lead{max-width:930px;color:var(--muted);font-size:17px}
.layout{display:grid;grid-template-columns:1.1fr 1fr;gap:18px;margin:22px 0 16px}
section{background:white;border:1px solid var(--line);border-radius:16px;padding:22px 24px}
.line{display:flex;justify-content:space-between;align-items:center;gap:8px}
.small,small,footer,summary{font-size:14px;color:var(--muted)}
button,summary{cursor:pointer}button{border:1px solid #b7c8c4;background:white;border-radius:8px;font:inherit;color:var(--ink);padding:6px 11px;min-height:36px}
button:focus-visible,summary:focus-visible{outline:3px solid #cf7827;outline-offset:3px}
button:hover{background:#edf5f2}
input{accent-color:var(--teal)}
.link{border:none;text-decoration:underline;text-underline-offset:3px;padding:3px;color:var(--teal);font-size:14px;font-weight:600}
#inputs{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:12px}
.field{display:flex;flex-direction:column;gap:6px;min-width:0}
.name{font-weight:600;font-size:16px}
.field small{font-size:13px}
.pair{display:flex;gap:2px}.pair button{flex:1;padding:5px 3px}
.pair button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
.root{padding:10px 12px;color:var(--teal);background:var(--tint);border-radius:9px;text-align:center;margin-top:15px;font-weight:600}
.branch{height:30px;width:50%;display:block;margin:auto;overflow:visible}
#experts{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.expert{border:1px solid var(--line);border-radius:11px;padding:11px 15px}
.expert.on{border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal);background:#f5fcf9}
.expert .pair{margin:3px 0}
.active{color:var(--teal);font-weight:700}
.trace{display:flex;justify-content:space-between;align-items:center;margin-top:14px;padding-top:12px;border-top:1px solid var(--line);gap:5px}
.trace b{font-size:18px}
.nums{display:flex;gap:32px;margin:15px 0 10px}
.nums b{display:block;font-size:34px;line-height:1.15;letter-spacing:-.02em;color:var(--teal)}
.nums div+div b{color:var(--ink)}
.note{margin:8px 0 14px}
.title{font-size:16px;font-weight:bold;padding:10px 0 4px;border-top:1px solid var(--line)}
.row{display:grid;grid-template-columns:45px 1fr 62px;align-items:center;gap:9px;height:30px;font-size:14px}
.row span:last-child{text-align:right;font-weight:600}
.track{height:100%;position:relative;background:linear-gradient(to right,transparent calc(50% - .5px),#93a5a7 calc(50% - .5px),#93a5a7 calc(50% + .5px),transparent calc(50% + .5px))}
.bar{height:13px;top:calc(50% - 6px);position:absolute;border-radius:2px}
#sum{padding:10px 0 0;margin-top:5px;border-top:1px solid var(--line);font-size:17px}
footer{padding:0 6px 4px}summary{font-weight:bold;color:var(--teal)}details p{max-width:960px;margin:7px 0}footer>p{margin-top:8px}
@media(max-width:890px){.layout{grid-template-columns:1fr}section{padding:18px}main{max-width:620px}}
@media(max-width:520px){header{font-size:11px}#inputs{grid-template-columns:repeat(2,1fr)}.expert{padding:10px}#experts{gap:7px}.nums{gap:18px}.nums b{font-size:28px}.lead{font-size:15px}.trace{flex-wrap:wrap}h2{font-size:19px}section{padding:15px}.small,small{font-size:13px}main{margin-top:14px}}
</style></head>
<body><main>
<header><strong>BOOSTPATHS &nbsp; / &nbsp; 222</strong><span>SwitchRouteBoost · silent</span></header>
<h1>Как дерево выбирает признак</h1>
<p class="lead">Измените знак одного из четырёх верхних признаков. Дерево перейдёт в другую ветвь и проверит другой признак. Затем поменяйте значение в неактивной ветви и сравните прогнозы.</p>
<div class="layout">
<section>
<div class="line"><h2>Путь по дереву</h2><button class="link" id="reset">Сбросить</button></div>
<p class="small">Номера столбцов с нуля. Под каждым указан порог.</p>
<div id="inputs"></div>
<div class="root" id="root"></div>
<svg class="branch" viewBox="0 0 200 30" preserveAspectRatio="none" aria-hidden="true">
<path id="a" d="M100 0V14H0V30" fill="none" stroke-width="2.5"/><path id="b" d="M100 0V14H200V30" fill="none" stroke-width="2.5"/></svg>
<div id="experts"></div>
<div class="trace" id="trace"></div>
<p class="small note">У этого дерева четыре листа. Оно занимает одно из шести мест в ансамбле. Его вес до общей коррекции равен <span id="weight"></span>.</p>
</section>
<section>
<h2>Прогноз всего ансамбля</h2>
<div class="nums" aria-live="polite"><div><small>Вероятность класса 1</small><b id="prob"></b></div><div><small>По закону данных</small><b id="truth"></b></div></div>
<div class="title">Вклады Шепли в логит</div>
<p class="small note">В строке отсчёта все шесть входов равны −1. Остальные 18 признаков всегда равны нулю.</p>
<div id="bars"></div>
<div id="sum"></div>
<p class="small" id="formula"></p>
</section>
</div>
<footer>
<details><summary>Как проверить расчёт и почему вклад возможен у неактивной ветви</summary>
<p>Каждому сравнению «значение выше порога» соответствует +1, остальным −1. При положительном произведении четырёх знаков дерево проверяет x19, при отрицательном — x12. Внутри ветви результат сравнения определяет лист. Остальные пять траекторий ансамбля могут учитывать оба признака.</p>
<p>Вклад Шепли усредняет изменение логита при добавлении признака во всех порядках замены значений строки отсчёта. В промежуточных строках маршрут может измениться. Вклады объясняют функцию модели для выбранной строки отсчёта и не измеряют причинный эффект.</p>
<p>Для этой модели рассчитаны все 64 комбинации. Каждую можно воспроизвести без браузера командой <code>python -m research.switch221.demo</code>. Сумма вкладов проверена до округления. Вероятность вычисляется логистической функцией от логита.</p>
</details>
<p>Первая из 16 синтетических выборок эксперимента 222 · семя 222011 · 4 096 строк поиска и 1 024 строки валидации. Показаны специально заданные входы. Качество на тестовых данных приведено отдельно в отчёте 222.</p>
</footer></main>
<script>
const data=@DATA@;
let mask=19;
const by=id=>document.getElementById(id);
const fmt=(x,n=3)=>x.toFixed(n).replace(".",",").replace("-","−");
const pct=x=>fmt(100*x,2)+" %";
const signed=x=>(x>0?"+":"")+fmt(x);
const sign=j=>(mask&(1<<j))?1:-1;
function field(j){
 const who="x"+data.columns[j];
 return '<div class="field"><div class="line"><span class="name">'+who+'</span>'+(j>3?'<small id="status'+j+'"></small>':'')+'</div><small>t = '+fmt(data.thresholds[j],4)+'</small><div class="pair">'+
 [-1,1].map((s,k)=>'<button aria-label="'+who+' = '+s+'" id="v'+j+k+'" onclick="setBit('+j+','+k+')">'+(s>0?"+1":"−1")+'</button>').join("")+'</div></div>';
}
function setBit(j,k){mask=(mask&~(1<<j))|(k<<j);paint()}
by("inputs").innerHTML=Array.from({length:4},(_,j)=>field(j)).join("");
by("experts").innerHTML=[4,5].map(j=>'<div class="expert" id="leaf'+j+'">'+field(j)+'</div>').join("");
by("weight").textContent=pct(data.weight);
by("reset").onclick=()=>{mask=19;paint()};
const max=Math.max(...data.rows.flatMap(r=>r.phi.map(Math.abs)));
function paint(){
 const row=data.rows[mask], u=sign(0)*sign(1)*sign(2)*sign(3), active=u>0?4:5;
 const which="x"+data.columns[active];
 for(let j=0;j<6;j++)for(let k=0;k<2;k++)
    by("v"+j+k).setAttribute("aria-pressed",String((mask>>j&1)===k));
 by("root").textContent="Произведение знаков "+(u>0?"+1":"−1")+"  →  проверяем "+which;
 for(let j of [4,5]){
   const on=active===j;
   by("leaf"+j).classList.toggle("on",on);
   by("status"+j).textContent=on?"выбран":"пропущен";
   by("status"+j).classList.toggle("active",on);
   by(j===4?"a":"b").setAttribute("stroke",on?"#086756":"#c7d6d3");
 }
 by("trace").innerHTML="<span>Лист "+(row.leaf+1)+" из 4</span><b>Логит дерева "+signed(data.tree[row.leaf])+"</b>";
 by("prob").textContent=pct(row.prob);
 by("truth").textContent=pct(1/(1+Math.exp(-1.4*sign(active))));
 by("bars").innerHTML=row.phi.map((v,j)=>{
   const w=Math.abs(v)/max*49;
   return '<div class="row"><span>x'+data.columns[j]+'</span><div class="track"><div class="bar" style="background:'+(v<0?"var(--coral)":"var(--teal)")+';width:'+w+'%;left:'+(v<0?50-w:50)+'%"></div></div><span>'+signed(v)+'</span></div>';
 }).join("");
 const change=row.phi.reduce((a,b)=>a+b,0);
 by("sum").innerHTML="Логит ансамбля <b>"+signed(row.raw)+"</b>";
 by("formula").textContent="База "+fmt(data.rows[0].raw)+"  ·  сумма вкладов "+signed(change);
}
paint();
</script></body></html>
"""


if __name__=="__main__":
    check_demo()
    if sys.argv[1:]==["--build"]:
        with OUTPUT.open("xb") as file:
            file.write(build())
    if OUTPUT.read_bytes()!=build():
        raise ValueError("Page differs from data")
