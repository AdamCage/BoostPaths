"""Render the first independent chain fit with the complete finite prediction game."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from research.order159 import run as study
from boostpaths.duo_table import DuoTableBoost


OUT = Path("results/157/Branches.html")


def compute():
    w, s = 5, min(study.SEEDS)
    x, p, _ = study.population(w, "chain")
    rng = np.random.default_rng([s, w])
    i = rng.integers(len(p), size=study.N)
    y = (rng.random(study.N) < p[i]).astype(int)
    journal = {r["model"]: r for r in map(json.loads, (study.OUT/"runs.jsonl").read_bytes().splitlines())
               if r["seed"] == s and r["law"] == "chain" and r["width"] == w}
    predictions, risks = {}, {}
    for mode in ("duo", "grid"):
        m = DuoTableBoost(n_estimators=study.LIMIT, mode=mode, random_state=s)
        m.fit(x[i], y, validation_indices=np.arange(study.N//4))
        raw = m.decision_function(x)
        if study.source.digest(raw) != journal[mode]["raw"]:
            raise ValueError(f"{mode} has changed since study 159")
        predictions[mode] = expit(raw).tolist()
        risks[mode] = study.risk(raw, p)
    fields = []
    for r in x:
        base, phi = m.explain(x, reference=r)
        np.testing.assert_allclose(base+phi.sum(1), raw, rtol=0, atol=1e-12)
        fields.append(phi.tolist())
    k = int(m.weights_.argmax())
    tree = m.estimators_[k][3][0]
    if [(j, l) for j, l, _, _ in tree.gates] != [(0, 1), (2, -1), (3, -1), (4, -1)]:
        raise ValueError("Unexpected first route")
    bins = ((x+1)//2).T.astype(np.uint8)
    steps, cells = [], np.zeros(len(x), dtype=int)
    for j, l, route, count in tree.gates:
        code = 8*bins[j]+2*bins[l] if l >= 0 else bins[j]
        choice = route[cells, code]
        cells = cells*count+choice
        steps.append(choice.tolist())
    np.testing.assert_array_equal(tree.predict(bins, tree.sizes), tree.values[cells])
    return dict(seed=s, p=p.tolist(), **predictions, raw=raw.tolist(), risks=risks, fields=fields,
                cells=cells.tolist(), routes=steps, weight=m.weights_[k], path=k+1,
                leaf=tree.values[cells].tolist(), trees=int(sum(m.rounds_)))


def page(d):
    return TEMPLATE.replace("@DATA@", json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    buf = page(compute()).encode()
    if args.build:
        with OUT.open("xb") as f:
            f.write(buf)
    if OUT.read_bytes() != buf:
        raise ValueError("Changed HTML")
    print("Verified both logits and 1,024 local explanations.")


TEMPLATE = """<!doctype html><html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DuoTableBoost · Пять признаков</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#122e33;font:15px/1.45 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,94%);margin:0 auto 38px}a{color:#046960;text-underline-offset:3px}
nav,.row,.pair,.barrow,.stage{display:flex;align-items:center;gap:12px}nav{padding:21px 0;border-bottom:1px solid #d5dad4;justify-content:space-between;font-size:13px;font-weight:650}
h1,h2,p{margin:0}h1{font:500 clamp(31px,3.8vw,52px)/1.07 Georgia;letter-spacing:-.03em;margin:19px 0 10px}
h2{font:500 25px/1.16 Georgia;letter-spacing:-.02em}p{color:#516465}.intro{max-width:855px;font-size:16px;margin-bottom:20px}
.tag{color:#087365;font:700 11px/1.3 'Segoe UI';text-transform:uppercase;letter-spacing:.13em;margin-bottom:8px}
.box{padding:22px;border:1px solid #d8ded8;background:white;border-radius:14px}.dark{background:#123942;color:#fafff9;border-color:#123942}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:15px}.dark p{color:#c3dad9}.dark .tag{color:#80ead7}
.pair{justify-content:space-between;margin-top:12px}.row{flex-wrap:wrap}.row>label{font-weight:600;width:80px}
button{color:inherit;cursor:pointer;font:600 14px/1.3 'Segoe UI';border-radius:8px;border:1px solid #aebdb6;padding:8px 13px;background:#fff}
button:hover{border-color:#009485;box-shadow:0 0 0 1px #028374}
button:focus-visible{outline:3px solid #dd8237;outline-offset:3px}
.flip{display:flex;gap:7px;flex:1}.flip button{min-width:50px;flex:1;padding:8px;font-size:17px}
.flip button[aria-pressed=true]{color:#fff;border-color:#006c5f;background:#006c5f}
.flip button span{font-size:12px;font-weight:400;margin-right:8px;opacity:.86}
#input .row+.row{margin-top:8px}#input{flex:1}.controls{display:flex;gap:26px;align-items:center}.side{max-width:300px;flex:1}
.small,small{font-size:13px;color:#516465}
#scores{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin:17px 0}
#scores b{font:500 clamp(23px,3vw,36px)/1.1 Georgia;display:block;margin-bottom:4px}#scores small{color:#bad6d3}
#scores div:first-child b{color:#80ead7}.divider{height:1px;background:#346069;margin:15px 0}
.stage{align-items:stretch;gap:8px}.stage>div{flex:1;background:#204a52;text-align:center;border-radius:8px;padding:8px 4px;position:relative}
.stage .joint{background:#106f65}.stage b{font-size:17px}.stage span{display:block;font-size:12px;color:#c5e1df}
.barrow{margin:11px 0;gap:10px;font-weight:600}.track{position:relative;height:17px;background:#f4f4f0;border-radius:4px;flex:1}
.track:after{content:'';position:absolute;left:50%;height:100%;width:1px;background:#a5b0ab}.track i{display:block;position:absolute;top:2px;height:13px;border-radius:3px}
.barrow output{width:63px;text-align:right}.formula{font-size:15px;padding:10px 12px;border-radius:7px;background:#edf6f1;margin:13px 0 8px;text-align:center}
.heat{display:grid;grid-template-columns:repeat(16,1fr);gap:5px;margin:15px 0}
.heat button{font:600 12px/1.3 Consolas,monospace;padding:11px 0;color:#153a38;border:none}
.heat button[aria-pressed=true]{outline:3px solid #132d34;outline-offset:1px}
footer{padding:16px 3px;color:#526461;font-size:13px}.key{display:inline-block;width:63px;height:10px;border-radius:9px;background:linear-gradient(to right,#f0f3eb,#43baa7)}
@media(max-width:850px){.grid{grid-template-columns:1fr}.side{max-width:none}.controls{display:block}.side{margin-top:14px}.heat{grid-template-columns:repeat(8,1fr)}}
@media(max-width:550px){.box{padding:15px}.flip{gap:4px}.flip button{min-width:0;padding:7px 3px}.flip button span{display:block;margin:0}.row>label{width:57px;font-size:13px}.pair{flex-wrap:wrap}
.heat{grid-template-columns:repeat(4,1fr)}#scores{gap:5px}#scores small{font-size:11px}.stage{gap:5px}nav{font-size:12px}h2{font-size:22px}.formula{font-size:13px}}
</style></head>
<body><main>
<nav><span>BoostPaths &nbsp; / &nbsp; 157 · 159</span><a href="../../research/159.md">Эксперимент и граница риска ↗</a></nav>
<h1>Два признака в одном узле</h1>
<p class="intro">Как DuoTableBoost находит взаимодействие пяти признаков за четыре уровня. Измените знаки, чтобы пройти по дереву и увидеть вклад каждого поля в прогноз всей модели.</p>
<section class="box controls"><div id="input"></div><div class="side">
<p class="small">Опора задаёт точку отсчёта для вкладов. Сам прогноз при смене опоры сохраняется.</p>
<div class="row" style="margin-top:10px"><button id="copy">Объект в опору</button><button id="reset">Сбросить</button></div></div></section>
<div class="grid" aria-live="polite">
<section class="box dark"><div class="tag">Вероятность класса 1</div><h2>Прогноз ансамбля</h2>
<div id="scores"></div><div class="divider"></div>
<div class="tag" id="which"></div><div id="path" class="stage"></div><p id="leaf" style="margin-top:13px;font-size:14px"></p></section>
<section class="box"><div class="tag">Значения Шепли · логит</div><h2>От опоры к объекту</h2><div id="bars"></div>
<div class="formula" id="total"></div><p class="small">Зелёные вклады повышают логит, терракотовые снижают. Разложение учитывает все деревья и все коалиции активных полей.</p></section>
</div>
<section class="box" style="margin-top:15px"><div class="tag">Полное распределение</div><h2>Все 32 возможных объекта</h2>
<div class="heat" id="heat"></div><div class="pair"><span class="small">Выберите комбинацию знаков в порядке x₁…x₅.</span><span class="small">0% &nbsp;<span class="key"></span>&nbsp; 100% &nbsp; прогноза grid</span></div></section>
<footer id="foot"></footer></main>
<script>
const data=@DATA@;
let focus=31, ref=0;
const el=id=>document.getElementById(id);
const fmt=(x,n=3)=>x.toFixed(n).replace('.',',').replace('-','−');
const sign=x=>(x>=0?'+':'')+fmt(x);
const pct=x=>fmt(100*x,1)+'%';
const label=['x₁','x₂','x₃','x₄','x₅'];
const bits=i=>label.map((x,j)=>i>>j&1?'＋':'−').join('');
function switches(id,idx,title) {
 return '<div class="row"><label>'+title+'</label><div class="flip">'+label.map((x,j)=>{
   const plus=!!(idx>>j&1);
   return '<button aria-label="'+title+' '+x+'" aria-pressed="'+plus+'" onclick="change('+id+','+j+')"><span>'+x+'</span>'+(plus?'+1':'−1')+'</button>';
 }).join('')+'</div></div>';
}
function change(id,j) {
 if(id) ref^=1<<j; else focus^=1<<j;
 render();
 const b=el('input').querySelectorAll('button')[id*5+j];
 if(b)b.focus({preventScroll:true});
}
function choose(i){focus=i;render()}
function render(){
 el('input').innerHTML=switches(0,focus,'Объект')+switches(1,ref,'Опора');
 el('scores').innerHTML=[['grid','С парами'],['duo','Без пар'],['p','Истинная']].map(([key,title])=>
 '<div><b>'+pct(data[key][focus])+'</b><small>'+title+'</small></div>').join('');
 el('which').textContent='Первое дерево пути '+data.path+' · вес пути '+pct(data.weight);
 el('path').innerHTML=['(x₁, x₂)','x₃','x₄','x₅'].map((col,j)=>
 '<div class="'+(j?'':'joint')+'"><b>'+col+'</b><span>выход '+(data.routes[j][focus]+1)+'</span></div>').join('');
 el('leaf').textContent='В первом узле оценивается пара знаков. После ещё трёх разрезов получаем ячейку №'+(data.cells[focus]+1)+'. Это дерево добавляет '+sign(data.leaf[focus]*data.weight)+' к логиту с учётом веса.';
 const phi=data.fields[ref][focus], base=data.raw[ref], score=data.raw[focus];
 const denom=Math.max(.0000001,...phi.map(Math.abs));
 el('bars').innerHTML=phi.map((v,j)=>{
   const w=49.5*Math.abs(v)/denom;
   return '<div class="barrow"><span>'+label[j]+'</span><div class="track"><i style="left:'+(v<0?50-w:50)+'%;width:'+w+'%;background:'+(v<0?'#c55739':'#088878')+'"></i></div><output>'+sign(v)+'</output></div>';
 }).join('');
 el('total').textContent='Логит опоры '+fmt(base)+' '+sign(score-base)+' = '+fmt(score);
 el('heat').innerHTML=data.grid.map((p,i)=>
 '<button aria-label="'+bits(i)+' '+pct(p)+'" title="'+pct(p)+'" aria-pressed="'+(i===focus)+'" style="background:hsl(169 46% '+(95-47*p)+'%)" onclick="choose('+i+')">'+bits(i)+'</button>').join('');
}
el('copy').onclick=()=>{ref=focus;render()};
el('reset').onclick=()=>{ref=0;focus=31;render()};
el('foot').textContent='Синтетическая цепочка · первый повтор '+data.seed+' · '+data.trees+' деревьев в grid. Ожидаемая Log Loss этого повтора равна '+fmt(data.risks.grid,6)+' у grid и '+fmt(data.risks.duo,6)+' у duo. Показаны результаты одной обученной модели каждого типа. Значения округлены.';
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
