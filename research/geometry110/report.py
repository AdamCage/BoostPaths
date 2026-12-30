"""Rebuild or verify the self-contained GeometryBoost tree viewer (Python and Node.js)."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from boostpaths.geometry import GeometryBoost, FAMILIES
from boostpaths.geometry_kernel import _partition
from research.geometry110 import panel


RESULTS = Path(__file__).resolve().parents[2] / "results"
OUTPUT = RESULTS / "110" / "GeometryBoost.html"
SEED = 110011
LAWS = {
    "noise": ("Чистый шум", "p = 0,5"),
    "axis": ("Один порог", "a > 0"),
    "oblique": ("Наклонная прямая", "a + 0,75b > 0"),
    "circle": ("Круг", "a² + b² ≤ 2/π"),
    "ring": ("Кольцо", "¼ ≤ a² + b² ≤ ¼ + 2/π"),
    "hyperbola": ("Гипербола", "|a · b| > 0,1866823…"),
    "xor2": ("Два знака", "ровно один из a, b положителен"),
    "xor4": ("Четыре знака", "нечётное число положительных среди a, b, c, d"),
    "nested_xor": ("Вложенный XOR", "если знаки a и b различны, то c > 0,5, иначе d > −0,5"),
    "branches": ("Разная форма в ветвях", "при a > 0 круг b² + c² ≤ 1/π, иначе d + e > √2 − 2"),
    "mixture": ("Гладкая смесь", "p = 0,5 + 0,4 tanh[1,75(a + 0,6b + 1,5cd + 0,85 sin πe)]"),
}


def example(task):
    x, y, test, _, _ = panel.load_split(task, SEED)
    model = GeometryBoost(n_estimators=1, random_state=SEED).fit(x, y)
    tree = model.estimators_[0]
    full = np.vstack([x, test])
    z = (full-model.center_)/model.scale_
    nodes = {}
    endpoints = np.full(len(full), -1)

    def visit(i, rows):
        k, n = int(tree.kind[i]), int(tree.arity[i])
        tr = rows[rows < len(x)]
        nodes[i] = dict(k=k, c=tree.columns[i, :n].tolist(), w=tree.weights[i, :n].tolist(),
                        t=float(tree.cuts[i]), v=float(tree.leaves[i]), count=len(tr),
                        anchor=x[tr[0]].tolist())
        if k:
            cut = _partition(z, rows, k, tree.columns[i], tree.weights[i], n, tree.cuts[i])
            visit(2*i+1, rows[:cut])
            visit(2*i+2, rows[cut:])
        else:
            endpoints[rows] = i

    visit(0, np.arange(len(full)))
    increments = tree.predict_standardized(z)
    np.testing.assert_array_equal(increments, tree.leaves[endpoints])
    payload = dict(name=LAWS[task][0], law=LAWS[task][1], active=panel.active_columns(task, SEED),
                   center=model.center_.tolist(), scale=model.scale_.tolist(),
                   intercept=model.intercept_, nodes=nodes)
    check = np.column_stack((full, endpoints, increments, model.decision_function(full)))
    return payload, check.astype("<f8").tobytes()


def table(series, examples):
    folder = RESULTS / str(series)
    if not all((folder / f).exists() for f in ("tasks.csv", "nodes.csv", "runs.jsonl")):
        return None

    def rows(name):
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    synthetic = series == 110
    names = (["all", "axis", "terminal", "compact_six"] if synthetic else
             ["geo_all", "geo_axis", "geo_terminal", "compact_six"])
    metric = "expected" if synthetic else "logloss"
    values = {(r["task"], r["model"]): float(r[metric]) for r in rows("tasks")}
    tasks = json.loads((folder/"protocol.json").read_bytes())["tasks"]
    data = {}
    if synthetic:
        for record in map(json.loads, (folder/"runs.jsonl").read_bytes().splitlines()):
            if record["model"] == "all" and record["seed"] == SEED:
                first = examples[record["task"]]["nodes"]
                if ([first[i]["c"] for i in range(3)] != record["first_columns"]
                        or [FAMILIES[first[i]["k"]] for i in range(3)] !=
                        [record["first"], *record["child_types"]]):
                    raise ValueError("First split metadata differs from archive")
    for r in rows("nodes"):
        if r["model"] != names[0]:
            continue
        task = r["task"]
        d = data.setdefault(task, dict(values=[values[task, name] for name in names],
                                       total=0, multi=0))
        if synthetic:
            d.update(total=int(r["splits"]), multi=int(r["nonlinear"]))
        else:
            d["total"] += int(r["nodes"])
            if r["family"] != "axis":
                d["multi"] += int(r["nodes"])
    if set(data) != set(tasks):
        raise ValueError("Incomplete panel")
    return {task: data[task] for task in tasks}


KERNEL = r"""
function scalar(d,n,x){
  const z=j=>(x[j]-d.center[j])/d.scale[j], a=z(n.c[0]), b=z(n.c[1]);
  if(n.k===1)return a;
  if(n.k===2)return n.w[0]*a+n.w[1]*b;
  if(n.k===3)return a*a+b*b;
  if(n.k===4)return a*b;
  return n.c.reduce((v,j)=>z(j)<=0?-v:v,1);
}
function route(d,x){
  let i=0, path=[0];
  while(d.nodes[i].k){
    const n=d.nodes[i];
    i=i*2+1+Number(scalar(d,n,x)>n.t);
    path.push(i);
  }
  return path;
}
"""


def render():
    examples, binary = {}, []
    for task in panel.tasks():
        examples[task], values = example(task)
        binary.append(values)
    payload = dict(examples=examples, **{str(i): table(i, examples) for i in (110, 111)})
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = HTML.replace("@DATA@", text.replace("<", r"\u003c")).replace("@KERNEL@", KERNEL)
    # Use the exact JavaScript embedded in the offline file. No test points are published.
    validator = KERNEL + r"""
const b=require('fs').readFileSync(0), end=b.indexOf(10);
const DATA=JSON.parse(b.subarray(0,end)), rest=b.subarray(end+1);
const values=new Float64Array(rest.buffer.slice(rest.byteOffset,rest.byteOffset+rest.length));
let offset=0;
for(const d of Object.values(DATA.examples)){
  for(let i=0;i<11264;i++,offset+=15){
    const row=values.subarray(offset,offset+15), end=route(d,row).at(-1), v=d.nodes[end].v;
    if(end!==row[12] || v!==row[13] || d.intercept+v!==row[14])throw Error(d.name+' row '+i);
  }
}
if(offset!==values.length)throw Error('Incorrect row count');
"""
    subprocess.run(["node", "--check"], input=html.split("<script>")[1].split("</script>")[0].encode(), check=True)
    subprocess.run(["node", "-e", validator], input=text.encode()+b"\n"+b"".join(binary), check=True)
    return html.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = render()
    if args.build:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(blob)
    elif OUTPUT.read_bytes() != blob:
        raise ValueError("Stale report")
    print("Verified 123904 JavaScript routes, increments and logits.", OUTPUT)


HTML = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GeometryBoost · Геометрия узла</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#142d37;font:15px/1.45 system-ui,sans-serif;--a:#06786e;--b:#ae4a22;--line:#d6dfdd;--dim:#516972}
main{width:min(1360px,96%);margin:auto;padding:28px 0 42px}header,.row,.bar,.choice{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:clamp(27px,3vw,41px);letter-spacing:-.05em;line-height:1.2}h2{font-size:19px;letter-spacing:-.02em}small,.hint{color:var(--dim);font-size:13px}.cap{color:var(--a);font:bold 12px monospace;letter-spacing:.11em}
button,select{font:inherit;color:inherit;background:white;border:1px solid #bdcecc;border-radius:8px;padding:8px 12px;cursor:pointer}select{font-weight:600;max-width:100%}button:hover,select:hover{border-color:var(--a)}input{accent-color:var(--a)}.bar{margin:18px 0;padding:13px 18px;border-left:4px solid #0b8175;background:#e4eeea}.bar b{margin-right:10px}
.grid{display:grid;grid-template-columns:1.32fr 1fr;gap:15px}article{min-width:0;background:white;border:1px solid var(--line);border-radius:15px;padding:19px}article+section,section{margin-top:16px}.section{border-top:1px solid var(--line);margin-top:14px;padding-top:14px}
svg{display:block;width:100%;margin:12px auto}svg text{font:600 14px system-ui;pointer-events:none}svg .sub{font:13px monospace}g{cursor:pointer}g:hover rect,g:focus rect{stroke-width:3;stroke:#20678a}g:focus{outline:none}
#formula{font:600 21px/1.35 ui-monospace,monospace;overflow-wrap:anywhere;margin:8px 0}#scales{margin-top:8px;font:13px/1.6 monospace;color:var(--dim)}.choice button{text-align:left;flex:1;font-size:14px;font-weight:600}button.left{background:#e2f5ee;color:#06665e;border-color:#95d3c4}button.right{background:#fff0df;color:#92411e;border-color:#e4bc96}
canvas{display:block;width:100%;aspect-ratio:1;cursor:crosshair;border:1px solid var(--line)}.plot{margin:8px auto 0;max-width:375px}.ticks,.legend{display:flex;justify-content:space-between;color:var(--dim);font:12px monospace}.ticks{position:relative}.legend{margin:11px 0;font:13px system-ui;gap:7px;flex-wrap:wrap}.legend span:before{content:'';display:inline-block;width:10px;height:10px;background:var(--c);border-radius:2px;margin-right:6px}
#probe{min-height:44px;background:#f3f6f5;padding:9px 10px;border-radius:7px;font:13px/1.5 monospace}#controls label{display:flex;align-items:center;gap:9px;font:13px monospace}#controls input{flex:1}#controls{margin-top:9px}#chart label{font-size:13px}#chart select{font-size:13px;padding:4px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px;margin-top:12px}th,td{text-align:right;padding:8px;border-bottom:1px solid #e4e9e9}th:first-child,td:first-child{text-align:left}thead,tfoot{background:#eff4f3;font-weight:600}.scroll{overflow:auto}tr.picked{background:#e2f5ee}.pos{color:#a24525}.neg{color:#046b61}a{color:var(--a)}footer{margin-top:18px}
@media(max-width:930px){.grid{grid-template-columns:1fr}main{max-width:755px}.plot{max-width:415px}}@media(max-width:540px){article{padding:12px}.tree{overflow:auto}.tree svg{width:580px}.choice button{padding:7px}main{padding-top:14px}#formula{font-size:17px}label{max-width:100%}}
</style></head><body><main>
<header><div><div class="cap">BOOSTPATHS &nbsp; / &nbsp; 110 &nbsp; · &nbsp; 111</div><h1>GeometryBoost</h1></div>
<label>Закон &nbsp;<select id="task"></select></label></header>
<div class="bar"><div><b>Генератор</b><span id="law"></span></div><code id="letters"></code></div>
<div class="grid"><article><div class="row"><h2>Первое дерево</h2><small id="meta"></small></div>
<p class="hint">Выберите узел. Слева выполняется условие ≤, справа значение больше порога.</p>
<div class="tree"><svg id="tree" viewBox="0 0 752 330" aria-label="Структура дерева"></svg></div>
<div class="row"><small>В листьях показана прибавка к логиту.</small><small id="intercept"></small></div>
<div class="section"><div class="row"><h2 id="title"></h2><span id="count" class="hint"></span></div>
<div id="formula"></div><div id="children" class="choice"></div><div id="scales"></div>
<details style="margin-top:10px" class="hint"><summary style="cursor:pointer">Параметры без округления</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere" id="exact"></pre></details></div></article>
<article id="chart"><div class="row"><h2>Сечение дерева</h2><select id="mode" aria-label="Режим"><option value="split">Ветви узла</option><option value="leaf">Все потомки · Δ логита</option></select></div>
<div class="legend" id="legend"></div>
<div class="plot"><div class="row"><label>↑ <select id="ay"></select></label><small>+1</small></div>
<canvas id="canvas" width="360" height="360" aria-label="Сечение по двум исходным координатам"></canvas>
<div class="ticks"><span>−1</span><span>0</span><span>+1</span></div><div class="row"><small>↓ −1</small><label>→ <select id="ax"></select></label></div></div>
<div id="probe"></div><div id="controls"></div>
<div class="section hint">Оси показывают исходные значения от −1 до +1. Остальные поля взяты из одной обучающей строки этого узла. Ползунки меняют участвующие в дереве поля. При выборе нового узла сечение сбрасывается.</div></article></div>
<section id="scores"></section>
<footer class="hint">Семя 110011 · 3 072 обучающих строки · 12 независимых признаков · индексы с нуля. Показано первое дерево полной версии после переобучения. Логит дерева складывается из начального значения и поправки листа. У девяти дискретных законов инвертируются 10% меток в среднем. Формулы на экране округлены, вычисления используют полную точность.<br>
<a href="../../research/geometry110/laws.md">Законы</a> · <a href="../../research/geometry110/plan.md">Протокол 110</a> · <a href="../../research/nodes111/plan.md">Протокол 111</a></footer></main>
<script>
const DATA=@DATA@;
@KERNEL@
const $=id=>document.getElementById(id), types=['Лист','Порог','Проекция','Радиус','Произведение','Чётность'];
let d,id,anchor,ax,ay;
const num=(v,n=4)=>v.toFixed(n).replace('.',','), signed=v=>(v>0?'+':'')+num(v);
function form(n){
 const c=n.c.map(i=>'z'+i);
 return ['Δ = '+signed(n.v),c[0],c.map((j,i)=>num(n.w[i])+'·'+j).join(' + ').replace(' + -',' − '),
 c.join('² + ')+'²',c.join(' · '),c.map(j=>'s('+j+')').join(' · ')][n.k]+(n.k?' ≤ '+num(n.t):'');
}
function pos(i){const l=Math.floor(Math.log2(i+1));return [(i+1.5-2**l)*752/(2**l),34+89*l]}
function ancestors(i){const set=[i];while(i){i=(i-1)>>1;set.push(i)}return set}
function tree(){
 let edges='',boxes='';
 for(const [key,n] of Object.entries(d.nodes)){
  const i=+key,[x,y]=pos(i),on=ancestors(id).includes(i),child=ancestors(i).includes(id),w=n.k?154:88;
  if(i){const [a,b]=pos((i-1)>>1),color=i%2?'#128271':'#ca692f';
   edges+='<path d="M'+a+' '+(b+25)+' V'+(b+42)+' H'+x+' V'+(y-24)+'" stroke="'+(on||child?color:'#d2dddd')+'" stroke-width="'+(on?3:1.6)+'" fill="none"/>'}
  const head=n.k?'#'+i+'  '+types[n.k]:signed(n.v),sub=n.k?n.c.map(c=>'x'+c).join(' '):n.count+' стр.';
  boxes+='<g tabindex="0" role="button" aria-label="Узел '+i+'" data-i="'+i+'" transform="translate('+x+' '+y+')" text-anchor="middle" fill="'+(id===i?'white':'#16343e')+'"><rect x="'+(-w/2)+'" y="-25" width="'+w+'" height="50" rx="8" fill="'+(id===i?'#133c46':!n.k?(n.v<0?'#ffe9d6':'#d7f0e9'):child||on?'#edf6f5':'#f6f8f8')+'" stroke="'+(id===i?'#143d48':'#bfcece')+'"/><text y="-3">'+head+'</text><text class="sub" y="15">'+sub+'</text></g>';
 }
 $('tree').innerHTML=edges+boxes;
 $('tree').querySelectorAll('g').forEach(el=>{el.onclick=()=>select(+el.dataset.i);el.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el.onclick()}}});
}
function select(i){
 id=i;const n=d.nodes[i];anchor=n.anchor.slice();tree();
 $('title').textContent='Узел '+i+' · '+types[n.k];$('count').textContent=n.count+' из 3 072 строк';
 $('formula').textContent=form(n);
 const exact=n.c.map(j=>'z'+j+' = (x'+j+' − ('+d.center[j]+')) / '+d.scale[j]);
 if(n.k===2)exact.push('Коэффициенты в порядке полей: '+n.w.join(' / '));
 exact.push(n.k?'Порог = '+n.t:'Δ = '+n.v);
 if(n.k===1)exact.push('Порог x'+n.c[0]+' ≈ '+(d.center[n.c[0]]+n.t*d.scale[n.c[0]]));
 $('exact').textContent=exact.join('\n');
 $('scales').innerHTML=n.c.map(j=>'z'+j+' = (x'+j+' − ('+num(d.center[j],6)+')) / '+num(d.scale[j],6)).join('<br>')+(n.k===5?'<br>s(z) = +1 при z > 0, иначе −1':'');
 $('children').innerHTML=n.k?[1,2].map(b=>{const j=2*i+b,k=d.nodes[j];return '<button class="'+(b===1?'left':'right')+'" onclick="select('+j+')">'+(b===1?'≤':'&gt;')+' &nbsp; #'+j+' · '+types[k.k]+' · '+k.count+'</button>'}).join(''):'<button onclick="select('+((i-1)>>1)+')">К родителю</button>';
 const axes=[...new Set([...n.c,...ancestors(id).flatMap(j=>d.nodes[j].c),...d.active,0,1])];
 [ax,ay]=axes;$('ax').value=ax;$('ay').value=ay;controls();paint();
}
function controls(){
 let fields=[...new Set(Object.values(d.nodes).flatMap(n=>n.c))].filter(j=>j!==ax&&j!==ay);
 $('controls').innerHTML=fields.map(j=>'<label>x'+j+'<input type="range" min="-1" max="1" step="any" value="'+anchor[j]+'" data-col="'+j+'"><output>'+num(anchor[j],3)+'</output></label>').join('');
 $('controls').querySelectorAll('input').forEach(el=>el.oninput=()=>{anchor[+el.dataset.col]=+el.value;el.nextElementSibling.value=num(+el.value,3);paint()});
}
function paint(){
 const heat=$('mode').value==='leaf'||!d.nodes[id].k,ctx=$('canvas').getContext('2d'),size=360;
 const img=ctx.createImageData(size,size),x=anchor.slice(),max=Math.max(.001,...Object.values(d.nodes).map(n=>Math.abs(n.v)));
 $('legend').innerHTML=(heat?[['#cf7035','−'+num(max,3)],['#087d71','+'+num(max,3)]]:[['#61c0ad','Влево · ≤'],['#edab75','Вправо · >']]).concat([['#dfe4e5','Вне узла']]).map(([color,label])=>'<span style="--c:'+color+'">'+label+'</span>').join('');
 let any=false;
 for(let row=0;row<size;row++)for(let col=0;col<size;col++){
  x[ax]=2*(col+.5)/size-1;x[ay]=1-2*(row+.5)/size;
  const path=route(d,x),index=path.indexOf(id);let color=[223,228,229];
  if(index>=0){
    any=true;
    if(heat){const v=d.nodes[path.at(-1)].v;color=(v<0?[207,112,53]:[8,125,113]).map(c=>255+(c-255)*Math.abs(v)/max)}
    else color=path[index+1]%2?[97,192,173]:[237,171,117];
  }
  img.data.set([...color,255],4*(row*size+col));
 }
 ctx.putImageData(img,0,0);ctx.strokeStyle='#143d4840';ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(180,0);ctx.lineTo(180,360);ctx.moveTo(0,180);ctx.lineTo(360,180);ctx.stroke();
 $('probe').textContent=any?'Проведите по сечению, чтобы увидеть путь точки и вклад листа.':'Это сечение не достигает узла. Измените координаты или повторно выберите узел.';
}
$('canvas').onpointermove=e=>{
 const r=e.target.getBoundingClientRect(),x=anchor.slice();x[ax]=2*(e.clientX-r.left)/r.width-1;x[ay]=1-2*(e.clientY-r.top)/r.height;
 const path=route(d,x);
 $('probe').textContent='x'+ax+' = '+num(x[ax],3)+' · x'+ay+' = '+num(x[ay],3)+' · '+path.join(' → ')+' · Δ '+signed(d.nodes[path.at(-1)].v)+(path.includes(id)?'':' · вне узла');
};
function scores(){
 $('scores').innerHTML=['110','111'].map(code=>{
 const rows=DATA[code];if(!rows)return '';
 const syn=code==='110',all=Object.values(rows),total=all.reduce((a,b)=>a+b.total,0),multi=all.reduce((a,b)=>a+b.multi,0);
 const mean=[0,1,2,3].map(i=>all.reduce((a,b)=>a+b.values[i],0)/all.length);
 function tr(t,v,m,k){return '<tr class="'+(t===$('task').value?'picked':'')+'"><td>'+t+'</td>'+v.map(a=>'<td>'+num(a,5)+'</td>').join('')+v.slice(1).map(a=>'<td class="'+(v[0]<a?'neg':'pos')+'">'+signed(v[0]-a)+'</td>').join('')+'<td>'+m+' / '+k+'</td></tr>'}
 return '<article style="margin-top:16px"><div class="row"><h2>'+code+' · '+(syn?'Ожидаемая Log Loss, четыре семени':'Log Loss по меткам, одно разбиение серии 100')+'</h2><b>'+multi+' многомерных из '+total+' разрезов</b></div><p class="hint">Полные ансамбли. Δ = all минус соперник. Ниже лучше. Разрезы полной версии суммируются по всем деревьям и повторам.</p><div class="scroll"><table><thead><tr><th>Задача</th><th>all</th><th>axis</th><th>terminal</th><th>CompactBoostSix</th><th>Δ axis</th><th>Δ terminal</th><th>Δ Six</th><th>Многомерные / все</th></tr></thead><tbody>'+Object.entries(rows).map(([t,r])=>tr(t,r.values,r.multi,r.total)).join('')+'</tbody><tfoot>'+tr('Средние · разрезы всего',mean,multi,total)+'</tfoot></table></div><p class="hint">axis допускает только пороги. terminal останавливает ветвь после многомерного условия. CompactBoostSix объединяет шесть траекторий. '+(syn?'Законы подобраны для диагностики, ожидаемая потеря рассчитана по известным вероятностям.':'Знакомые задачи и единственное разбиение. Контроль Six взят из архива 100.')+'</p></article>'
 }).join('');
}
for(let key of ['ax','ay'])$(key).innerHTML=Array.from({length:12},(_,i)=>'<option value="'+i+'">x'+i+'</option>').join('');
$('ax').onchange=()=>{if(+$('ax').value===ay)$('ay').value=ay=ax;ax=+$('ax').value;controls();paint()};
$('ay').onchange=()=>{if(+$('ay').value===ax)$('ax').value=ax=ay;ay=+$('ay').value;controls();paint()};
$('mode').onchange=paint;
$('task').innerHTML=Object.entries(DATA.examples).map(([k,v])=>'<option value="'+k+'">'+v.name+' · '+k+'</option>').join('');
$('task').onchange=()=>{
 d=DATA.examples[$('task').value];$('law').textContent=d.law;
 $('letters').textContent=d.active.map((j,i)=>'abcde'[i]+' = x'+j).join(' · ');
 $('meta').textContent='Глубина 3 · '+Object.values(d.nodes).filter(n=>n.k).length+' разрезов';
 $('intercept').textContent='Начальный логит '+signed(d.intercept);
 select(0);scores();
};
$('task').value='nested_xor';$('task').onchange();
</script></body></html>"""


if __name__ == "__main__":
    main()

