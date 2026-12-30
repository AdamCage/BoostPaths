"""Build or verify the standalone SGEMM CanopyBoost explorer. Python stdlib only."""

import argparse
import gzip
import json
from math import isclose, isfinite
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[2] / "results" / "243"
MODEL = FOLDER / "sgemm.json.gz"
OUTPUT = FOLDER / "Canopy.html"


def _read_model():
    data = json.loads(gzip.decompress(MODEL.read_bytes()))
    names = "MWG NWG KWG MDIMC NDIMC MDIMA NDIMB KWI VWM VWN STRM STRN SA SB".split()
    if data["names"] != names or len(data["levels"]) != 14 or not data["trees"]:
        raise ValueError("Unexpected SGEMM dictionary")
    if len(data["examples"]) < 2:
        raise ValueError("Missing controls")
    for tree in data["trees"]:
        todo = [0]
        while todo:
            i = todo.pop()
            node = tree[i]
            if isinstance(node, list):
                j, a, l, b, mask = node
                if (not 0 <= j < 14 or not 0 <= l < 14 or mask not in (1, 2, 4, 6, 8, 12)
                        or a not in data["levels"][j] or b not in data["levels"][l]):
                    raise ValueError("Invalid predicate")
                todo.extend((2*i+1, 2*i+2))
            elif not isinstance(node, (int, float)) or not isfinite(node):
                raise ValueError("Invalid leaf")
    base = data["examples"][0]["raw"]
    # Only hand-built configurations are exported, with checks against the
    # fitted model. The HTML never needs the data loader or the training rows.
    for example in data["examples"]:
        x = example["x"]
        if len(example["phi"]) != 14 or any(v not in vs for v, vs in zip(x, data["levels"], strict=True)):
            raise ValueError("Invalid example")
        raw = data["intercept"]
        for tree in data["trees"]:
            i = 0
            while isinstance(tree[i], list):
                j, a, l, b, mask = tree[i]
                i = 2*i + 1 + ((mask >> (2*(x[j] > a) + (x[l] > b))) & 1)
            raw += tree[i]
        if (not isclose(raw, example["raw"], abs_tol=1.e-10, rel_tol=1.e-12)
                or abs(base + sum(example["phi"]) - raw) > 1.e-9):
            raise ValueError("Example does not reproduce the fitted model")
    return {key: data[key] for key in ("names", "levels", "intercept", "trees", "examples")}


ENGINE = r"""
"use strict";
function engine(model) {
  const {trees,intercept,levels,examples}=model, ref=examples[0].x, p=ref.length;
  const fact=[1];
  for(let j=1;j<=p;j++) fact.push(j*fact[j-1]);
  const logistic=v=>1/(1+Math.exp(-v));
  function trace(x,t) {
    const tree=trees[t], path=[];
    let i=0;
    while(Array.isArray(tree[i])){
      const [j,a,l,b,mask]=tree[i], u=+(x[j]>a), v=+(x[l]>b);
      const branch=(mask>>(2*u+v))&1;
      path.push({i,j,a,l,b,mask,u,v,branch});
      i=2*i+1+branch;
    }
    return {path,leaf:i,value:tree[i]};
  }
  const origins=trees.map((_,t)=>trace(ref,t));
  const base=origins.reduce((s,z)=>s+z.value,intercept);
  function predict(x) {
    if(x.length!==p||!levels.every((vs,j)=>vs.includes(x[j]))) throw RangeError("Недопустимый параметр");
    let raw=intercept;
    const phi=Array(p).fill(0), state=new Int8Array(p), stack=new Int8Array(p);
    for(let t=0;t<trees.length;t++) {
      const tree=trees[t], origin=origins[t].value;
      raw+=trace(x,t).value;
      // Bind changed fields only when the predicate still depends on them.
      // Reusing an earlier choice keeps repeated fields in the same coalition.
      function bind(j,i,d,k) {
        stack[d]=j;
        state[j]=-1; visit(i,d+1,k);
        state[j]=1; visit(i,d+1,k+1);
        state[j]=0;
      }
      function visit(i,d,k) {
        while(Array.isArray(tree[i])) {
          const [j,a,l,b,mask]=tree[i];
          if(!state[j] && (ref[j]>a)!==(x[j]>a)) return bind(j,i,d,k);
          const u=+((state[j]>0?x:ref)[j]>a), bits=(mask>>(2*u))&3;
          if(bits===0||bits===3) { i=2*i+1+(bits&1); continue; }
          if(!state[l] && (ref[l]>b)!==(x[l]>b)) return bind(l,i,d,k);
          const v=+((state[l]>0?x:ref)[l]>b);
          i=2*i+1+((bits>>v)&1);
        }
        // Unbound groups are dummies for this single partial assignment.
        const delta=tree[i]-origin;
        if(!delta) return;
        const up=k ? delta*fact[k-1]*fact[d-k]/fact[d] : 0;
        const down=d>k ? -delta*fact[k]*fact[d-k-1]/fact[d] : 0;
        for(let r=0;r<d;r++) phi[stack[r]]+=state[stack[r]]===1?up:down;
      }
      visit(0,0,0);
    }
    if(Math.abs(phi.reduce((s,v)=>s+v,base)-raw)>1e-8) throw Error("Нарушена сумма вкладов");
    return {raw,p:logistic(raw),phi,base};
  }
  return {predict,trace,base,ref,origins,logistic,examples};
}
"""


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CanopyBoost · Прогноз SGEMM</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e31;--muted:#4e6569;--paper:#f5f5ee;--edge:#d6dfd8;--green:#006451;--mint:#dff2e8;--rust:#a34221;--gold:#ffda8b}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.45 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1310px,100%);margin:auto;padding:22px clamp(13px,3vw,38px) 32px}
header,.row,.toolbar,.options,.head,.score,.legend,.nav,.between,.identity{display:flex;align-items:center}
.between,.head,header{justify-content:space-between;gap:12px}
header{border-bottom:1px solid #9cadab;padding:0 0 14px}
.identity{gap:10px;font-weight:700;font-size:19px;letter-spacing:-.4px}
.tag,header small{font-size:12px;line-height:1.35;letter-spacing:1.35px;text-transform:uppercase;font-weight:700;color:var(--green)}
header small{text-align:right}
h1,h2,p{margin:0}
h1,h2{font-family:Georgia,"Times New Roman",serif;font-weight:400;line-height:1.1;letter-spacing:-.025em}
h1{font-size:clamp(34px,4vw,54px);margin:23px 0 10px}
h2{font-size:clamp(26px,2.4vw,33px)}
.intro{max-width:90ch;color:var(--muted);font-size:clamp(16px,1.5vw,19px)}
.toolbar,.nav,.legend{gap:7px;flex-wrap:wrap}
.toolbar{margin:18px 0}
button,select{font:inherit;font-weight:600;cursor:pointer;background:#fff;color:var(--ink);border:1px solid #b8c8c0;border-radius:8px;min-height:36px;font-size:14px;padding:7px 12px}
button:hover,select:hover{border-color:var(--green);background:#eff7f3}
button[aria-pressed=true]{color:white;background:var(--green);border-color:var(--green)}
:focus-visible{outline:3px solid #c57130;outline-offset:3px}
#presets button:first-child{background:transparent}
#presets button:first-child[aria-pressed=true]{background:var(--green)}
.board{display:grid;grid-template-columns:1.12fr 1fr;grid-template-areas:"input result" "input route";align-items:start;gap:16px}
.card{background:white;border:1px solid var(--edge);border-radius:16px;padding:clamp(14px,1.7vw,23px);min-width:0}
.input{grid-area:input;align-self:stretch}
.muted,.footnote,footer,.sub{color:var(--muted)}
.sub{font-size:14px;line-height:1.45}
.legend{font-size:13px;margin:12px 0 9px;color:var(--muted);gap:10px 18px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.dot{width:9px;height:9px;background:var(--green);border-radius:50%;display:inline-block}
.dot.minus{background:var(--rust)}
.dot.origin{background:transparent;border:2px solid #475867}
.group{margin:16px 0 4px;font-size:12px;text-transform:uppercase;color:var(--muted);letter-spacing:1.1px;font-weight:650}
.control{display:grid;grid-template-columns:70px minmax(150px,1fr) minmax(62px,.8fr) 71px;gap:10px;align-items:center;min-height:48px;border-bottom:1px solid #e8eee8}
code,.num{font-family:Consolas,"Courier New",monospace;font-size:15px}
.control code{font-weight:bold}
.options{gap:3px}
.options button{flex:1;padding:2px 3px;min-width:29px;position:relative;font-size:14px;border-radius:6px;min-height:33px}
.options button.ref::after{content:"";position:absolute;bottom:2px;left:calc(50% - 5px);height:3px;width:10px;background:currentColor;border-radius:4px}
.bar{position:relative;height:9px;border-radius:3px;background:#f0f3ef}
.bar::before{content:"";position:absolute;left:50%;top:-4px;height:17px;width:1px;background:#b8c8c0}
.bar i{position:absolute;height:100%;border-radius:2px;top:0}
.num{text-align:right;font-size:14px;font-weight:600}
.pos{color:var(--green)} .neg{color:var(--rust)}
.summary{grid-area:result;background:#103e39;color:#fff;border:0}
.summary .tag{color:#bce6ce}
.score{gap:15px;flex-wrap:wrap;margin:3px 0 10px}
#prob{font:400 clamp(44px,4.7vw,65px)/1.07 Georgia,serif;letter-spacing:-2px}
#delta{font-size:16px;border:1px solid #528175;padding:4px 8px;border-radius:8px}
.meter{height:8px;position:relative;margin:19px 2px 10px;background:#37655e;border-radius:8px}
#fill{position:absolute;inset:0 auto 0 0;background:#94e4b7;border-radius:9px}
#marker{position:absolute;top:-5px;height:18px;background:var(--gold);width:3px;margin-left:-1.5px}
.summary .sub{color:#d0e5df}
#refprob{color:var(--gold)}
.equation{margin-top:16px;padding-top:13px;border-top:1px solid #47736a;display:grid;align-items:center;grid-template-columns:1fr auto 1fr auto 1fr;gap:6px}
.equation div{text-align:center}
.equation span{display:block;color:#c1d9d3;font-size:12px}
.equation b{font-size:clamp(18px,1.7vw,23px);font-weight:550}
.equation i{font-style:normal;color:#b1d6c6}
.explore{grid-area:route}
.nav{margin-top:12px;gap:5px}
.nav button{padding:5px 10px}
.nav select{min-width:110px}
#jump{margin-left:auto;color:var(--green)}
#diagram{display:block;width:100%;margin:12px 0 4px;background:#f5f7f3;border-radius:9px}
#route{display:flex;flex-direction:column;gap:3px;margin:7px 0 9px}
#route button{display:grid;grid-template-columns:20px auto 26px;gap:6px;align-items:center;border:1px solid transparent;text-align:left;background:#f6f7f3;padding:3px 8px;font-size:13px;min-height:30px}
#route button[aria-pressed=true]{color:var(--green);background:var(--mint);border-color:#90b9aa}
#route button:hover{border-color:#9bb8ac}
#route b{font-size:13px;text-align:center;border-radius:5px;background:white;color:var(--ink)}
#route em{font-weight:400;font-style:normal;color:var(--muted)}
#detail{border-top:1px solid var(--edge);padding-top:12px;display:grid;grid-template-columns:1fr auto;align-items:center;gap:10px}
#detail p{font-size:14px;margin-top:3px}
#matrix{display:grid;gap:3px;grid-template-columns:repeat(3,29px);font-size:13px;text-align:center}
#matrix span,#matrix b{padding:4px 1px;border-radius:5px;background:#edf2ef}
#matrix span{background:none;color:var(--muted)}
#matrix .active{background:var(--green);color:white;outline:2px solid var(--green)}
#matrix:empty{display:none}
#leaf{font-size:14px;margin:10px 0;color:var(--green);font-weight:650}
.footnote{font-size:14px;margin:14px 0 0}
details{border-top:1px solid var(--edge);margin-top:15px;padding-top:10px;font-size:14px}
summary{cursor:pointer;color:var(--green);font-weight:650}
details p{margin:8px 0}
footer{padding-top:17px;font-size:14px}
footer p+p{margin-top:7px}
a{color:var(--green);text-underline-offset:2px}
@media(max-width:1030px){.board{grid-template-columns:1.1fr 1fr;gap:10px}.control{grid-template-columns:58px 1fr .45fr 62px;gap:6px}.control code,.num{font-size:13px}.card{padding:15px}#jump{margin-left:0}}
@media(max-width:840px){main{max-width:690px}.board{grid-template-areas:"result" "input" "route";grid-template-columns:1fr}.control{grid-template-columns:64px 1fr .7fr 68px}header small{font-size:10px}.identity{font-size:17px}#jump{margin-left:auto}.options button{min-height:36px}}
@media(max-width:485px){.control{grid-template-columns:58px minmax(122px,1fr) 66px;grid-template-rows:auto 8px;gap:5px 6px;padding:6px 0}
.bar{grid-column:2/4;grid-row:2;height:6px}.bar::before{top:-1px;height:8px}.num{grid-column:3;grid-row:1}
header small{max-width:120px}.toolbar button{font-size:13px;padding:6px 9px}.group{font-size:11px}
.card{padding:13px}.equation span{font-size:11px}.equation{gap:3px}#jump{margin-left:0}.score{gap:9px}
#route button{font-size:12px;padding:5px;line-height:1.35}.nav button{padding:5px 9px}.legend{gap:5px 9px}
#detail{gap:6px}#matrix{grid-template-columns:repeat(3,24px)}}
</style>
</head>
<body>
<main>
<header>
<div class="identity"><svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true"><path d="M16 5V11L7 17V26M16 11L25 17V26M7 17L15 25" stroke="#006451" stroke-width="2.3" fill="none"/><g fill="#006451"><circle cx="16" cy="5" r="4"/><circle cx="7" cy="26" r="3.5"/><circle cx="25" cy="26" r="3.5"/></g><circle cx="15" cy="25" r="3.5" fill="#b55031"/></svg>CanopyBoost</div>
<small>Опыт 243 &nbsp; / &nbsp; SGEMM</small>
</header>
<h1>Уложится ли ядро в 100 мс?</h1>
<p class="intro">Измените параметры умножения двух матриц 2048 × 2048. Обученная модель оценит вероятность того, что медиана четырёх замеров времени на одной машине не превысит 100 мс.</p>
<div id="presets" class="toolbar" role="group" aria-label="Искусственные примеры"></div>
<noscript>Для расчёта прогноза в браузере нужен JavaScript.</noscript>
<section class="board">
<section class="card summary" aria-label="Оценка модели">
<div class="between"><div class="tag">Вероятность уложиться</div><div class="sub" id="count"></div></div>
<div class="score" aria-live="polite" aria-atomic="true"><span id="prob"></span><span id="delta"></span></div>
<div class="meter" aria-hidden="true"><div id="fill"></div><i id="marker"></i></div>
<div class="between sub"><span>0 %</span><strong id="refprob"></strong><span>100 %</span></div>
<div class="equation" aria-label="Разложение логита">
<div><span>Логит опоры</span><b id="baseline"></b></div><i>+</i>
<div><span>Сумма вкладов</span><b id="shift"></b></div><i>=</i>
<div><span>Логит выбора</span><b id="logit"></b></div>
</div>
</section>
<section class="card input">
<h2>Параметры и вклады Шепли</h2>
<p class="footnote">Подчёркнуты значения фиксированной опоры. Справа показан вклад каждого параметра в изменение логита всего ансамбля.</p>
<div class="legend"><span><i class="dot minus"></i>Снижение</span><span><i class="dot"></i>Повышение</span><span id="scale"></span></div>
<div id="controls"></div>
<p class="footnote">Отдельные значения взяты из допустимых диапазонов. Их сочетание может нарушать ограничения ядра. Страница не проверяет совместимость и не запускает код на видеокарте.</p>
<details>
<summary>Что означают числа</summary>
<p>Логит равен натуральному логарифму отношения вероятности успеха к вероятности неудачи. Опора задаёт одну исходную конфигурацию. При выборе опоры все вклады равны нулю.</p>
<p>Точный вклад Шепли равен среднему изменению логита при замене одного параметра опоры во всех возможных порядках замены. Здесь он вычисляется по совместимым ветвям деревьев. Промежуточные сочетания параметров тоже могут оказаться недопустимыми.</p>
<p>Указанные числа объясняют прогноз модели. Они не показывают изменение времени в миллисекундах или причинный эффект настройки. Расхождения в последней цифре возможны из-за округления.</p>
</details>
</section>
<section class="card explore">
<h2>По ветвям дерева</h2>
<div class="nav">
<button type="button" id="prev" aria-label="Предыдущее дерево">←</button>
<select id="tree" aria-label="Номер дерева"></select>
<button type="button" id="next" aria-label="Следующее дерево">→</button>
<button type="button" id="jump" title="Следующее дерево с XOR на выбранном пути">Найти XOR</button>
</div>
<svg id="diagram" viewBox="0 0 500 141" role="img" aria-label="Схема дерева с путями выбранной конфигурации и опоры"></svg>
<div class="between sub"><span style="color:#006451">● Выбор <b id="currentLeaf"></b></span><span style="color:#914319">┄ Опора <b id="refLeaf"></b></span></div>
<p class="footnote">Это приращения логита от одного дерева. Выберите условие на зелёном пути. Цифра справа указывает ветвь.</p>
<div id="route" role="group" aria-label="Условия на пути выбора"></div>
<div id="detail"><div><b id="kind"></b><p id="condition"></p><p class="muted" id="explain"></p></div><div id="matrix"></div></div>
<div id="leaf"></div>
</section>
</section>
<footer>
<p><strong>Границы примера.</strong> Примеры составлены вручную. Модель обучена на 193 280 конфигурациях SGEMM в исследовании 243. Из исходных времён получена двоичная цель. Данные собраны на одной машине, перенос на другое оборудование не проверялся.</p>
<p><a href="https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance">UCI · SGEMM GPU kernel performance</a> · E. Paredes, R. Ballester-Ripoll (2017) · <a href="https://doi.org/10.24432/C5MK70">DOI 10.24432/C5MK70</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>
</footer>
</main>
<script type="application/json" id="weights">@@DATA@@</script>
<script id="engine">@@ENGINE@@</script>
<script id="ui">
"use strict";
const $=s=>document.getElementById(s);
const M=JSON.parse($("weights").textContent), C=engine(M);
const {trees,names,levels,examples}=M, {ref,trace,predict,origins}=C;
const fmt=(x,n=3)=>Math.abs(x).toFixed(n).replace(".",",");
const signed=(x,n=3)=>(Math.abs(x)<.5*10**(-n)?"":x<0?"−":"+")+fmt(x,n);
const regular=(x,n=3)=>(x<-.5*10**(-n)?"−":"")+fmt(x,n);
function pct(p){
  if(p<.0001) return "< 0,01 %";
  if(p>.9999) return "> 99,99 %";
  return fmt(100*p,2)+" %";
}
const prob0=C.logistic(C.base);
const initial=[16,64,16,16,8,16,8,2,1,1,0,0,0,0];
const cases=[{x:ref,label:"К опоре"},{x:initial,label:"Стартовый пример"},
             ...examples.slice(1).map((e,j)=>({x:e.x,label:"Пример "+(j+1)}))];
let x=initial.slice(), t=25, picked=0, result, track;
$("count").textContent=trees.length+" деревьев";
$("presets").innerHTML=cases.map((z,i)=>'<button data-case="'+i+'">'+z.label+'</button>').join("");
$("tree").innerHTML=trees.map((_,i)=>'<option value="'+i+'">Дерево '+(i+1)+'</option>').join("");
const headings={0:"Размеры блока",3:"Потоки и локальная память",7:"Развёртка цикла и векторы",10:"Шаг доступа и кэширование"};
const tips=["Размер блока по M","Размер блока по N","Размер блока по K","Размер рабочей группы по M","Размер рабочей группы по N","Локальная память для A","Локальная память для B","Коэффициент развёртки цикла","Ширина вектора по M","Ширина вектора по N","Шаг доступа по M","Шаг доступа по N","Кэширование блока A","Кэширование блока B"];
$("controls").innerHTML=names.map((name,j)=>{
  const title=headings[j]?'<div class="group">'+headings[j]+'</div>':"";
  const buttons=levels[j].map(v=>'<button data-j="'+j+'" data-v="'+v+'" class="'+(v===ref[j]?"ref":"")+'" aria-label="'+name+' '+v+(v===ref[j]?", опора":"")+'">'+v+'</button>').join("");
  return title+'<div class="control"><code title="'+tips[j]+'">'+name+'</code><div class="options" role="group" aria-label="'+tips[j]+'">'+buttons+'</div><div class="bar" aria-hidden="true"><i id="bar'+j+'"></i></div><span class="num" id="phi'+j+'"></span></div>';
}).join("");
function refresh() {
  result=predict(x);
  const {p,phi,base,raw}=result;
  $("prob").textContent=pct(p);
  const diff=(p-prob0)*100;
  $("delta").textContent=(diff!==0&&Math.abs(diff)<.005?(diff>0?"+":"−")+"< 0,01":signed(diff,2))+" п. п.";
  $("delta").title="Изменение вероятности относительно опоры в процентных пунктах";
  $("fill").style.width=p*100+"%";
  $("marker").style.left=prob0*100+"%";
  $("refprob").textContent="Опора "+pct(prob0);
  $("baseline").textContent=regular(base);
  const shift=phi.reduce((s,v)=>s+v,0);
  $("shift").textContent=regular(shift);
  $("logit").textContent=regular(raw);
  const peak=Math.max(...phi.map(Math.abs)), scale=Math.max(.1,Math.ceil(peak*10)/10);
  $("scale").textContent="Шкала ±"+fmt(scale,1);
  document.querySelectorAll("[data-case]").forEach(b=>b.setAttribute("aria-pressed",cases[b.dataset.case].x.every((v,j)=>x[j]===v)));
  document.querySelectorAll("[data-j]").forEach(b=>b.setAttribute("aria-pressed",x[b.dataset.j]===Number(b.dataset.v)));
  phi.forEach((v,j)=>{
    const el=$("phi"+j), bar=$("bar"+j);
    el.textContent=v!==0&&Math.abs(v)<.0005?(v<0?"−":"+")+"<0,001":signed(v);
    el.title=regular(v,9);
    el.className="num "+(v<0?"neg":v>0?"pos":"muted");
    bar.style.background=v<0?"var(--rust)":"var(--green)";
    bar.style.left=(50+50*Math.min(0,v)/scale)+"%";
    bar.style.width=50*Math.abs(v)/scale+"%";
  });
  showTree(t);
}
function displayRule(z) {
  const {j,a,l,b,mask}=z;
  if(mask===12) return names[j]+" > "+a;
  if(mask===6) return names[j]+" > "+a+" XOR "+names[l]+" > "+b;
  return names[j]+(mask>2?" > ":" ≤ ")+a+" и "+names[l]+((mask&10)?" > ":" ≤ ")+b;
}
function diagram() {
  const tree=trees[t], xy=[], d=Math.floor(Math.log2(tree.length));
  let lines="", nodes="";
  for(let i=0;i<tree.length;i++){
    if(tree[i]===null) continue;
    const h=Math.floor(Math.log2(i+1)), w=2**h;
    const cx=6+488*(i+1.5-w)/w, cy=9+122*h/Math.max(1,d);
    xy[i]=[cx.toFixed(2),cy.toFixed(2)].join(",");
    if(i) lines+="M"+xy[(i-1)>>1]+"L"+xy[i];
    if(typeof tree[i]==="number") nodes+='<circle cx="'+cx+'" cy="'+cy+'" r="1.25"/>';
  }
  const route=tr=>tr.path.map(z=>xy[z.i]).concat([xy[tr.leaf]]).join(" ");
  const point=xy[track.path[picked]?.i??track.leaf].split(",");
  const mark=(tr,color)=>'<circle cx="'+xy[tr.leaf].split(",")[0]+'" cy="'+xy[tr.leaf].split(",")[1]+'" r="4" fill="'+color+'"/>';
  $("diagram").innerHTML='<path d="'+lines+'" fill="none" stroke="#c3cec6" stroke-width="1"/><g fill="#a3b8ad">'+nodes+'</g>'+
    '<polyline points="'+route(track)+'" stroke="#087159" stroke-width="3.4" fill="none"/>'+
    '<polyline points="'+route(origins[t])+'" stroke="#b95226" stroke-width="2" stroke-dasharray="4 3" fill="none"/>'+
    mark(origins[t],"#b95226")+mark(track,"#087159")+
    '<circle cx="'+point[0]+'" cy="'+point[1]+'" r="6" fill="white" stroke="#005c49" stroke-width="3"/>';
}
function inspect(index) {
  picked=index;
  const z=track.path[picked];
  document.querySelectorAll("[data-step]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.step)===picked));
  diagram();
  if(!z) {
    $("kind").textContent="Дерево без разреза";
    for(const id of ["condition","explain","matrix"]) $(id).textContent="";
    return;
  }
  const {j,a,l,b,u,v,mask}=z;
  const test=(j,a,r)=>names[j]+" = "+x[j]+(r?" > ":" ≤ ")+a;
  $("kind").textContent=mask===12?"Один порог":mask===6?"XOR · исключающее ИЛИ":"Один угол из четырёх";
  $("condition").textContent=mask===12?test(j,a,u):test(j,a,u)+", "+test(l,b,v);
  $("explain").textContent=mask===12?"Ветвь 1 выбирается при превышении порога.":(mask===6?"Ветвь 1 выбирается, когда превышен ровно один порог. ":"Ветвь 1 соответствует выделенному сочетанию. ")+"Строки и столбцы показывают превышение первого и второго порогов.";
  let cells="";
  if(mask!==12) {
    cells="<span>↓→</span><span>0</span><span>1</span>";
    for(let s=0;s<2;s++){
      cells+="<span>"+s+"</span>";
      for(let r=0;r<2;r++) cells+='<b class="'+(s===u&&r===v?"active":"")+'">'+((mask>>(2*s+r))&1)+'</b>';
    }
  }
  $("matrix").innerHTML=cells;
}
function showTree(next) {
  if(!Number.isInteger(next)||next<0||next>=trees.length) throw RangeError("Номер дерева");
  const old=track?.path[picked]?.i, keep=next===t;
  t=next;
  $("tree").value=String(t);
  track=trace(x,t);
  const path=track.path;
  $("route").innerHTML=path.map((z,i)=>'<button data-step="'+i+'"><em>'+(i+1)+'</em><span>'+displayRule(z)+'</span><b>'+z.branch+'</b></button>').join("");
  $("currentLeaf").textContent=signed(track.value,4);
  $("refLeaf").textContent=signed(origins[t].value,4);
  $("leaf").textContent="Разность для этого дерева "+signed(track.value-origins[t].value,4);
  const prev=keep?path.findIndex(z=>z.i===old):-1;
  const firstXor=path.findIndex(z=>z.mask===6), firstPair=path.findIndex(z=>z.mask!==12);
  inspect(prev>=0?prev:firstXor>=0?firstXor:Math.max(0,firstPair));
  $("jump").disabled=!trees.some((_,i)=>trace(x,i).path.some(z=>z.mask===6));
}
function change(values) {
  if(!Array.isArray(values)||values.length!==names.length||!levels.every((vs,j)=>vs.includes(values[j]))) throw RangeError("Параметры");
  x=values.slice();
  refresh();
}
$("presets").onclick=e=>{
  const b=e.target.closest("[data-case]");
  if(b) {t=25; track=null; change(cases[b.dataset.case].x);}
};
$("controls").onclick=e=>{
  const b=e.target.closest("[data-j]");
  if(b){x[b.dataset.j]=Number(b.dataset.v);refresh();}
};
$("route").onclick=e=>{
  const b=e.target.closest("[data-step]");
  if(b) inspect(+b.dataset.step);
};
$("tree").onchange=e=>showTree(+e.target.value);
$("prev").onclick=()=>showTree((t+trees.length-1)%trees.length);
$("next").onclick=()=>showTree((t+1)%trees.length);
$("jump").onclick=()=>{
  for(let q=1;q<=trees.length;q++){
    const u=(t+q)%trees.length;
    const i=trace(x,u).path.findIndex(z=>z.mask===6);
    if(i>=0){showTree(u);inspect(i);return;}
  }
};
window.canopy=Object.freeze({predict,trace,setValues:change,setTree:showTree,examples,
  state:()=>({...result,x:x.slice(),t,phi:result.phi.slice()})});
refresh();
</script>
</body>
</html>
"""


def render() -> bytes:
    data = json.dumps(_read_model(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("@@ENGINE@@", ENGINE).replace("@@DATA@@", data.replace("<", r"\u003c")).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Write the HTML instead of checking it")
    args = parser.parse_args()
    content = render()
    if args.build:
        OUTPUT.write_bytes(content)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != content:
        raise SystemExit("Canopy.html is missing or stale. Rebuild with --build")
    print(f"{OUTPUT.name} {'built' if args.build else 'verified'}, {len(content):,} bytes")


if __name__ == "__main__":
    main()
