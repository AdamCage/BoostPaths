"""Generate or check the offline illustration of ordered tuple weighting."""
from argparse import ArgumentParser
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[2] / "results/242/Tuples.html"


def _sliders() -> str:
    rows = []
    for i, y in enumerate((1, 0, 1)):
        cells = []
        for j, path in enumerate("ABC"):
            key = f"z{i}{j}"
            cells.append(
                f'<td id="cell{key}"><output id="v{key}" for="{key}"></output>'
                f'<input id="{key}" aria-label="Логит пути {path}, строка {i + 1}, класс {y}" '
                f'type="range" min="-6" max="6" step="any"></td>'
            )
        rows.append(f'<tr><th scope="row">{i + 1}<small>y = {y}</small></th>{"".join(cells)}</tr>')
    return "\n".join(rows)


def render() -> bytes:
    return PAGE.replace("@@SLIDERS@@", _sliders()).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Как пути дополняют друг друга · BoostPaths 242</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e3e;--muted:#415b69;--line:#c8d7dc;--teal:#086654;--rust:#954225;
 --wash:#e7f2ef;--paper:#f8f8f4;--A:#087560;--B:#42649a;--C:#ac512b}
body{margin:0 auto;max-width:1230px;padding:30px clamp(15px,4vw,50px) 42px;
 background:var(--paper);font:17px/1.49 "Segoe UI",Arial,sans-serif;
 color:var(--ink);font-variant-numeric:tabular-nums}
header,footer,.row,.toolbar,.switch,.strip,.legend,.examples{display:flex;align-items:center}
header,footer,.row{justify-content:space-between;gap:12px}
header,.key{font-size:12px;font-weight:650;letter-spacing:1.55px;color:var(--teal);text-transform:uppercase}
header{border-bottom:2px solid;padding-bottom:11px;font-size:13px}
header span:last-child{text-align:right}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;font-weight:400;line-height:1.13}
h1{font-size:clamp(35px,4.6vw,61px);letter-spacing:-.03em;margin:23px 0 12px}
h2{font-size:clamp(25px,2.4vw,32px);margin:7px 0 14px}
h3{font-size:23px;margin:0 0 9px}
p{margin:0}p+p{margin-top:11px}
.intro{max-width:83ch;font-size:clamp(17px,1.7vw,21px);line-height:1.4;color:var(--muted)}
strong{color:var(--teal)}
button,input,summary{font:inherit;cursor:pointer}
button{border:1px solid #aebfbe;color:var(--ink);background:transparent;
 font-size:15px;line-height:1.2;font-weight:600;min-height:42px;padding:8px 13px;border-radius:7px}
button:hover{background:#e2eeeb}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}
:focus-visible{outline:3px solid #aa502e;outline-offset:3px}
.toolbar{gap:7px;flex-wrap:wrap;margin:23px 0 17px}
.toolbar button:last-child{margin-left:auto;border-color:transparent;text-decoration:underline;
 text-underline-offset:4px;color:var(--muted)}
.board,.bottom{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:14px;background:white}
.panel{min-width:0;padding:clamp(18px,2.1vw,29px)}
.result{border-left:1px solid var(--line);background:#eff6f4;border-radius:0 14px 14px 0}
table{width:100%;border-collapse:collapse;font-size:15px}
th{font-weight:600}
td,th{text-align:center}
th:first-child{text-align:left}
.matrix{border-spacing:4px;border-collapse:separate;table-layout:fixed;margin:0 -4px 5px;width:calc(100% + 8px)}
.matrix th:first-child{width:68px}
.matrix th{font-size:15px}
.matrix th small{display:block;color:var(--muted);font-size:13px;font-weight:500;white-space:nowrap}
.matrix td{padding:6px 9px 3px;border-radius:6px;background:#edf1f0}
.matrix .correct{background:#e1f1eb;color:var(--teal)}
.matrix .error{background:#fae3d8;color:var(--rust)}
.matrix output{font-size:18px;font-weight:650}
.matrix tfoot td{background:transparent;font-weight:600;padding:5px 0;font-size:16px}
.matrix tfoot th{font-size:14px}
input{display:block;width:100%;margin:0;accent-color:var(--teal);height:27px}
.error input{accent-color:var(--rust)}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;margin:0 6px 1px 0;vertical-align:middle}
.A{background:var(--A)}.B{background:var(--B)}.C{background:var(--C)}
.note,.line,small,footer{font-size:15px;color:var(--muted)}
.note{line-height:1.43}
.slackBox{margin-top:15px;border-top:1px solid var(--line);padding-top:13px}
.slackBox label{font-size:16px;font-weight:600}
#vslack{font-weight:650;color:var(--teal)}
.switch{gap:2px;background:#dae8e5;border-radius:8px;padding:3px}
.switch button{min-width:43px;min-height:35px;border:0;padding:6px 10px}
.result h2{margin-bottom:0}
.hero{display:flex;align-items:center;gap:20px;flex-wrap:wrap;row-gap:2px;margin:12px 0 11px}
#loss{color:var(--teal);font:normal clamp(40px,4.4vw,59px)/1.08 Georgia,serif;letter-spacing:-.035em}
.hero .note{font-size:14px}
.hero b{display:block;font-size:19px;color:var(--ink)}
.line{padding-top:9px;border-top:1px solid #c5dcd5}
.line b{color:var(--ink)}
.chart{margin:17px 0 12px}
.legend,.weights{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}
.legend{font-size:15px}
.weights{font-size:clamp(17px,1.7vw,22px);font-weight:650}
.strip{height:17px;border-radius:5px;overflow:hidden;margin:6px 0 9px;background:#d3dede}
.strip i{height:100%;display:block}
.comparison{margin-top:8px}
.comparison th,.comparison td{padding:5px 7px;font-size:14px;text-align:right}
.comparison td:first-child,.comparison th:first-child{text-align:center}
.comparison th{font-weight:550;color:var(--muted)}
.comparison .active{background:#dcece7;color:var(--teal);font-weight:650}
#insight{color:var(--teal);font-size:16px;font-weight:550;margin-top:12px}
.section{margin:33px 0 15px}
.section h2{margin:0 0 9px}
.section p{max-width:86ch}
.bottom{grid-template-columns:1.15fr 1fr}
.bagpanel{border-right:1px solid var(--line)}
.baglist{margin-top:12px}
.baglist th,.baglist td{padding:5px 4px;border-bottom:1px solid #e1e9e9;font-size:14px;text-align:right}
.baglist th:first-child,.baglist td:first-child{text-align:left}
.baglist th{color:var(--muted)}
.baglist button{font:600 15px/1.15 Consolas,monospace;padding:4px 7px;min-height:31px;min-width:56px}
.baglist td:last-child{min-width:84px}
.baglist tr.pick{background:#e9f4f0}
.bar{display:block;width:100%;height:4px;background:#e1e9e8;border-radius:3px;overflow:hidden;margin-top:3px}
.bar i{display:block;height:100%;background:#167660}
#more{margin-top:15px;font-size:14px;min-height:38px}
[hidden]{display:none!important}
.examples{gap:5px;flex-wrap:wrap;margin:16px 0}
.examples code{background:#eaf1f3;padding:4px 7px;border-radius:5px;font:600 15px/1.35 Consolas,monospace}
#detail{margin-top:12px;font-size:16px}
.totals{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:16px}
.totals div{border-top:1px solid var(--line);padding-top:10px;font-size:14px;color:var(--muted)}
.totals b{font-size:22px;display:block;color:var(--ink)}
.contribution{background:var(--wash);padding:13px 15px;border-radius:7px;font-size:15px;margin-top:16px}
.limit{border-left:4px solid var(--rust);padding:2px 0 2px 15px;margin:25px 0;font-size:16px}
.limit b{color:var(--rust)}
details{padding:14px 0;border-block:1px solid var(--line)}
summary{font-size:18px;color:var(--teal);font-weight:650}
details p{max-width:90ch;margin:12px 0}
.eq{font:19px/1.5 Georgia,serif;color:var(--teal)}
footer{font-size:14px;margin-top:17px;flex-wrap:wrap}
.mobile{display:none}
@media(max-width:980px){
 .panel{padding:17px}.matrix td{padding-inline:6px}
 .comparison th,.comparison td{padding-inline:4px}
 .toolbar button:last-child{margin-left:0}
 .switch button{min-width:37px}
 .key{letter-spacing:1px}.baglist td:last-child{min-width:60px}
 .matrix th:first-child{width:61px}
}
@media(max-width:820px){
 body{padding-top:18px;font-size:16px}
 .board,.bottom{display:block}
 .result{border-left:0;border-top:1px solid var(--line);border-radius:0 0 14px 14px}
 .bagpanel{border-right:0;border-bottom:1px solid var(--line)}
 .matrix input{height:32px}
 header{font-size:11px;letter-spacing:1px}
 .toolbar{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:17px 0 9px}
 .toolbar button{font-size:14px;padding:7px 3px;min-height:44px}
 .mobile{display:flex;justify-content:space-between;background:var(--paper);z-index:3;gap:9px;
  font-size:14px;padding:9px 0;margin-bottom:8px;color:var(--teal);border-block:1px solid var(--line)}
 .section{margin-top:24px}
 .comparison th,.comparison td{padding:6px 5px;font-size:14px}
 .baglist td,.baglist th{padding:5px 3px}
 .baglist button{min-height:36px}
}
@media(max-width:820px) and (min-height:540px){.mobile{position:sticky;top:0}}
@media(max-width:475px){
 .panel{padding:15px 11px}
 .matrix th:first-child{width:53px}
 .matrix td{padding:4px 3px 1px}
 .matrix th,.matrix tfoot th{font-size:12px}
 .matrix tfoot td,.comparison th,.comparison td{font-size:13px}
 .matrix output{font-size:16px}
 .matrix{border-spacing:3px}
 .comparison th,.comparison td{padding:6px 2px}
 .baglist{letter-spacing:-.2px}
 .baglist th,.baglist td{font-size:12px;padding:4px 2px}
 .baglist td:last-child{min-width:48px}
 .baglist button{font-size:14px;min-width:43px;padding:6px 4px}
 .key{font-size:11px}.row{gap:6px}.switch button{min-width:35px}
 .legend,.note,.line{font-size:14px}
 .slackBox label,.hero .note{font-size:14px}
 .hero{column-gap:13px}
}
@media print{.toolbar,.mobile{display:none}body{padding:5px}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><span>BoostPaths</span><span>Исследование 242 · Механизм</span></header>
<main>
<h1>Когда ошибки компенсируют друг друга</h1>
<p class="intro">Два пути могут ошибаться одинаково часто и по-разному влиять на ансамбль.
В первых двух примерах <strong>потери отдельных путей совпадают</strong>. Меняется только то, на каких строках ошибается путь B.</p>
<noscript>Включите JavaScript в браузере для работы с примером.</noscript>
<div class="toolbar" role="group" aria-label="Примеры">
 <button data-preset="complement">Ошибки на разных строках</button>
 <button data-preset="similar">Ошибки на одной строке</button>
 <button data-preset="equal">Одинаковые пути</button>
 <button data-preset="reset">Вернуть исходные</button>
</div>
<div class="mobile" aria-hidden="true"><b id="mini"></b><span id="miniLimit"></span></div>
<div class="board">
 <section class="panel">
  <div class="key">01 · Внутренняя проверка</div>
  <h2>Три строки, три пути</h2>
  <table class="matrix" aria-label="Логиты по строкам и путям">
   <thead><tr><th scope="col">Строка</th><th scope="col"><i class="dot A"></i>A</th>
   <th scope="col"><i class="dot B"></i>B</th><th scope="col"><i class="dot C"></i>C</th></tr></thead>
   <tbody>@@SLIDERS@@</tbody>
   <tfoot><tr><th scope="row">Потеря</th><td id="s0"></td><td id="s1"></td><td id="s2"></td></tr></tfoot>
  </table>
  <p class="note">Двигайте ползунки логитов. Для класса 1 верное направление положительное, для класса 0 — отрицательное. Рыжим отмечены ошибки.</p>
  <div class="slackBox">
   <div class="row"><label for="slack">Допуск к лучшей потере</label><output id="vslack" for="slack"></output></div>
   <input type="range" id="slack" min="0" max="0.5" step="0.0005" value="0.015">
   <p class="note" id="budget"></p>
  </div>
 </section>
 <section class="panel result">
  <div class="row"><div class="key">02 · Длина кортежа k</div>
   <div class="switch" role="group" aria-label="Длина кортежа">
    <button data-k="1">1</button><button data-k="2">2</button><button data-k="4">4</button>
   </div>
  </div>
  <h2>Потеря смеси логитов</h2>
  <div class="hero"><output id="loss"></output>
   <div class="note">Лучший путь<b id="best"></b></div></div>
  <div class="line row"><span>Средняя потеря кортежа</span><b id="expected"></b></div>
  <div class="line row"><span>Верхний предел</span><b id="ceiling"></b></div>
  <div class="chart">
   <div class="legend"><span><i class="dot A"></i>Путь A</span><span><i class="dot B"></i>Путь B</span><span><i class="dot C"></i>Путь C</span></div>
   <div class="strip" aria-hidden="true"><i id="bar0" class="A"></i><i id="bar1" class="B"></i><i id="bar2" class="C"></i></div>
   <div class="weights"><span id="w0"></span><span id="w1"></span><span id="w2"></span></div>
  </div>
  <table class="comparison" aria-label="Веса и потери для трёх длин">
   <thead><tr><th>k</th><th>Вес A</th><th>Вес B</th><th>Вес C</th><th>Потеря</th></tr></thead>
   <tbody id="comparison"></tbody>
  </table>
  <p id="insight" aria-live="polite"></p>
 </section>
</div>
<section class="section">
 <h2>Почему важно считать перестановки</h2>
 <p>У четвёрки AAAA один порядок, а у AABC их двенадцать. Каждый кортеж даёт среднее логитов его членов. Перестановки дают один прогноз, поэтому в таблице они объединены, а их вероятности сложены.</p>
</section>
<div class="bottom">
 <section class="panel bagpanel">
  <div class="key" id="countLabel"></div>
  <p class="note">Выберите состав. Столбцы «До» и «После» показывают его вероятность до и после учёта потерь.</p>
  <table class="baglist" aria-label="Составы по убыванию вероятности после взвешивания">
   <thead><tr><th>Состав</th><th>Порядков</th><th>До</th><th>Потеря</th><th>После</th></tr></thead>
   <tbody id="bags"></tbody>
  </table>
  <button id="more" aria-controls="bags" aria-expanded="false">Все составы</button>
 </section>
 <section class="panel">
  <div class="key">03 · От состава к весам</div>
  <h2 id="selected"></h2>
  <div class="examples" id="orders"></div>
  <p id="detail"></p>
  <div class="totals">
   <div>До взвешивания<b id="prior"></b></div>
   <div>После взвешивания<b id="posterior"></b></div>
  </div>
  <p class="contribution" id="contribution"></p>
  <p class="note" id="tilt"></p>
 </section>
</div>
<p class="limit"><b>Гарантия действует до переобучения.</b> На исходных проверочных строках потеря смеси не превышает средней потери кортежа, а та укладывается в предел. После полной подгонки, групповой коррекции или перехода к новым данным это соотношение с прежним пределом может нарушиться.</p>
<details>
 <summary>Как вычисляются веса</summary>
 <p>В этом учебном примере три пути и произвольный допуск. В исследовании 242 шесть путей и допуск max(0,0005, 1,5 / n), где n — число проверочных строк. Для четвёрок в исследовании 1296 порядков и 126 составов.</p>
 <p>Каждый состав задаёт доли путей r. Его потеря L(r) — среднее по строкам от log(1 + exp((1 − 2y) z)), где z — логит строки после усреднения по составу. Наибольшую энтропию среди допустимых распределений на упорядоченных кортежах даёт правило</p>
 <p class="eq">Q(r) ∝ m(r) exp(−β L(r)), &nbsp; w = Σ Q(r) r.</p>
 <p>Кратность m(r) равна числу перестановок с учётом повторов. Подбираем наименьшее β ≥ 0, при котором средняя потеря укладывается в предел. Когда допустимы только минимизаторы, их вероятности пропорциональны кратности. При β = 0 все порядки равновероятны.</p>
 <p>Из выпуклости логистической потери следует цепочка для текущих логитов</p>
 <p class="eq">L(w) ≤ Σ Q(r) L(r) ≤ Σ wᵢ Lᵢ</p>
 <p class="eq" id="chain"></p>
 <p>Предел накладывается на средний член. Потеря отдельного состава может превышать предел. Максимизируется энтропия кортежей. С ростом k улучшение прогноза не гарантировано.</p>
</details>
</main>
<footer><span>BoostPaths · 242</span><span>Условный пример без обучения на данных</span></footer>
<script>
"use strict";
(() => {
 const $=id=>document.getElementById(id);
 const keys="ABC", y=[1,0,1], lengths=[1,2,4];
 const scenarios={
   complement:[[-1.8,3.6,1],[-2.8,1.8,-1],[3.6,2.8,1]],
   similar:[[-1.8,-1.8,1],[-2.8,-3.6,-1],[3.6,2.8,1]],
   equal:[[1,1,1],[-1,-1,-1],[1,1,1]]
 };
 const initial={z:scenarios.complement,k:4,slack:.015};
 let state=initial, selected="AABC", expanded=false, scenario="complement", current;
 const sum=a=>a.reduce((x,v)=>x+v,0);
 const dot=(a,b)=>sum(a.map((x,j)=>x*b[j]));
 const unit=(array,i)=>array.map((_,j)=>Number(j===i));
 const fmt=(x,k=4)=>x.toFixed(k).replace(".",",").replace("-","−");
 const pct=(x,k=1)=>x>0 && x*100<.5*10**(-k)?"< "+fmt(10**(-k),k)+" %":fmt(x*100,k)+" %";
 const write=(id,value)=>{$(id).textContent=value};
 function validate({z,k,slack}){
   if(!lengths.includes(k)||!Number.isFinite(slack)||slack<0||slack>.5||
      !Array.isArray(z)||z.length!==3||!z.every(row=>Array.isArray(row)&&row.length===3&&
        row.every(v=>Number.isFinite(v)&&Math.abs(v)<=6))) throw new RangeError("Недопустимые параметры");
   return {z:z.map(row=>row.slice()),k,slack};
 }
 function classes(k){
   const byName=new Map();
   for(let j=0;j<3**k;j++){
     let order="",index=j;
     const count=[0,0,0];
     for(let i=0;i<k;i++){const c=index%3; count[c]++;order=keys[c]+order;index=Math.floor(index/3)}
     const id=[...order].sort().join("");
     if(!byName.has(id)) byName.set(id,{id,count,freq:count.map(c=>c/k),orders:[]});
     byName.get(id).orders.push(order);
   }
   return [...byName.values()].map(b=>({...b,mult:b.orders.length,prior:b.orders.length/3**k}));
 }
 function calc(options={}){
   const {z,k,slack}=validate({...initial,...options});
   const lossAt=w=>sum(z.map((row,i)=>Math.log1p(Math.exp((1-2*y[i])*dot(row,w)))).sort((a,b)=>a-b))/3;
   const single=y.map((_,i)=>lossAt(unit(y,i)));
   const best=Math.min(...single),ceiling=best+slack;
   const bags=classes(k).map(b=>({...b,loss:lossAt(b.freq)}));
   const min=Math.min(...bags.map(b=>b.loss));
   const gap=bags.map(b=>b.loss-min);
   function law(beta){
     const a=bags.map((b,i)=>b.mult*(beta===Infinity?Number(gap[i]===0):Math.exp(-beta*gap[i])));
     const z=sum(a);
     return a.map(x=>x/z);
   }
   const accept=beta=>dot(law(beta),gap)<=ceiling-min;
   let beta=0;
   if(!accept(0)){
     if(ceiling===min) beta=Infinity;
     else {
       let low=0,high=1;
       while(!accept(high)) high*=2;
       for(let step=0;step<70;step++){
         const mid=(low+high)/2;
         if(accept(mid))high=mid;else low=mid;
       }
       beta=high;
     }
   }
   const q=law(beta);
   bags.forEach((b,i)=>{b.q=q[i]});
   const weights=y.map((_,i)=>sum(bags.map(b=>b.q*b.freq[i])));
   const expected=sum(bags.map(b=>b.q*b.loss)),loss=lossAt(weights),linear=dot(single,weights);
   const entropy=-sum(weights.map(w=>w?w*Math.log(w):0));
   const rate=-sum(bags.map(b=>b.q?b.q*(Math.log(b.q)-Math.log(b.mult)):0))/k;
   return {z,y:y.slice(),k,slack,single,best,ceiling,bags,weights,expected,loss,linear,beta,entropy,rate};
 }
 const cloneStats=()=>calc(state);
 function renderBags(){
   const {k,bags,beta}=current;
   const ordered=[...bags].sort((a,b)=>b.q-a.q||a.loss-b.loss||(a.id<b.id?-1:1));
   const target=ordered.find(b=>b.id===selected)||ordered[0];
   selected=target.id;
   const max=6,more=bags.length>max;
   const visible=expanded||!more?ordered:ordered.slice(0,max);
   if(!visible.includes(target))visible[visible.length-1]=target;
   write("countLabel","Порядков "+3**k+" · составов "+bags.length);
   $("more").hidden=!more;
   $("more").setAttribute("aria-expanded",String(expanded));
   write("more",expanded?"Свернуть таблицу":"Все составы ("+bags.length+")");
   $("bags").innerHTML=visible.map(b=>'<tr class="'+(b===target?"pick":"")+'"><td><button data-bag="'+b.id+
    '" aria-pressed="'+(b===target)+'">'+b.id+'</button></td><td>'+b.mult+'</td><td>'+pct(b.prior)+
    '</td><td>'+fmt(b.loss)+'</td><td>'+pct(b.q)+'<span class="bar"><i style="width:'+100*b.q+
    '%"></i></span></td></tr>').join("");
   for(const button of document.querySelectorAll("[data-bag]"))button.addEventListener("click",()=>{
     selected=button.dataset.bag;renderBags();
     document.querySelector('[data-bag="'+selected+'"]').focus({preventScroll:true});
   });
   write("selected","Состав "+target.id);
   $("orders").innerHTML=target.orders.map(t=>"<code>"+t+"</code>").join("");
   write("detail",k===1?"В кортеже один путь. Каждый путь представлен один раз, все исходные вероятности равны.":
    "Для этого состава число разных порядков равно "+target.mult+". До учёта потерь каждый из "+3**k+
    " кортежей равновероятен. Вместе выбранные порядки получают "+target.mult+" / "+3**k+" общей массы.");
   write("prior",pct(target.prior,2));write("posterior",pct(target.q,2));
   const parts=target.count.map((c,i)=>c?keys[i]+"  "+pct(target.q*c/k,2):null).filter(Boolean);
   write("contribution","Делим вероятность состава между его участниками пропорционально числу повторов. Вклад в итоговые веса — "+
      parts.join(" · ")+". Складываем такие вклады по всем составам.");
   write("tilt",beta===Infinity?"При нулевом допуске здесь остаются только составы с наименьшей потерей.":
    beta===0?"Равномерное распределение по порядкам укладывается в предел. У всех путей одинаковые веса.":
    "Множитель β = "+fmt(beta,3)+". При равной кратности больше веса получает состав с меньшей потерей.");
 }
 function refresh(){
   const all=lengths.map(k=>calc({...state,k}));
   current=all.find(s=>s.k===state.k);
   const s=current;
   for(const button of document.querySelectorAll("[data-preset]"))
     button.setAttribute("aria-pressed",String(scenario===button.dataset.preset));
   for(const button of document.querySelectorAll("[data-k]"))
     button.setAttribute("aria-pressed",String(s.k===Number(button.dataset.k)));
   s.z.forEach((row,i)=>row.forEach((v,j)=>{
     const id="z"+i+j;
     $(id).value=v;
     const label=(v>0?"+":"")+fmt(v,2);
     write("v"+id,label);
     const ok=(2*y[i]-1)*v;
     $("cell"+id).className=ok>0?"correct":ok<0?"error":"";
     $(id).setAttribute("aria-valuetext",label+(ok>0?" верное направление":ok<0?" ошибка":""));
   }));
   $("slack").value=s.slack;write("vslack",fmt(s.slack));
   write("budget","Предел равен "+fmt(s.best)+" + "+fmt(s.slack)+" = "+fmt(s.ceiling)+".");
   s.weights.forEach((w,i)=>{
     write("s"+i,fmt(s.single[i]));write("w"+i,pct(w));
     $("bar"+i).style.width=w*100+"%";
   });
   for(const key of ["best","expected","loss","ceiling"])write(key,fmt(s[key]));
   write("mini","Смесь "+fmt(s.loss));write("miniLimit","Предел "+fmt(s.ceiling));
   $("comparison").innerHTML=all.map(t=>'<tr class="'+(s===t?"active":"")+'"><td>'+t.k+
      '</td>'+t.weights.map(w=>'<td>'+pct(w)+'</td>').join("")+'<td>'+fmt(t.loss)+'</td></tr>').join("");
   const delta=s.loss-all[0].loss;
   write("insight",scenario==="equal"?"Все прогнозы совпадают. Длина кортежа не меняет потерю смеси.":
     s.k===1?"При k = 1 веса зависят только от потерь отдельных путей. Переключите первые два примера и сравните веса.":
     Math.abs(delta)<.00005?"На этих строках потеря смеси совпадает с вариантом k = 1 до четырёх знаков.":
     "При k = "+s.k+" потеря смеси на "+fmt(Math.abs(delta))+(delta<0?" ниже":" выше")+
       ", чем при k = 1. В обоих случаях соблюдается один предел.");
   write("chain",[s.loss,s.expected,s.linear].map(v=>fmt(v,6)).join(" ≤ "));
   renderBags();
 }
 function set(patch={}){
   const next=validate({...state,...patch});
   if(next.k!==state.k){expanded=false;selected={1:"C",2:"AB",4:"AABC"}[next.k]}
   if("z" in patch) scenario="";
   state=next;
   refresh();
   return cloneStats();
 }
 function preset(name){
   if(name==="reset"){state=initial;scenario="complement";expanded=false;selected="AABC"}
   else {
     if(!Object.hasOwn(scenarios,name))throw new RangeError("Неизвестный пример");
     state=validate({...state,z:scenarios[name]});scenario=name;
   }
   refresh();
   return cloneStats();
 }
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){
   const slider=$("z"+i+j);
   const change=v=>{
     const z=state.z.map(row=>row.slice());
     z[i][j]=Math.max(-6,Math.min(6,Math.round(v*20)/20));
     set({z});
   };
   slider.addEventListener("input",()=>change(Number(slider.value)));
   slider.addEventListener("keydown",ev=>{
     const dir={ArrowUp:1,ArrowRight:1,ArrowDown:-1,ArrowLeft:-1}[ev.key];
     if(dir){ev.preventDefault();change(state.z[i][j]+dir*(ev.shiftKey ? .5 : .05))}
   });
 }
 $("slack").addEventListener("input",()=>set({slack:Number($("slack").value)}));
 for(const b of document.querySelectorAll("[data-k]")) b.addEventListener("click",()=>set({k:Number(b.dataset.k)}));
 for(const b of document.querySelectorAll("[data-preset]")) b.addEventListener("click",()=>preset(b.dataset.preset));
 $("more").addEventListener("click",()=>{expanded=!expanded;renderBags()});
 function verify(){
   // Check the compressed law against the complete ordered space without touching the UI.
   let cases=0,orders=0;
   function near(a,b){
     if(!(Math.abs(a-b)<1e-10)) throw new Error("Проверка 242. "+a+" ≠ "+b);
   }
   for(const z of Object.values(scenarios)) for(const slack of [0,.0005,.015,.5]){
     let previous=0;
     for(const k of lengths){
       const s=calc({z,k,slack}), rows=[];
       const risk=f=>sum(z.map((r,i)=>Math.log(1+Math.exp(f(r)))-y[i]*f(r)))/3;
       function visit(ids){
         if(ids.length<k){
           for(let j=0;j<3;j++)visit([...ids,j]);
           return;
         }
         rows.push({ids,loss:risk(r=>sum(ids.map(j=>r[j]))/k)});
       }
       visit([]);
       const best=Math.min(...rows.map(t=>t.loss));
       const scores=rows.map(t=>s.beta===Infinity?Number(t.loss-best<1e-12):
           Math.exp(-s.beta*(t.loss-best)));
       const p=scores.map(v=>v/sum(scores));
       near(s.ceiling,Math.min(...[0,1,2].map(j=>risk(r=>r[j])))+slack);
       near(s.expected,sum(rows.map((t,i)=>p[i]*t.loss)));
       near(s.loss,risk(r=>r[0]*s.weights[0]+r[1]*s.weights[1]+r[2]*s.weights[2]));
       for(let j=0;j<3;j++) for(let a=0;a<k;a++)
         near(s.weights[j],sum(rows.map((t,i)=>t.ids[a]===j?p[i]:0)));
       near(s.rate,-sum(p.map(v=>v?v*Math.log(v):0))/k);
       if(s.beta>0)near(s.expected,s.ceiling);
       if(s.loss>s.expected+1e-12||s.expected>s.ceiling+1e-12||s.expected>s.linear+1e-12||
          s.rate+1e-12<previous||s.rate>s.entropy+1e-12)throw new Error("Нарушена граница 242");
       previous=s.rate;cases++;orders+=rows.length;
     }
   }
   return {ok:true,cases,orders};
 }
 window.demo242=Object.freeze({calc,set,preset,get:cloneStats,verify});
 refresh();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="generate the HTML file")
    args = parser.parse_args()
    content = render()
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(content)
    if not OUTPUT.is_file() or OUTPUT.read_bytes() != content:
        raise SystemExit("242 Tuples.html differs from render()")
    print("242 Tuples.html OK")
