"""Build the offline report of 212 from verified journals, without fitting."""
import argparse
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.joint115.verify import RESULTS, archive, close, require, student, table
from research.scaled212 import check


OUTPUT = RESULTS / "212/Scale.html"


def payload():
    panels, pilot = check._registry()
    scores, limits = check._points(panels, pilot)
    check._csv(212, "tasks", "task model", list(scores.values()))
    controls = {(r["task"], r["model"]): r for tag in (192, 194) for r in table(tag, "tasks")
                if r["model"] in check.LIBS}
    require(len(controls) == 249, "Missing library diagnostics")
    fits = defaultdict(list)
    for job in archive(212, 166):
        for m, r in job["records"].items():
            fits[job["task"], m].append(dict(**r, **job["cpu"][m]))
    tasks = []
    for t, limit in sorted(limits.items()):
        ref = fits[t, "aligned"][0]
        task = dict(id=t, limit=limit, panel=scores[t, "aligned"]["panel"],
                    train=ref["n_train"], test=ref["n_test"], groups=ref["groups"], models={})
        for m in check.MODELS:
            point = scores[t, m]
            extended = (controls[t, m] if m in check.LIBS else check._pair(*fits[t, m]))
            for k in check.FIELDS:
                close(extended[k], point[k])
            signed = float(extended["signed_top3"])
            require(0 <= signed <= point["top3"] + 1e-10, (t, m, "signed overlap"))
            task["models"][m] = dict(signed=signed, **{k: point[k] for k in check.FIELDS})
        tasks.append(task)
    # Student multipliers for a sample standard deviation over tasks.
    factors = [None, None] + [[student(n-1, 1-alpha)/sqrt(n) for alpha in (.025/3, .05/9)]
                             for n in range(2, len(tasks)+1)]
    return dict(tasks=tasks, factors=factors, order=check.MODELS)


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Масштабы и веса траекторий · BoostPaths 212</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172d39;--soft:#506871;--line:#d5e0e0;--a:#006e67;--ab:#daf1ea;--b:#ae4224;--bb:#fbe7da;--ink2:#294953;--gold:#ffdf9a;--pale:#f4f8f8}
body{margin:0;color:var(--ink);background:#eff4f4;font:15px/1.49 system-ui,-apple-system,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
header{background:#122f3d;color:white;border-top:4px solid #6bddc7}
.wrap,main{max-width:1260px;padding:22px clamp(14px,3vw,40px);margin:auto}
.wrap{display:flex;align-items:center;justify-content:space-between;gap:26px;padding-block:28px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3.8vw,46px);letter-spacing:-.043em;font-weight:680;line-height:1.13;text-wrap:balance;margin:9px 0}
h2{font-size:clamp(20px,2.1vw,25px);line-height:1.3;letter-spacing:-.025em}
h3{font-size:16px}
.over,label,.caps{font-size:11.5px;line-height:1.4;font-weight:750;letter-spacing:.085em;text-transform:uppercase}
.over{color:#92e6d6;display:flex;gap:10px;align-items:center}
.over span{border:1px solid #5b807d;padding:3px 8px;border-radius:20px;letter-spacing:.035em}
.intro{color:#dbe8ed;max-width:790px;text-wrap:pretty}
.sample{min-width:215px;border-left:1px solid #55727c;padding-left:28px;font-size:14px;color:#c5d7dd}
.sample b{font-size:24px;color:var(--gold);display:block;letter-spacing:-.025em}
button,input,select{font:inherit;color:inherit;min-width:0;max-width:100%;border:1px solid #b8caca;background:white;border-radius:8px;padding:9px 11px;font-weight:550;min-height:40px}
select,button,summary{cursor:pointer}
button:hover:not(:disabled),select:hover{border-color:var(--a);background:#e8f7f2}
button:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible,.scroll:focus-visible{outline:3px solid #b47a18;outline-offset:3px}
label,.caps,small,.hint,caption,footer{color:var(--soft)}
small,.hint,caption,footer{font-size:13px;line-height:1.48}
label{display:block;letter-spacing:.045em}
label select,label input{display:block;width:100%;font-size:15px;letter-spacing:normal;text-transform:none;margin-top:5px}
.controls{display:grid;grid-template-columns:1.1fr auto 1.1fr 1fr 1fr auto;align-items:end;gap:11px;margin-bottom:16px}
.controls select,.controls button{height:44px}
#swap{font-size:22px;line-height:1;padding:7px 12px}
#reset{font-size:14px}
section,.box{background:#fff;border:1px solid var(--line);border-radius:16px;padding:clamp(15px,2vw,24px);min-width:0}
main{display:grid;gap:16px}
main>*{min-width:0}
.controls{margin:0}
.duo{display:grid;grid-template-columns:minmax(305px,.93fr) minmax(0,2fr);gap:16px}
.summary{display:flex;flex-direction:column;justify-content:space-between;gap:13px}
.hero{font-size:clamp(33px,3.5vw,43px);font-weight:680;letter-spacing:-.045em;line-height:1.21;margin:6px 0}
.good,.a{color:var(--a)}
.bad,.b{color:var(--b)}
.sub{display:flex;justify-content:space-between;gap:7px;flex-wrap:wrap;font-size:14px}
.counter{border-top:1px solid var(--line);padding-top:12px}
.ribbon{display:flex;border-radius:4px;background:#d9e3e5;height:9px;margin:6px 0}
.ribbon i:first-child{background:var(--a);border-radius:4px 0 0 4px}
.ribbon i:last-child{background:var(--b);border-radius:0 4px 4px 0}
.head,.row{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.head{margin-bottom:10px}
.row{justify-content:flex-start;gap:8px}
.small,td button,#scale,#sort,#metric,#search{font-size:13px;padding:7px 10px;min-height:35px}
#scale{font-weight:600}
.pill{display:inline-block;background:var(--pale);color:var(--soft);border:1px solid var(--line);border-radius:18px;font-size:12px;padding:3px 9px;white-space:nowrap;font-weight:650}
.plot{display:grid;grid-template-columns:75px 1fr;gap:6px;height:176px;margin:18px 0 12px}
.ticks,.bars{position:relative}
.ticks span{position:absolute;right:0;font-size:12px;color:var(--soft);transform:translateY(-50%)}
.bars{background:linear-gradient(to bottom,#fffcfa 0 50%,#f6fcf9 50%);display:flex}
.bars>i{position:absolute;width:100%;border-top:1px dashed #cfdcdc;pointer-events:none}
.bars>i.zero{border-color:#657d83;border-top-style:solid}
.bars button{position:relative;border:0;height:100%;width:auto;flex:1;background:transparent;min-height:0;padding:0;border-radius:0;min-width:0}
.bars button:hover,.bars button[aria-pressed=true]{background:#263f4e18}
.bars button>i{position:absolute;left:8%;width:84%;background:currentColor;min-height:1px;border-radius:2px}
.bars button[aria-pressed=true] i{outline:2px solid #18333d;z-index:2}
.bars button[aria-pressed=true]:after{content:"";position:absolute;left:50%;bottom:-7px;transform:translateX(-50%);border-inline:4px solid transparent;border-bottom:5px solid var(--ink)}
.bars button:focus-visible{z-index:2;outline-offset:0}
.focus{background:var(--pale);padding:10px 12px;border-radius:9px;display:grid;grid-template-columns:1fr auto;gap:6px;align-items:center;margin-top:12px}
.focus button{align-self:center}
.summary .hint{margin-top:3px}
.range{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:14px 0}
.range div{border-top:2px solid #7ba89d;padding-top:8px;display:grid;gap:4px}
.range b{font-size:clamp(16px,1.8vw,21px);line-height:1.22;letter-spacing:-.025em}
.status{background:#eaf4f1;color:var(--ink2);padding:11px 14px;border-radius:9px;font-size:14px;overflow-wrap:anywhere}
.scroll{overflow:auto;max-width:100%;margin:12px 0 8px;scrollbar-color:#a6bbbb var(--pale)}
table{white-space:nowrap;width:100%;border-collapse:separate;border-spacing:0;font-size:14px;text-align:right}
caption{text-align:left;white-space:normal;margin-bottom:6px}
td,th{background:white;border-bottom:1px solid #e4ebeb;padding:9px 12px}
th{font-weight:620}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;z-index:1}
thead th{font-weight:620;font-size:13px;color:var(--soft);position:sticky;top:0;background:#f1f6f5;z-index:2}
thead th:first-child{z-index:3}
tbody tr:hover>*,tbody tr.picked>*{background:#ecf7f5}
tbody tr.removed>*{background:#f6f5f2;color:#697476}
tbody tr.removed th button{text-decoration:line-through}
tbody tr.picked th{box-shadow:inset 4px 0 #308983}
.tasklist{max-height:530px}
.tasklist button{border-color:transparent;padding:4px 6px;background:transparent}
.tasklist th button{color:var(--a);font-weight:700}
.tasklist td button{border-color:var(--line)}
.tasklist td,.tasklist th{padding:5px 9px}
.mini{display:block;width:100%;min-width:88px;height:16px;background:linear-gradient(to right,#edf7f4 50%,#fdf1ea 50%);position:relative}
.mini:before{content:"";position:absolute;left:50%;border-left:1px solid #799397;height:100%}
.mini i{position:absolute;background:currentColor;height:8px;top:4px}
details{border-top:1px solid var(--line);margin-top:14px;padding-top:10px}
summary{font-weight:650;font-size:15px}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:16px 26px;margin-top:14px;color:#425b67;font-size:14px}
.notes b{color:var(--ink)}
footer{padding:0 3px 20px}
@media(max-width:970px){
.controls{grid-template-columns:1fr auto 1fr}
.controls label:nth-of-type(4){grid-column:2/3}
.duo{grid-template-columns:minmax(274px,.8fr) minmax(0,1.4fr)}
.sample{display:none}
.focus{grid-template-columns:1fr}
.focus button{justify-self:start}
}
@media(max-width:785px){
.duo{grid-template-columns:1fr}
.controls{grid-template-columns:minmax(0,1fr) 40px minmax(0,1fr);gap:8px}
.controls label:nth-of-type(4){grid-column:3/4}
.controls #reset{grid-column:1/-1;height:auto}
.controls select,#swap{font-size:14px;padding:6px}
#swap{font-size:19px}
.notes,.range{grid-template-columns:1fr;gap:11px}
.range div{grid-template-columns:1fr auto;gap:5px}
.range small{grid-column:1/-1}
.range b{font-size:16px}
.plot{height:158px;grid-template-columns:60px 1fr}
.ticks span{font-size:11px}
th,td{font-size:13px;padding:8px 9px}
.row select{flex:1 1 140px}
.row input{width:100%}
}
@media(max-width:420px){.range div{grid-template-columns:1fr}.wrap{padding-top:18px}.intro{font-size:14px}}
@media print{body{background:white}main{display:block}.duo{display:block}.scroll{max-height:none;overflow:visible}section{break-inside:avoid;margin-bottom:15px}.tasklist{max-height:none}.controls,.row,button:not(.bars button){display:none}.bars,.ribbon{print-color-adjust:exact}th,td{padding:4px;font-size:10px}}
</style></head>
<body>
<header><div class="wrap"><div><div class="over">BoostPaths · 212 <span>На знакомых данных</span></div>
<h1>Масштабы и веса траекторий</h1>
<p class="intro">Шесть вариантов бустинга и три библиотеки на одних разрезах. Каждая задача получает одинаковый вес. Данные уже изучали при разработке, поэтому сравнения здесь исследовательские.</p></div>
<div class="sample"><b>83 задачи</b>3 панели · 2 подгонки<br>на модель и задачу</div></div></header>
<main>
<div class="controls">
<label class="a">Модель A<select id="a"></select></label>
<button id="swap" title="Поменять модели местами" aria-label="Поменять модели местами">⇄</button>
<label class="b">Модель B<select id="b"></select></label>
<label>Панель<select id="panel"><option value="all">Все панели</option><option value="small">small · 34</option><option value="field">field · 25</option><option value="wide">wide · 24</option></select></label>
<label>Лимит шагов<select id="limit"><option value="all">Все задачи</option><option value="cap">cap · 18</option><option value="rest">rest · 65</option></select></label>
<button id="reset">Сбросить</button>
</div>
<div class="duo">
<section class="summary" aria-live="polite" id="summary"></section>
<section>
<div class="head"><h2 id="chartTitle">Разности по задачам</h2><select id="scale" aria-label="Шкала разностей"><option value="linear">Линейная шкала</option><option value="asinh">Увеличить центр</option></select></div>
<p class="hint" id="legend"></p>
<div class="plot"><div class="ticks" id="ticks"></div><div class="bars" id="bars" role="group" aria-label="Задачи по возрастанию разности"></div></div>
<p class="hint" id="scaleinfo"></p>
<div class="focus"><div id="focus"></div><button id="omit" class="small">Исключить задачу</button></div>
</section>
</div>
<section>
<div class="head"><h2>Чувствительность среднего</h2>
<div class="row"><select id="slice" class="small" aria-label="Исключить срез"></select><button id="restore" class="small">Вернуть все</button></div></div>
<p class="hint">Исключения меняют все сводки в выбранном срезе. При смене фильтров состав восстанавливается. Можно исключить несколько задач по одной в таблице ниже.</p>
<div class="range" id="range"></div><div id="status" class="status"></div>
</section>
<section>
<div class="head"><h2>Качество, время и объяснения</h2><span class="pill" id="scope"></span></div>
<div class="scroll" tabindex="0"><table><thead id="headM"></thead><tbody id="metrics"></tbody></table></div>
<p class="hint">Стрелка показывает желательное направление. Δ всегда равна A − B. Для трёх метрик объяснений последний столбец показывает верхнюю границу ухудшения A. Её сравнивают с 0,03. Для показателей ↑ ухудшение равно B − A.</p>
<details><summary>Как читать объяснения и время</summary><div class="notes">
<p><b>Доля полей 90%.</b> Какая часть исходных полей нужна, чтобы набрать 90% абсолютной массы вкладов. При нулевой массе учитывают все поля. Считают на 32 объектах задачи.</p>
<p><b>Совпадение троек.</b> Какая доля трёх самых важных полей общая для двух подгонок. Строка «Со знаком» дополнительно требует одинакового направления вклада. Это вспомогательная метрика из журналов и таблиц 192 и 194.</p>
<p><b>Маскирование.</b> Как часто замена важных полей меняет прогноз сильнее замены случайных. Ничья получает половину балла. Все три диагностики опираются на общий метод оценки вкладов. Они не измеряют понятность для человека.</p>
<p><b>CPU.</b> Среднее процессорное время подготовки и обучения на одну подгонку. Общие траектории у шести вариантов рассчитаны один раз, но их время засчитано каждому. Измерения библиотек взяты из прежних сеансов. Бюджет времени не выравнивали.</p>
</div></details>
</section>
<section>
<div class="head"><h2>Отдельные задачи</h2><span id="counter" class="pill"></span></div>
<div class="row">
<input type="search" id="search" placeholder="Поиск по названию" aria-label="Поиск по названию">
<select id="sort" aria-label="Сортировка"><option value="size">По модулю Δ</option><option value="up">Δ по возрастанию</option><option value="down">Δ по убыванию</option><option value="name">По названию</option><option value="train">Больше данных</option></select>
<select id="metric" aria-label="Показатель в таблице"></select>
</div>
<div class="scroll tasklist" tabindex="0"><table><thead id="taskHead"></thead><tbody id="records"></tbody></table></div>
<p class="hint">Поиск, сортировка и выбор метрики меняют только таблицу. Нажмите на название, чтобы выделить столбик на графике log loss. Последний числовой столбец показывает среднюю Δ по оставшимся задачам без этой строки.</p>
</section>
<section>
<h2>Как устроен опыт</h2><div class="notes">
<p><b>Исходный метод.</b> aligned повторяет AlignedRouteBoost из серии 200. В scaled два пути из шести используют смесь локальных масштабов. В extra один из оставшихся путей заменён дополнительным путём с локальными масштабами и большей выборкой для поиска.</p>
<p><b>Веса.</b> У aligned, scaled и extra веса зависят от индивидуальных потерь траекторий. Их пары weights, joint и combined соответственно подбирают смесь логитов с KL-штрафом 4 на тех же валидационных строках, где выбрана длина пути.</p>
<p><b>Панели и лимит.</b> small, field и wide соответствуют источникам 143, 182 и 194. В cap вошли задачи, где в серии 200 средний суммарный вес путей, проверивших все 768 шагов, превысил половину. В rest вошли остальные. Это классификация по исходному методу для всех сравнений.</p>
<p><b>Сопоставимость.</b> Каждой библиотеке дали шесть настроек. Сначала усредняли каждую метрику по двум подгонкам одной задачи, затем брали среднее по задачам. Два повтора одной задачи не считаются независимыми опытами.</p>
<p><b>Интервалы.</b> Для Δ log loss показан парный интервал Стьюдента по задачам с критическим уровнем 1 − 0,025 / 3. Для ухудшения объяснений показана односторонняя граница при 1 − 0,05 / 9. При одной задаче границы не рассчитываются. Ничья определяется с точностью 10⁻¹².</p>
<p><b>Ограничения.</b> Поправки относятся к трём сравнениям потерь и девяти условиям объяснений. Они не охватывают все пары, исключения и сделанный после пилота выбор вариантов. Повторный анализ этих задач не подтверждает превосходство на новых данных.</p>
</div></section>
<footer>BoostPaths · Серия 212 · Данные внутри страницы. Расчёты выполняются в браузере без обращения к сети. Источники расчёта — журналы 200, 211, 212 и контрольные таблицы 192, 194, 200.</footer>
</main>
<script>
"use strict";
const D=@@DATA@@;
const el=id=>document.getElementById(id);
const titles={catboost:"CatBoost",xgboost:"XGBoost",lightgbm:"LightGBM"};
const label=m=>titles[m]||m;
const defs={
 logloss:["Log loss",1,6],auc:["ROC AUC",-1,5],brier:["Brier",1,5],cpu:["CPU, с",1,3],
 fraction90:["Доля полей 90%",1,5,true],top3:["Совпадение троек",-1,5,true],
 signed:["Со знаком",-1,5],mask_win:["Маскирование",-1,5,true]
};
const options=entries=>entries.map(([key,title])=>'<option value="'+key+'">'+title+'</option>').join("");
el("a").innerHTML=el("b").innerHTML=options(D.order.map(m=>[m,label(m)]));
el("metric").innerHTML=options(Object.entries(defs).map(([m,z])=>[m,z[0]]));
let a,b,base,rows,selected=null,omit=new Set();
const val=(r,m,k="logloss")=>r.models[m][k];
const diff=(r,k="logloss")=>val(r,a,k)-val(r,b,k);
const avg=v=>v.reduce((s,x)=>s+x,0)/v.length;
const med=v=>{let s=v.slice().sort((x,y)=>x-y);return (s[(s.length-1)>>1]+s[s.length>>1])/2};
const fmt=(x,n=6,signed=false)=>{
 if(x===null||!Number.isFinite(x))return "—";
 const sign=x< -1e-12?"−":signed&&x>1e-12?"+":"";
 if(signed&&Math.abs(x)>1e-12&&Math.abs(x)<.5*10**(-n))return sign+Math.abs(x).toExponential(2).replace(".",",").replace("-","−");
 return sign+Math.abs(x).toFixed(n).replace(".",",")
};
const s=(x,n=6)=>fmt(x,n,true);
const tone=x=>x< -1e-12?"good":x>1e-12?"bad":"";
const count=x=>String(x).replace(/\B(?=(\d{3})+(?!\d))/g," ");
function summarize(block,k="logloss"){
 const n=block.length,values=block.map(r=>diff(r,k)),d=avg(values);
 const sd=n>1?Math.sqrt(values.reduce((z,x)=>z+(x-d)**2,0)/(n-1)):null;
 const h=n>1?D.factors[n][0]*sd:null;
 const up=n>1?defs[k][1]*d+D.factors[n][1]*sd:null;
 const wins=values.filter(x=>x< -1e-12).length,losses=values.filter(x=>x>1e-12).length;
 return {n,d,mu:avg(block.map(r=>val(r,a,k))),ref:avg(block.map(r=>val(r,b,k))),median:med(values),
  wins,losses,ties:n-wins-losses,low:n>1?d-h:null,high:n>1?d+h:null,up}
}
const without=(d,n,x)=>n>1?(d*n-x)/(n-1):null;
function summary(q){
 const {d,n,wins,losses,ties}=q;
 el("summary").innerHTML='<div><p class="caps">Средняя Δ log loss · A − B</p><div class="hero '+tone(d)+'">'+s(d)+'</div>'+
 '<div class="sub"><span class="a">'+label(a)+' <b>'+fmt(q.mu)+'</b></span><span class="b">'+label(b)+' <b>'+fmt(q.ref)+'</b></span></div></div>'+
 '<div class="counter"><p class="hint">Парный интервал · задач '+n+'</p><b>'+(n>1?'['+s(q.low)+' … '+s(q.high)+']':'—')+'</b>'+
 '<div class="sub"><span>Медиана Δ</span><strong>'+s(q.median)+'</strong></div></div>'+
 '<div class="counter"><div class="sub"><b class="a">A · '+wins+'</b><span>Ничьи · '+ties+'</span><b class="b">B · '+losses+'</b></div>'+
 '<div class="ribbon"><i style="width:'+100*wins/n+'%"></i><span style="flex:1"></span><i style="width:'+100*losses/n+'%"></i></div>'+
 '<p class="hint">Число побед по log loss. Каждая задача даёт один голос независимо от размера.</p></div>'
}
function chart(){
 const arr=rows.slice().sort((x,y)=>diff(x)-diff(y));
 const max=Math.max(...arr.map(t=>Math.abs(diff(t))))||.001;
 const zoom=el("scale").value==="asinh", k=max/30;
 const f=v=>zoom?Math.asinh(v/k)/Math.asinh(30):v/max;
 const inv=x=>zoom?k*Math.sinh(x*Math.asinh(30)):max*x;
 let ticks="",grid="";
 for(const i of [1,.5,0,-.5,-1]){
   const y=50-50*i;
   ticks+='<span style="top:'+y+'%">'+(i===0?"0":s(inv(i),max<.01?5:4))+'</span>';
   grid+='<i class="'+(i?"":"zero")+'" style="top:'+y+'%"></i>'
 }
 el("ticks").innerHTML=ticks;
 el("bars").innerHTML=grid+arr.map(r=>{
  const d=diff(r),h=50*f(d),title=r.id+' · Δ '+s(d);
  return '<button data-id="'+r.id+'" title="'+title+'" aria-label="'+title+'" aria-pressed="'+(r.id===selected)+'" class="'+tone(d)+'"><i style="top:'+(50-Math.max(0,h))+'%;height:'+Math.abs(h)+'%"></i></button>'
 }).join("");
 el("legend").innerHTML='<b class="a">Ниже нуля · меньше у '+label(a)+'</b>　<b class="b">Выше нуля · меньше у '+label(b)+'</b>';
 el("scaleinfo").textContent=(zoom?"Шкала asinh увеличивает окрестность нуля. ":"")+"Один столбик на задачу. Выберите его для проверки влияния.";
 const t=arr.find(r=>r.id===selected),q=summarize(arr);
 el("focus").innerHTML='<strong>'+t.id+'</strong> · '+t.panel+' / '+t.limit+'　<b class="'+tone(diff(t))+'">'+s(diff(t))+'</b>'+
  '<p class="hint">A '+fmt(val(t,a))+' · B '+fmt(val(t,b))+'　Средняя Δ без задачи <b>'+s(without(q.d,q.n,diff(t)))+'</b></p>';
 el("omit").disabled=arr.length<=1
}
function sensitivity(q){
 const start=summarize(base),n=rows.length;
 const ds=rows.map(t=>diff(t)).sort((x,y)=>x-y);
 function bounds(i){
  if(n<=i)return "—";
  return s(avg(ds.slice(0,-i)))+" … "+s(avg(ds.slice(i)))
 }
 el("range").innerHTML='<div><span class="caps">До исключений</span><b>'+s(start.d)+'</b><small>'+start.n+' задач · сдвиг '+s(q.d-start.d)+'</small></div>'+
 '<div><span class="caps">Без любой одной</span><b>'+bounds(1)+'</b><small>Диапазон средней Δ по оставшимся</small></div>'+
 '<div><span class="caps">Без любых двух</span><b>'+bounds(2)+'</b><small>Крайние пары дают границы диапазона</small></div>';
 el("status").textContent="В расчёте "+n+" из "+base.length+". "+(omit.size?"Исключены "+[...omit].join(", ")+".":"Задачи не исключались.");
 el("restore").disabled=!omit.size;
 const opts=[["","Исключить срез…"]];
 for(const id of ["small","field","wide","cap","rest"]){
  const k=rows.filter(t=>t.panel===id||t.limit===id).length;
  if(k&&k<n)opts.push([id,"Без "+id+" · убрать "+k])
 }
 el("slice").innerHTML=options(opts);el("slice").disabled=opts.length===1;
}
function metrics(){
 el("scope").textContent="Задач в расчёте · "+rows.length;
 el("headM").innerHTML="<tr><th>Метрика</th><th>A · "+label(a)+"</th><th>B · "+label(b)+"</th><th>Δ A − B</th><th>Верхняя граница ухудшения</th></tr>";
 el("metrics").innerHTML=Object.entries(defs).map(([k,[name,dir,n,guard]])=>{
  const q=summarize(rows,k);
  return '<tr><th>'+name+(dir===1?' ↓':' ↑')+'</th><td>'+fmt(q.mu,n)+'</td><td>'+fmt(q.ref,n)+'</td><td class="'+tone(dir*q.d)+'"><b>'+s(q.d,n)+'</b></td><td>'+(guard?s(q.up,n):"—")+'</td></tr>'
 }).join("")
}
function list(){
 const k=el("metric").value, [name,dir,n]=defs[k],order=el("sort").value;
 const block=base.filter(r=>r.id.includes(el("search").value.trim().toLowerCase()));
 const d=t=>diff(t,k),score=t=>order==="train"?-t.train:order==="up"?d(t):order==="down"?-d(t):-Math.abs(d(t));
 block.sort((r,t)=>(order==="name"?0:score(r)-score(t))||r.id.localeCompare(t.id,"en"));
 const cap=Math.max(...base.map(t=>Math.abs(d(t))))||1;
 const mean=summarize(rows,k).d;
 el("counter").textContent="Показано "+block.length+" из "+base.length;
 el("taskHead").innerHTML="<tr><th>Задача</th><th>Панель</th><th>Обучение / тест</th><th>Поля</th><th>A · "+label(a)+"</th><th>B · "+label(b)+"</th><th>"+name+" "+(dir===1?"↓":"↑")+"</th><th>Δ A − B</th><th>Δ без неё</th><th>Состав</th></tr>";
 el("records").innerHTML=block.map(t=>{
  const x=d(t),h=50*x/cap,off=omit.has(t.id),cls=off?"removed":t.id===selected?"picked":"";
  const tip=off?"Вернуть":"Исключить";
  return '<tr class="'+cls+'"><th><button data-show="'+t.id+'" '+(off?'disabled':'')+'>'+t.id+'</button></th><td>'+t.panel+' · '+t.limit+'</td><td>'+count(t.train)+' / '+count(t.test)+'</td><td>'+t.groups+'</td><td>'+fmt(val(t,a,k),n)+'</td><td>'+fmt(val(t,b,k),n)+'</td><td><span class="mini"><i class="'+tone(dir*x)+'" style="left:'+(50+Math.min(0,h))+'%;width:'+Math.abs(h)+'%"></i></span></td><td class="'+tone(dir*x)+'"><b>'+s(x,n)+'</b></td><td>'+(off?"—":s(without(mean,rows.length,x),n))+'</td><td><button data-toggle="'+t.id+'" aria-label="'+tip+' '+t.id+'" '+(!off&&rows.length<=1?"disabled":"")+'>'+tip+'</button></td></tr>'
 }).join("")||'<tr><td colspan="10">Нет совпадений</td></tr>'
}
function draw(){
 base=D.tasks.filter(t=>(el("panel").value==="all"||el("panel").value===t.panel)&&(el("limit").value==="all"||el("limit").value===t.limit));
 rows=base.filter(r=>!omit.has(r.id));
 if(!rows.some(t=>t.id===selected))selected=rows.reduce((r,t)=>Math.abs(diff(t))>Math.abs(diff(r))?t:r).id;
 const q=summarize(rows);
 summary(q);chart();sensitivity(q);metrics();list()
}
function choose(x,y){
 el("a").value=a=x;el("b").value=b=y;draw()
}
function reset(){
 omit.clear();selected=null;
 for(const [k,v] of Object.entries({panel:"all",limit:"all",scale:"linear",metric:"logloss",sort:"size",search:""}))el(k).value=v;
 choose("scaled","aligned")
}
function toggle(id){
 if(omit.has(id))omit.delete(id);else if(rows.length>1)omit.add(id);
 draw()
}
el("reset").onclick=reset;
el("swap").onclick=()=>choose(b,a);
el("a").onchange=()=>choose(el("a").value,el("a").value===b?a:b);
el("b").onchange=()=>choose(el("b").value===a?b:a,el("b").value);
el("panel").onchange=el("limit").onchange=el("restore").onclick=()=>{omit.clear();draw()};
el("scale").onchange=chart;
el("metric").onchange=el("sort").onchange=el("search").oninput=list;
el("omit").onclick=()=>toggle(selected);
el("slice").onchange=()=>{
 const id=el("slice").value;
 if(id)for(const r of rows)if([r.panel,r.limit].includes(id))omit.add(r.id);
 draw()
};
el("bars").onclick=e=>{
 const btn=e.target.closest("[data-id]");
 if(btn){selected=btn.dataset.id;chart();list();el("bars").querySelector('[aria-pressed="true"]').focus({preventScroll:true})}
};
el("records").onclick=e=>{
 const btn=e.target.closest("button");if(!btn)return;
 if(btn.dataset.show){selected=btn.dataset.show;chart();list();el("chartTitle").scrollIntoView({block:"start"})}
 if(btn.dataset.toggle)toggle(btn.dataset.toggle)
};
reset();
</script></body></html>
"""


def build():
    raw = json.dumps(payload(), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", raw.replace("<", r"\u003c")).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = build()
    if args.build:
        OUTPUT.write_bytes(page)
    require(OUTPUT.read_bytes() == page, "The stored page differs from the verified journal")
    print("212 Scale.html verified")
