"""Build the offline comparison of repeated models with no external assets."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

ROOT = Path("results/142")
PAGE = ROOT/"Tradeoffs.html"


def read(name,n):
    with (ROOT/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=n:
        raise ValueError(f"{name} has {len(rows)} rows")
    return rows


def render():
    data = {k:read(k,n) for k,n in dict(combined=5,predictive=8,effects=24,pooled=100,by_split=15).items()}
    js = SCRIPT.replace("/*DATA*/",json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c"))
    html = PAGE_TEMPLATE.replace("/*JS*/",js)
    return html.encode(),js


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    blob,js = render()
    subprocess.run(["node","-"],input=(PRELUDE+js+TESTS).encode(),check=True)
    if args.build:
        PAGE.write_bytes(blob)
    if PAGE.read_bytes()!=blob:
        raise ValueError("Report differs from input tables")
    print("Verified",PAGE,len(blob),"bytes")


PAGE_TEMPLATE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoostPaths · Точность и устойчивость объяснений</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142a39;background:#f1f4f4;font:15px/1.49 system-ui,Arial,sans-serif}
main,nav{max-width:1180px;margin:auto;padding:0 28px}header{background:#102637;color:white}
nav,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{padding-block:14px}nav a{color:#bcf5ec}nav strong,small{font-size:12px;font-weight:700;letter-spacing:1.6px}
h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.04em;line-height:1.07;margin:12px 0}
h2{font-size:22px;letter-spacing:-.03em;margin:0}p{margin:8px 0 14px}small{color:#16685f}
.intro{padding:25px 0 6px}.intro p{max-width:960px;font-size:16px}
section{background:white;border:1px solid #d5dddd;border-radius:12px;margin:12px 0;padding:20px 24px}
select{font:inherit;background:white;padding:6px;border:1px solid #afbdc1;border-radius:5px;color:#153746}
label{color:#476171;font-size:14px}label select{margin-left:7px;color:#122d41;font-weight:600}
#cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0 6px}
#cards div{min-width:0;background:#e8f4f0;border-radius:7px;padding:12px;color:#18554e;font-size:13px}
#cards strong{font-variant-numeric:tabular-nums;display:block;font-size:27px;color:#074a47;font-weight:680;letter-spacing:-.03em}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-top:1px solid #dce5e7;padding:8px 11px}th{font-size:13px;color:#405966;font-weight:600}
td:first-child,th:first-child{text-align:left;padding-left:4px}tr.chosen{background:#edf5f5}tr.chosen td:first-child{color:#08665d;font-weight:700}
td.best{color:#006961;font-weight:750}.muted{color:#466070;font-size:13px}.scroll{overflow:auto}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.grid section{margin:0;min-width:0}
.track{height:8px;width:100%;min-width:145px;background:#edf3f3;display:block;position:relative}
.track:after{content:"";position:absolute;left:50%;height:17px;top:-5px;border-left:1px solid #536e7b}
.track b{position:absolute;height:8px;top:0;background:#128477;border-radius:2px}.track b.loss{background:#ca7146}
.pos{color:#047267}.neg{color:#924318}.tag{background:#e2f5ee;padding:2px 6px;border-radius:4px;color:#085947}.miss{background:#ffede3;color:#994513}
footer{padding:8px 0 42px;color:#476271}a{color:#056357;text-underline-offset:2px}
@media(max-width:940px){.grid{grid-template-columns:1fr}#cards{grid-template-columns:1fr 1fr}main,nav{padding-inline:14px}section{padding:16px}}
@media print{body{background:white}header{color:black;background:white}nav a{color:black}.grid{display:block}section{break-inside:avoid}select{border:none}}
</style>
<header><nav><strong>BOOSTPATHS &nbsp; / &nbsp; 139–142</strong><a href="../131/Benchmark.html">Перейти к первичной проверке 131–132 ↗</a></nav></header>
<main><div class="intro"><small>20 ЗАДАЧ &nbsp;·&nbsp; 3 ВНЕШНИХ РАЗРЕЗА &nbsp;·&nbsp; 3 ПОВТОРА ДЛЯ КАЖДОГО МЕТОДА</small>
<h1>Точность и устойчивость объяснений</h1>
<p>Средний логит трёх моделей даёт наименьшую потерю. Сглаживание по исходным полям делает объяснения компактнее на всех 20 задачах. Цена по средней Log Loss составляет 0,000374.</p>
<div class="muted">Дополнительный анализ после открытия панели. Для каждой задачи усреднены три разреза, затем все 20 задач получили равные веса.</div></div>
<section><div class="line"><h2>Пять методов на общей числовой матрице</h2>
<label>Выделить<select id="model" onchange="draw()"><option value="concentrated">ConcentratedTableBoost</option><option value="mean">Средний AdaptiveTableBoost</option></select></label></div>
<div id="cards" aria-live="polite"></div><p id="statement" class="muted"></p><div id="ranking" class="scroll"></div>
<p class="muted">Доля полей показывает, сколько исходных признаков нужно для 90% суммы абсолютных вкладов. Устойчивость измеряет перекрытие двух троек главных признаков. Маскирование показывает, как часто замена ведущей тройки меняет логит сильнее случайной замены.</p></section>
<div class="grid"><section><h2>Разность Log Loss</h2><p class="muted">Выбранная модель минус библиотека. Для преимущества нужна верхняя граница ниже нуля и отрицательное среднее без любой задачи.</p><div class="scroll" id="pred"></div>
<p class="muted">Парные интервалы Стьюдента по задачам, 98,33% для каждого из трёх сравнений. Число побед относится к задачам.</p></section>
<section><h2>Предел ухудшения объяснений</h2><p class="muted">Верхняя граница ухудшения в процентных пунктах. Устойчивость и маскирование учитываются с обратным знаком.</p><div class="scroll" id="bounds"></div>
<p class="muted">Односторонняя граница с поправкой на 9 сравнений. Зелёный цвет означает значение строго ниже допуска 3 п. п.</p></section></div>
<section><div class="line"><h2>Разбор по задачам</h2><div>
<label>Соперник<select id="reference" onchange="tasks()"></select></label>
<label>Метрика<select id="metric" onchange="tasks()"><option value="logloss">Log Loss</option><option value="fraction90">Доля полей</option><option value="top3">Устойчивость</option><option value="mask_win">Маскирование</option></select></label>
</div></div><p id="legend" class="muted"></p><div class="scroll" id="detail"></div></section>
<footer>Повторные подгонки используют одинаковые разрезы и по шесть траекторий. Время обучения различается. Автоматические критерии не оценивают понимание человеком.
<a href="pooled.csv">Данные по задачам</a> · <a href="effects.csv">Границы</a> · <a href="by_split.csv">Разрезы</a></footer>
</main><script>/*JS*/</script></html>
"""

SCRIPT = """
const data=/*DATA*/;
const $=id=>document.getElementById(id);
const names={mean:'Средний AdaptiveTableBoost',concentrated:'ConcentratedTableBoost',
 catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost'};
const libs=['catboost','lightgbm','xgboost'];
const num=(x,d=6)=>Number(x).toFixed(d).replace('.',',').replace('-','−');
const pct=x=>num(100*x,2)+'%';
const sign=(x,d=6)=>(x>0?'+':'')+num(x,d);
const table=(cols,rows)=>'<table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+
 '</tr></thead><tbody>'+rows.join('')+'</tbody></table>';
const row=(values,cls='')=>'<tr class="'+cls+'">'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
const metrics=['fraction90','top3','mask_win'];
const badge=(s,pass)=>'<span class="tag '+(pass?'':'miss')+'">'+s+'</span>';
function draw(){
 const m=$('model').value, info=data.combined.find(r=>r.model===m);
 const qs=data.predictive.filter(r=>r.family==='libraries'&&r.model===m);
 const es=data.effects.filter(r=>r.family==='libraries'&&r.model===m);
 const a=qs.filter(r=>r.confirmed==='True').length,b=es.filter(r=>r.pass_3pp==='True').length;
 $('cards').innerHTML=[['Log Loss',num(info.logloss)],['Устойчивость тройки',pct(info.top3)],
 ['Преимущество по потере',a+' из 3'],['Проверки объяснений',b+' из 9']].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 $('statement').textContent='У '+names[m]+' средняя потеря ниже, чем у всех трёх библиотек. Для '+(3-a)+' из трёх библиотек интервал разности содержит ноль.';
 const keys=['logloss','auc',...metrics,'rank'];
 const best=keys.map(k=>Math.min(...data.combined.map(r=>(['auc','top3','mask_win'].includes(k)?-1:1)*r[k])));
 $('ranking').innerHTML=table(['Метод','Log Loss ↓','AUC ↑','Доля полей ↓','Устойчивость ↑','Маскирование ↑','Ранг ↓'],
 data.combined.map(r=>'<tr class="'+(r.model===m?'chosen':'')+'"><td>'+names[r.model]+'</td>'+
 keys.map((k,i)=>'<td class="'+(Math.abs(best[i])===+r[k]?'best':'')+'">'+
 (metrics.includes(k)?pct(r[k]):num(r[k],k==='rank'?2:6))+'</td>').join('')+'</tr>'));
 $('pred').innerHTML=table(['Соперник','Δ','Интервал','Победы'],qs.map(r=>row([names[r.reference],
 badge(sign(r.delta),r.confirmed==='True'),sign(r.low)+' … '+sign(r.high),r.wins+'/20'])));
 $('bounds').innerHTML=table(['Соперник','Доля полей','Устойчивость','Маскирование'],libs.map(l=>row([names[l],...metrics.map(k=>{
 const r=es.find(r=>r.competitor===l&&r.metric===k);return badge(sign(r.upper*100,2),+r.upper<.03)})])));
 const opt=[...libs,m==='mean'?'concentrated':'mean'];
 const old=$('reference').value;
 $('reference').innerHTML=opt.map(l=>'<option value="'+l+'">'+names[l]+'</option>').join('');
 $('reference').value=opt.includes(old)?old:opt[3];
 tasks();
}
function tasks(){
 const m=$('model').value,l=$('reference').value,k=$('metric').value,dec=k==='logloss'?6:2;
 const fmt=k==='logloss'?v=>num(v):pct;
 const rows=data.pooled.filter(r=>r.model===m).map(r=>{
 const b=data.pooled.find(v=>v.task===r.task&&v.model===l);
 return {task:r.task,a:r[k],b:b[k],d:(r[k]-b[k])*(k==='logloss'?1:100)*(k==='top3'||k==='mask_win'?-1:1)};
 }).sort((a,b)=>a.d-b.d);
 const limit=Math.max(1e-10,...rows.map(v=>Math.abs(v.d)));
 $('legend').textContent='Слева — выигрыш выбранной модели, справа — ухудшение. Отрицательная разность лучше. '+
 (k==='logloss'?'Разности указаны в единицах потери.':'Разности указаны в процентных пунктах с учётом направления метрики.');
 $('detail').innerHTML=table(['Задача',names[m],names[l],'Выигрыш ← 0 → Ухудшение','Разность'],rows.map(r=>{
 const w=50*Math.abs(r.d)/limit;
 return row([r.task,fmt(r.a),fmt(r.b),'<span class="track"><b class="'+(r.d>0?'loss':'')+'" style="left:'+(r.d>0?50:50-w)+'%;width:'+w+'%"></b></span>',sign(r.d,dec)]);
 }));
}
draw();
"""
PRELUDE = """
const els={};
const document={getElementById:k=>els[k]??=( {value:k==='model'?'concentrated':k==='metric'?'logloss':''} )};
"""
TESTS = """
for(const v of ['mean','concentrated']){
 $('model').value=v;draw();
 if(!$('cards').innerHTML.includes(v==='mean'?'8 из 9':'9 из 9'))throw Error('Incorrect checks');
 for(const k of ['logloss',...metrics])for(const l of Object.keys(names).filter(x=>x!==v)){
  $('metric').value=k;$('reference').value=l;tasks();
  if($('detail').innerHTML.split('<tr').length!==22||/NaN|undefined/.test($('detail').innerHTML))throw Error('Bad table');
 }
}
"""

if __name__=="__main__":
    main()
