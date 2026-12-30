"""Rebuild or verify the self-contained report for 197–199 without fitting models."""
import argparse
import csv
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.align198 import check
from research.joint115.verify import RESULTS, require

OUT = RESULTS / "199/Thresholds.html"


def records(tag, stem):
    with (RESULTS / str(tag) / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        for record in csv.DictReader(src):
            yield {k: v if k in ("case", "model", "metric", "rival")
                   else float(v) if v else None for k, v in record.items()}


def build():
    check.verify()
    data = {}
    for tag in (199, 198, 197):
        means, effects = list(records(tag, "means")), list(records(tag, "effects"))
        for case in check.NEW if tag == 199 else check.OLD:
            group = {r["model"]: r for r in means if r["case"] == case}
            primary = "shared" if tag == 197 else "refine"
            contrasts = [r for r in effects if r["case"] == case]
            for row in contrasts:
                k = row["metric"]
                diff = group[primary][k] - group[row["rival"]][k]
                require(abs(diff - row["delta"]) < 1e-9, (tag, case, k, row["rival"]))
            data[f"{tag}-{case}"] = dict(group=group, first=primary, rows=contrasts)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", payload.replace("<", r"\u003c")).encode()


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Поиск порогов · Опыты 197–199</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f2f5f8;color:#182b45;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1080px;padding:24px clamp(12px,4vw,36px);margin:auto}
header{background:#152e4c;color:white;border-top:5px solid #65dfc5}
header small{letter-spacing:.11em;text-transform:uppercase;color:#b8dfed;font-weight:650}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(25px,4vw,39px);line-height:1.13;margin:10px 0 16px;text-wrap:balance}
h2{font-size:20px;line-height:1.25}
a{color:inherit;text-underline-offset:3px}
#verdict{color:#ffdc94;font-weight:650}
header p:last-child{font-size:14px;color:#d0dfeb;margin-bottom:0}
section,details{background:white;border:1px solid #d5dee6;border-radius:14px;padding:18px;margin-bottom:14px;min-width:0}
.bar,.heading{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
select,button{font:inherit;color:inherit;background:white;border:1px solid #7d93a2;border-radius:8px;cursor:pointer;padding:9px;min-width:0;max-width:100%}
button[aria-pressed=true]{background:#18586b;border-color:#18586b;color:white}
button{font-size:14px}
:focus-visible{outline:3px solid #b95507;outline-offset:3px}
#context{margin:12px 0 4px}#formula{font-size:18px;font-weight:650;color:#0b655b}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.muted,summary,th,caption{color:#475f77;font-size:14px}
.muted{margin:7px 0}
.means{display:grid;grid-template-columns:128px 1fr 78px;gap:9px;font-size:14px;align-items:center;padding:6px 0}
.means span:last-child{text-align:right}
.track{height:11px;border-radius:3px;background:#eff3f7}
.track i{display:block;height:100%;border-radius:3px;background:#92adc8}
.primary{color:#00665d;font-weight:700}
.primary i{background:#008571}
.effect{display:grid;grid-template-columns:145px 1fr 255px;align-items:center;gap:16px;border-top:1px solid #dce5eb;padding:10px 0;font-size:14px}
.effect span:last-child{text-align:right}
.effect small{display:block;font-size:13px;color:#475f77}
.line{display:block;position:relative;height:26px;background:linear-gradient(to right,#ecf8f6 50%,#fcf3ed 50%)}
.line:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #475f77}
.line i,.line b{position:absolute;background:currentColor;top:50%;height:3px;transform:translateY(-50%)}
.line b{width:13px;height:13px;border:2px solid white;border-radius:50%;margin-left:-6px}
.good{color:#007361}.bad{color:#a0391f}.neutral{color:#465f7e}
summary{cursor:pointer;font-size:16px;font-weight:650}
details[open] summary{margin-bottom:14px}
table{width:100%;font-size:14px;border-collapse:collapse}
td,th{text-align:right;padding:8px 4px;border-bottom:1px solid #dce5eb}td:first-child,th:first-child{text-align:left}
caption{text-align:left;padding-bottom:8px}
.scroll{overflow:auto}
.mini{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;width:100%;text-align:left;align-items:center;font-size:14px;padding:8px 4px;border:none;border-bottom:1px solid #d5dee6;border-radius:0}
.mini:hover{background:#f2f8f8}
.mini .pair{display:grid;grid-template-columns:1fr 100px;text-align:right;align-items:center;gap:6px}
.mini .line{height:15px}.mini .line i{height:8px}
.mini strong{text-align:right}
@media(max-width:720px){.mini{grid-template-columns:1fr 1fr;gap:5px 12px}.mini span:first-child{grid-column:1/-1}.mini .pair{display:block;text-align:left}.mini strong{text-align:left}.mini .line{margin-bottom:4px}}
@media(max-width:820px){.grid{display:block}.effect{grid-template-columns:1fr auto;gap:6px}.line{grid-column:1/-1;grid-row:2}.means{grid-template-columns:130px 1fr 78px}}
@media(max-width:540px){section,details{padding:13px}.means{grid-template-columns:1fr auto;gap:4px}.track{grid-row:2;grid-column:1/-1;height:7px}.effect{grid-template-columns:1fr}.effect span:last-child{text-align:left}.line{grid-row:3}.effect small{display:inline-block;margin-left:6px}.bar select{width:100%}.effect span:last-child small{display:block;margin-left:0}button{padding:8px}}
@media(max-width:360px){td,th{padding:7px 2px;font-size:13px}}
</style></head>
<body><header><div>
<small>BoostPaths · Опыты 197–199</small>
<h1>Что даёт уточнение порогов</h1>
<p id="verdict"></p>
<p>Здесь известны истинные вероятности и вклады. Вывод ограничен искусственными задачами. На <a href="../194/Wide.html">24 прикладных таблицах в опыте 194</a> исходный метод не подтвердил превосходство по прогнозу.</p>
</div></header>
<main>
<noscript>Для просмотра включите JavaScript. Соединение с интернетом не требуется.</noscript>
<section><div class="bar"><label for="law"><b>Опыт и закон генерации</b></label><select id="law"></select></div>
<p id="context" aria-live="polite"></p>
<span id="formula"></span>
<p class="muted" id="status"></p>
<p class="muted">Здесь s — знаки выбранных полей, P — произведение первых четырёх знаков. Цветом выделен исследуемый метод. Полосы начинаются с нуля, шкала зависит от закона.</p></section>
<div class="grid">
<section><h2>Ожидаемый риск</h2><p class="muted">Log loss по истинным вероятностям. Чем меньше, тем лучше.</p><div id="risk"></div><p class="muted" id="bayes"></p></section>
<section><h2>Ошибка вкладов</h2><p class="muted">Сумма абсолютных ошибок в логите. Чем меньше, тем лучше.</p><div id="error"></div><p class="muted" id="noise"></p></section>
</div>
<section><div class="heading"><h2>Парные различия</h2><div><button id="riskBtn" aria-pressed="true">Риск</button> <button id="errorBtn" aria-pressed="false">Ошибка вкладов</button></div></div>
<p id="compare" class="muted"></p><div id="forest"></div>
<p class="muted">Точка показывает среднюю разность, отрезок — парный t-интервал 99,375% по 16 повторам. В основной проверке нужны восемь верхних границ ниже нуля одновременно, по четыре на показатель. Рядом с разностью указано число повторов с меньшей ошибкой исследуемого метода. Числа округлены.</p></section>
<details id="overview"><summary>Сравнить результаты на разных законах</summary>
<div class="bar"><label for="other">Соперник</label><select id="other"><option value="shared">Исходный</option><option value="coarse">Грубая сетка</option><option value="catboost">CatBoost</option><option value="lightgbm">LightGBM</option><option value="xgboost">XGBoost</option></select></div>
<p class="muted" id="legend"></p>
<div class="mini"><span>Опыт и закон</span><strong>Разность риска</strong><strong>Разность ошибок вкладов</strong></div>
<div id="jump"></div></details>
<details><summary>Время и точные вклады моделей</summary>
<div id="costs" class="scroll" tabindex="0"></div>
<p class="muted">Время процессора указано в секундах за подгонку. В последнем столбце точные значения Шепли обученной модели сопоставлены с точными значениями закона. Для библиотек этот дополнительный расчёт не проводился. В основном сравнении у всех одна перестановочная оценка.</p></details>
<details><summary>Как устроена проверка</summary>
<p>Во всех законах 24 независимых нормальных признака. Значимые столбцы выбираются случайно. Обозначим знаки через s, а произведение первых четырёх знаков через P. На каждой выборке 5 120 обучающих строк, включая 1 024 для валидации, и 4 096 новых строк для проверки риска. Всем методам доступны шесть траекторий до 128 шагов.</p>
<p>RouteEvidenceBoost в исходном режиме ранжирует кандидаты, вариант «Без отбора» отключает ранжирование. В AlignedRouteBoost грубый поиск рассматривает три общих положения порога. Уточнение добавляет до двух обходов выбранных троек и четвёрок по одной координате. Новая сетка участвует в обычном конкурсе условий.</p>
<p>Для первых 32 тестовых строк и четырёх опор берём по 16 перестановок полей на опору. Оцениваем среднюю по строкам сумму абсолютных расхождений с точными вкладами истинного логита. В неё входят ошибки модели и перестановок. Понятность человеку здесь не исследовалась.</p>
<p>В опыте 198 повторно использованы законы и контрольные модели 197 после обнаружения слабого места. В 199 настройки сохранены, выборки новые. Результаты разных законов не складываются.</p>
</details></main>
<script type="application/json" id="payload">@@DATA@@</script>
<script>
"use strict"
const el=id=>document.getElementById(id)
const D=JSON.parse(el("payload").textContent)
const names={refine:"Уточнение",shared:"Исходный",coarse:"Грубая сетка",random:"Без отбора",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost"}
const laws={
 varying:["Разные пороги","1,5 P + 1,25 P s₅"],mixed:["Смешанный сигнал","1,5 P + 0,65 (s₅ + s₆ + s₇ + s₈)"],main:["Сумма знаков","0,75 (s₁ + s₂ + s₃ + s₄)"],
 shift:["Общий сдвиг","1,5 P"],five:["Четыре и пять знаков","1,5 P + 1,25 P s₅"],four:["Четыре знака","1,5 P"],additive:["Сумма знаков","0,75 (s₁ + s₂ + s₃ + s₄)"],null:["Только шум","0"]}
const num=(v,n=5)=>v==null?"—":v.toLocaleString("ru-RU",{minimumFractionDigits:n,maximumFractionDigits:n})
const signed=v=>(v>0?"+":v<0?"−":"")+num(Math.abs(v),v!==0&&Math.abs(v)<1e-6?8:6)
const primary=(id,r)=>id==="197-five"||(id==="199-varying"&&r.rival!=="coarse")
const count=id=>D[id].rows.filter(r=>primary(id,r)&&r.high<0).length
const k=count("199-varying")
el("verdict").textContent=`Опыт 199 · Разные пороги (varying) · Выполнено ${k} из 8 условий. `+(k===8?"Уточнение снизило риск и ошибку вкладов по сравнению с исходным методом и тремя библиотеками.":"Совместный критерий не выполнен.")
el("law").innerHTML=Object.keys(D).map(id=>`<option value="${id}">${id.slice(0,3)} · ${laws[id.slice(4)][0]}</option>`).join("")
function overview(){
 const rival=el("other").value
 const ids=Object.keys(D).filter(id=>D[id].rows.some(r=>r.rival===rival))
 const deltas=ids.map(id=>["risk","error"].map(metric=>D[id].rows.find(r=>r.metric===metric&&r.rival===rival).delta))
 const max=[0,1].map(k=>Math.max(...deltas.map(row=>Math.abs(row[k]))))
 el("legend").textContent=(ids.length===13?"В 197 показан исходный метод. ":"")+"В 198 и 199 показано уточнение. Вычитаем результат соперника. Отрицательные разности слева означают выигрыш. В каждом столбце общая шкала. Выберите строку для просмотра интервалов."
 el("jump").innerHTML=ids.map((id,i)=>{
  const cells=deltas[i].map((v,k)=>{
   const w=Math.abs(v)*49/(max[k]||1)
   return `<span class="pair"><span class="line ${v<0?"good":"bad"}" aria-hidden="true"><i style="left:${v<0?50-w:50}%;width:${w}%"></i></span>${signed(v)}</span>`
  }).join("")
  return `<button type="button" class="mini" data-jump="${id}"><span>${id.slice(0,3)} · ${laws[id.slice(4)][0]}</span>${cells}</button>`
 }).join("")
}
el("other").addEventListener("change",overview)
el("jump").addEventListener("click",event=>{
 const target=event.target.closest("[data-jump]")
 if(!target)return
 el("law").value=target.dataset.jump
 draw()
 el("law").focus({preventScroll:true})
 el("law").closest("section").scrollIntoView()
})
overview()
let metric="risk"
function draw(){
 const id=el("law").value,{group,rows,first}=D[id]
 const method=names[first]
 const order=[first,...Object.keys(names).filter(m=>m!==first&&group[m])]
 const law=id.slice(4),fresh=id.startsWith("199")
 el("formula").textContent="Истинный логит равен "+laws[law][1]
 el("context").textContent=fresh?"Для каждого поля в каждом повторе порог независимо выбирается равномерно от −0,65 до +0,65.":law==="shift"?"У четырёх знаков порог смещён от нуля до +0,45.":law==="null"?"Метка случайна, все истинные вклады равны нулю.":"Пороги всех знаков находятся в нуле."
 el("status").textContent=rows.some(r=>primary(id,r))?`Основная проверка · ${count(id)} из 8 условий выполнено. `+(fresh?"Грубая сетка показана для дополнительного сравнения.":"Соперники включают вариант без ранжирования."):"Описательное сравнение вне основной проверки."
 for(const key of ["risk","error"]){
  const max=Math.max(...order.map(m=>group[m][key]))
  el(key).innerHTML=order.map(m=>{
   const value=group[m][key]
   return `<div class="means ${m===first?"primary":""}" data-model="${m}"><span>${names[m]}</span><span class="track" aria-hidden="true"><i style="width:${100*value/(max||1)}%"></i></span><span>${num(value)}</span></div>`
  }).join("")
  el(key+"Btn").setAttribute("aria-pressed",metric===key)
 }
 const ref=group[first]
 el("bayes").textContent="Риск истинной функции "+num(ref.bayes)
 el("noise").textContent="Ошибка перестановок на истинной функции "+num(ref.noise)
 el("compare").textContent=`Вариант «${method}» минус соперник. Вертикальная черта отмечает ноль. Слева от неё лучше у варианта «${method}».`
 const effects=rows.filter(r=>r.metric===metric)
 const max=Math.max(...effects.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))
 const pos=x=>50+46*x/(max||1)
 el("forest").innerHTML=effects.map(r=>{
  const style=r.high<0?"good":r.low>0?"bad":"neutral"
  const title=primary(id,r)?"Основное":"Дополнительное"
  return `<div class="effect" data-id="${r.rival}"><span><b>${names[r.rival]}</b><small>${title}</small></span><span class="line ${style}" aria-hidden="true"><i style="left:${pos(r.low)}%;width:${pos(r.high)-pos(r.low)}%"></i><b style="left:${pos(r.delta)}%"></b></span><span><b class="${style}">${signed(r.delta)}</b> · Лучше в ${r.wins} из 16<small>[${signed(r.low)} … ${signed(r.high)}]</small></span></div>`
 }).join("")
 el("costs").innerHTML=`<table><caption>Средние по 16 повторам</caption><thead><tr><th>Метод</th><th>Время</th><th>Потеря по меткам</th><th>Ошибка точных вкладов</th></tr></thead><tbody>${order.map(m=>`<tr><td>${names[m]}</td><td>${num(group[m].cpu,2)}</td><td>${num(group[m].observed)}</td><td>${num(group[m].exact)}</td></tr>`).join("")}</tbody></table>`
}
el("law").addEventListener("change",draw)
for(const key of ["risk","error"])el(key+"Btn").addEventListener("click",()=>{metric=key;draw()})
draw()
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="write the HTML")
    args = parser.parse_args()
    page = build()
    if args.build:
        OUT.write_bytes(page)
    require(OUT.read_bytes() == page, "199 report differs from archived tables")
    print("199 Thresholds.html verified")


if __name__ == "__main__":
    main()
