"""Build the offline Russian comparison of independent search and embedded growth."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.branch207.check import check207
from research.grow206.check import check206
from research.joint115.verify import RESULTS, require, table
from research.test208.check import check208


OUTPUT = RESULTS / "207/Growth.html"


def build():
    """Recheck the three journals before reading their rounded published summaries."""
    check206()
    check207()
    check208()
    iso = {}
    for r in table(206, "simulation", 240):
        k = "/".join(r[j] for j in ("case", "passes", "method", "n"))
        iso[k] = {j: float(r[j]) if r[j] else None for j in (
            "exact_count", "support_count", "order_4", "over_count", "worse", "change",
            "checks", "risk", "risk_vs_seedall", "risk_vs_seedall_se")}
    means, intervals = {}, {}
    for r in table(207, "means", 30):
        means.setdefault(r["case"], {})[r["model"]] = {
            k: float(v) if v else None for k, v in r.items() if k not in ("case", "model")}
    for r in table(207, "effects", 50):
        k = "/".join(r[j] for j in ("case", "metric", "rival"))
        intervals[k] = {j: float(r[j]) for j in ("delta", "low", "high", "wins", "losses")}
    real = {r["rival"]: r for r in table(208, "effects") if r["panel"] == "all" and r["metric"] == "logloss"}
    require(len(real) == 5 and all(float(v["low"]) < 0 < float(v["high"]) for v in real.values()),
            "208 interpretation")
    require(all(v["high"] < 0 for k, v in intervals.items()
                if k.startswith("interior/") and not k.endswith("/grow")), "207 interpretation")
    all_four = [v for k, v in iso.items() if k.split("/")[0] in ("median", "quarter", "eighth", "mixed", "random")
                and "/2/growall/" in k]
    require(sum(v["exact_count"] for v in all_four) == 1680 and
            sum(v["worse"] for k, v in iso.items() if k.startswith("null/2/growall/")) == 3,
            "206 interpretation")
    data = dict(iso=iso, means=means, intervals=intervals,
                transfer=[float(real["aligned"][k]) for k in ("delta", "low", "high")])
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", payload.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Когда рост условия помогает · Опыты 206 и 207</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172644;--muted:#52647b;--green:#00675e;--rust:#a43d22;--edge:#d8dfeb;--blue:#354c95}
body{margin:0;color:var(--ink);background:#f2f5f8;font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1110px;margin:auto;padding:26px clamp(13px,3vw,34px)}
header{background:radial-gradient(ellipse at 87% 20%,#2b5069,transparent 58%),#162542;color:#fff;border-top:5px solid #6be1c8}
header p{max-width:770px;color:#dfebf7}
h1,h2,h3,p{margin:0 0 10px;text-wrap:pretty}
h1{font-size:clamp(27px,4vw,43px);line-height:1.13;letter-spacing:-.03em;margin:10px 0 14px}
h2{font-size:clamp(20px,3vw,26px);line-height:1.24;letter-spacing:-.02em}
h3{font-size:17px;margin-top:12px}
a{color:inherit;text-underline-offset:4px}
.tag,nav{font-size:13px;font-weight:700;letter-spacing:.07em;color:#9bead9;text-transform:uppercase}
nav,.row,.controls{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap}
nav{letter-spacing:0;text-transform:none;font-size:15px;margin-top:21px;gap:10px 22px}
.row{justify-content:space-between}
section,aside{background:white;border:1px solid var(--edge);padding:clamp(14px,2.1vw,26px);margin-bottom:20px;border-radius:17px;box-shadow:0 4px 14px #20386306;scroll-margin-top:12px}
section .tag{color:var(--green);display:block;margin-bottom:6px}
aside{background:#fff7e6;border-color:#e9d8b8}
p:last-child{margin-bottom:0}
small,.note,.lead{font-size:14px;color:var(--muted)}
.lead{display:block;margin-bottom:12px}
button,select{cursor:pointer;background:white;font:inherit;font-weight:600;font-size:14px;color:inherit;padding:9px 12px;border:1px solid #aeb9ca;border-radius:9px;max-width:100%}
button[aria-pressed=true]{color:white;background:#1a3e65;border-color:#1a3e65}
button:hover,select:hover{border-color:var(--ink)}
:focus-visible{outline:3px solid #d47813;outline-offset:3px}
.controls{gap:7px;margin:12px 0}
.call{background:#edf5f5;border-left:3px solid #177b78;padding:12px 14px;margin:14px 0;font-size:15px}
.call strong{display:block;color:#11565a}
.summary{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:19px 0}
.summary a{display:block;text-decoration:none;padding:0 18px;border-left:2px solid #8ccaba;color:#dae9f4;font-size:14px}
.summary b{display:block;color:white;font-size:26px;letter-spacing:-.02em}
.summary a:last-child{border-color:#e0ad7b}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid>div{min-width:0}
.method{display:grid;grid-template-columns:88px 1fr 84px;gap:10px;align-items:center;font-size:14px;padding:5px 0}
.method strong{text-align:right}
.track{height:10px;background:#edf1f7;border-radius:3px}
.track i{display:block;height:100%;border-radius:3px;background:#809bc1}
.key{color:var(--green);font-weight:750}
.key i{background:#128375}
.forest{display:grid;grid-template-columns:112px minmax(0,1fr) 278px 72px;gap:15px;align-items:center;border-top:1px solid var(--edge);padding:9px 0;font-size:14px}
.forest>span:nth-last-child(-n+2){text-align:right}
.plot{position:relative;height:25px;background:linear-gradient(to right,#e8f5f2 50%,#fcf1ec 50%);border-radius:2px}
.plot:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #607188}
.plot i,.plot b{position:absolute;background:currentColor;top:50%;transform:translateY(-50%);height:3px}
.plot b{width:12px;height:12px;border-radius:100%;margin-left:-6px;border:2px solid white}
.good{color:var(--green)}.bad{color:var(--rust)}
details{border-top:1px solid var(--edge);padding-top:12px;margin-top:14px}
summary{cursor:pointer;color:var(--blue);font-weight:650;font-size:15px}
details p{font-size:14px;margin-top:10px}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{text-align:right;border-bottom:1px solid var(--edge);padding:7px 5px}
th:first-child,td:first-child{text-align:left}
th{font-size:13px;color:var(--muted);font-weight:600}
.scroll{overflow-x:auto;margin:8px 0}
td.count{background:linear-gradient(to right,#c4ece4 var(--amount),white var(--amount));border-left:4px solid white;font-weight:650}
caption{text-align:left;font-size:14px;color:var(--muted);margin:7px 0}
@media(max-width:820px){.grid{grid-template-columns:1fr;gap:0}.forest{grid-template-columns:1fr auto;gap:5px 10px}.plot{grid-row:2;grid-column:1/-1}.forest>span:nth-child(3){grid-column:1/-1;text-align:left}.forest>span:last-child{grid-row:1;grid-column:2}.legend{display:none}.summary a{padding:0 9px}}
@media(max-width:550px){.summary{grid-template-columns:1fr;gap:8px}.summary b{font-size:18px}.summary a{display:grid;grid-template-columns:100px 1fr;gap:7px;align-items:center;font-size:13px}th,td{font-size:12px;padding:6px 3px}.method{font-size:13px;grid-template-columns:75px 1fr 70px;gap:6px}.controls button{padding:8px;font-size:13px}header>div,main{padding-block:18px}.forest{font-size:13px}.note,.lead{font-size:13px}}
</style></head>
<body><header><div>
<div class="tag">Исследования 206–208 &nbsp; / &nbsp; Пороговые взаимодействия</div>
<h1>Когда рост условия помогает</h1>
<p>Можно начать с короткого произведения знаков и по одному добавлять признаки, пока растёт выигрыш на обучении. Как часто поиск восстанавливает скрытое правило и что меняется, когда он становится частью бустинга?</p>
<div class="summary">
<a href="#single"><b>1 680 / 1 920</b>точных решений у growall при двух проходах</a>
<a href="#boost"><b>8 из 8</b>верхних границ ниже нуля в основном сценарии</a>
<a href="#real"><b>5 из 5</b>интервалов включают ноль на 83 знакомых задачах</a>
</div>
<nav><a href="#boost">207 · Ансамбль</a><a href="#single">206 · Один шаг</a><a href="#null">Цена роста</a><a href="#real">208 · Перенос</a></nav>
</div></header>
<main>
<noscript>Для переключения сценариев включите JavaScript. Страница работает без подключения к сети.</noscript>
<section id="boost"><span class="tag">207 &nbsp; / &nbsp; Полная модель</span>
<h2>Прогноз и точность объяснений</h2>
<p class="lead">В GrowingRouteBoost режим hybrid объединяет рост условия с поиском порогов из AlignedRouteBoost (refine). Режим grow оставляет только рост. Для каждого из шести методов провели по 16 парных повторов на сценарий. Из 24 независимых признаков значимы четыре или пять. На обучение отведено 5 120 строк, включая 1 024 для внутренней проверки. Ещё 4 096 строк отвели под тест.</p>
<div class="controls" id="cases" role="group" aria-label="Сценарий ансамбля"></div>
<div class="call" id="law" aria-live="polite"></div>
<div class="grid" id="bars"></div>
<div id="baselines" class="note"></div>
<div class="row"><h3>Разность с контролем</h3><div class="controls" id="metrics" role="group" aria-label="Метрика сравнения"></div></div>
<p class="note">Из оценки hybrid вычитаем оценку контроля. Слева от нуля лучше hybrid. Справа показано, сколько раз hybrid выиграл и проиграл за 16 повторов. Остальные повторы дали ничью.</p>
<div id="effects" aria-live="polite"></div>
<p class="note">Двусторонние парные t-интервалы уровня 99,375%. Поправка Бонферрони учитывает две метрики и четыре основных контроля для первого сценария. Сравнения с grow и остальные сценарии описательные. Повторы разных сценариев связаны общими случайными числами.</p>
<details open><summary>Время CPU и точные вклады</summary>
<div id="speed" class="scroll"></div>
<p>Каждому методу дали шесть конфигураций с пределом 128 шагов на каждую. Время CPU измеряли на обучении. Таблица показывает среднее за повтор. Время зависит от машины. Для трёх маршрутных моделей дополнительно вычислили точные вклады самой модели и их отклонение от истинных вкладов. Прочерк означает, что такую оценку не проводили.</p>
</details>
<details><summary>Как устроены методы и эталон</summary>
<p>В режиме hybrid рост начинается с четырёх кандидатов, по одному для каждого размера набора от одного до четырёх полей. Первичный просмотр ограничен 512 строками, уточнение — 2 048. Только два пути из шести могут изменить сетку раз в четыре шага. Предложенное условие может уступить обычному разбиению по одному полю.</p>
<p>Риск — средняя логарифмическая потеря на тесте с известными вероятностями классов. Эталон объяснений — значения Шепли истинного логита. Для каждого произведения разность поровну делится между полями, изменившими знак. Вклад каждого поля усредняют по четырём опорам. Все модели оценивают на одних 32 строках и восьми парах прямых и обратных перестановок на опору. Ошибка L1 — средняя сумма абсолютных отклонений по полям. Так проверяют соответствие известной функции. Удобство объяснений для людей не измеряли.</p>
</details></section>
<section id="single"><span class="tag">206 &nbsp; / &nbsp; Изолированный поиск</span>
<h2>Какие поля и пороги удалось восстановить</h2>
<p>Восемь независимых равномерных полей. Четыре из них меняют знак при пересечении своего порога. Если произведение знаков положительно, вероятность единицы равна 0,8, иначе 0,2. В сетке из семи границ есть все верные пороги.</p>
<div class="controls" id="rules" role="group" aria-label="Пороги в отдельном поиске"></div>
<div class="controls" id="passes" role="group" aria-label="Число проходов"></div>
<div id="recovery" aria-live="polite"></div>
<details><summary>Варианты поиска и стоимость</summary>
<p>median4 проверяет 70 четвёрок на медианах. anchors4 сравнивает те же четвёрки на трёх общих границах. grow1 начинает с одного поля. seedall выбирает лучший из 162 наборов длины 1–4. growall начинает с того же набора и может его расширить. При росте перебирают кандидатов по одному полю и порогу до четырёх полей. После каждого принятого шага пороги уточняют повторно. Удалений и обменов нет.</p>
<div class="scroll" id="checks"></div></details>
</section>
<section id="null"><span class="tag">206 &nbsp; / &nbsp; Контроль сложности</span>
<h2>Что добавляет рост на шуме</h2>
<p>У поиска нет пустого старта. Даже при независимых метках он обязан выбрать поле. На чистом шуме при двух проходах вариант growall уступил обученной константе во всех 384 повторах. Поиск и оценка коэффициентов используют одни и те же метки.</p>
<div class="controls" id="controls" role="group" aria-label="Закон для контроля сложности"></div>
<div id="over" aria-live="polite"></div>
<p class="note">Здесь везде два прохода. При одном значимом поле порог равен 1/8, амплитуда отклонения вероятности от 0,5 составляет 0,08 для слабого и 0,30 для сильного сигнала. В опыте 206 ожидаемую потерю вычисляли аналитически после одного шага Ньютона. В 207 сетку строят по выборке и обучают ансамбль. Числа потерь из этих опытов напрямую несопоставимы.</p>
</section>
<aside id="real"><span class="note">208 &nbsp; / &nbsp; Граница вывода</span>
<h2>Перенос на реальные задачи не подтверждён</h2>
<p id="transfer"></p><p>Все пять интервалов разности log loss включают ноль. Это описательная проверка на 83 ранее изученных источниках. Результат на синтетической чётности не даёт оснований заменять основную модель.</p></aside>
</main><script>
const data=@@DATA@@
const el=id=>document.getElementById(id)
const labels={hybrid:'hybrid',grow:'grow',refine:'refine',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost'}
const models=['hybrid','refine','catboost','lightgbm','xgboost','grow']
const cases={
interior:['Случайные пороги','Порог каждого из четырёх полей выбран независимо между квантилями 1/8 и 7/8. Логит равен произведению четырёх знаков, умноженному на 1,5.','У hybrid обе ошибки меньше, чем у каждого из четырёх основных контролей. Все восемь верхних границ ниже нуля.'],
edge:['Крайние пороги','У двух полей порог равен квантилю 1/8, у двух других — 7/8.','Все три библиотеки точнее по среднему риску. У hybrid наименьшая средняя ошибка вкладов.'],
partial:['Две медианы','Два поля разделены по медиане, остальные по квантилям 1/8 и 7/8.','У hybrid наименьшие средние значения обеих ошибок.'],
varying:['Переменная сила','Пятый знак меняет множитель четвёрки с 0,25 на 2,75. Пороги равномерны на отрезке от −0,65 до 0,65 в стандартных отклонениях.','Библиотеки уступают по средним обеих ошибок. Разрыв между тремя маршрутными моделями меньше.'],
main:['Сумма эффектов','Истинный логит равен сумме четырёх знаков с коэффициентом 0,75. Взаимодействий нет.','Средний риск у hybrid и refine различается меньше чем на 0,00001.']}
const rules={random:'Случайные',median:'Медианы',quarter:'Четверти',eighth:'Края',mixed:'Смешанные'}
const border={median:'4, 4, 4, 4',quarter:'2, 6, 2, 6',eighth:'1, 7, 1, 7',mixed:'4, 4, 1, 7'}
const sizes=[512,2048,8192], methods=['growall','seedall','grow1','median4','anchors4']
const state={cases:'interior',metrics:'risk',rules:'random',passes:'2',controls:'null'}
const number=(v,d=4)=>v==null?'—':v.toFixed(d).replace('.',',').replace('-','−')
const sign=(v,d=5)=>(v>0?'+':'')+number(v,d)
const interval=(v,d=5)=>sign(v[0],d)+' ['+sign(v[1],d)+' … '+sign(v[2],d)+']'
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length
function buttons(id,items,refresh){
 for(const [key,text] of Object.entries(items)){
  let b=document.createElement('button')
  b.type='button'
  b.textContent=text
  b.setAttribute('aria-pressed',String(key===state[id]))
  b.onclick=()=>{
   state[id]=key
   for(const node of el(id).children)node.setAttribute('aria-pressed',String(node===b))
   refresh()
  }
  el(id).append(b)
 }
}
function table(title,heads,records){
 return `<table><caption>${title}</caption><thead><tr>${heads.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${records.map(row=>`<tr>${row.map((v,i)=>i===0?`<th scope="row">${v}</th>`:typeof v==='object'?`<td class="count" style="--amount:${v.count/1.28}%">${v.count}</td>`:`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`
}
function boost(){
 const c=state.cases,k=state.metrics, group=data.means[c],h=group.hybrid
 el('law').innerHTML=`<strong>${c==='interior'?'Основной сценарий':'Описательное сравнение'} · ${c}</strong>${cases[c][1]} ${cases[c][2]}`
 const sorted=field=>models.slice().sort((a,b)=>group[a][field]-group[b][field])
 el('bars').innerHTML=['risk','error'].map(field=>{
   const high=Math.max(...models.map(m=>group[m][field]))
   const lines=sorted(field).map(m=>`<div class="method ${m==='hybrid'?'key':''}"><span>${labels[m]}</span><div class="track" aria-hidden="true"><i style="width:${100*group[m][field]/high}%"></i></div><strong>${number(group[m][field],field==='risk'?6:4)}</strong></div>`).join('')
   return `<div><h3>${field==='risk'?'Риск · ожидаемый log loss':'Ошибка вкладов · L1'} ↓</h3>${lines}</div>`
 }).join('')
 el('baselines').textContent=`У истинной функции риск ${number(h.bayes,6)}. При оценке её вкладов по перестановкам среднее отклонение от аналитического ответа равно ${number(h.noise)}.`
 const comparisons=models.slice(1).map(m=>({m,...data.intervals[[c,k,m].join('/')]}))
 const scale=Math.max(...comparisons.flatMap(v=>[Math.abs(v.low),Math.abs(v.high)]))*1.07
 const pos=x=>50+50*x/scale
 el('effects').innerHTML=`<div class="forest legend note"><span>Контроль</span><span style="display:flex;justify-content:space-between"><span>${sign(-scale,3)}</span><span>0</span><span>${sign(scale,3)}</span></span><span>Разность и границы</span><span>В / П</span></div>`+
 comparisons.map(v=>`<div class="forest"><b>${labels[v.m]}</b><span aria-hidden="true" class="plot ${v.high<0?'good':v.low>0?'bad':''}"><i style="left:${pos(v.low)}%;width:${pos(v.high)-pos(v.low)}%"></i><b style="left:${pos(v.delta)}%"></b></span><span>${interval([v.delta,v.low,v.high])}</span><span>${v.wins} / ${v.losses}</span></div>`).join('')
 el('speed').innerHTML=table('Обучение, число деревьев с изменённой сеткой и ошибка точных вкладов',['Метод','CPU, с','Деревья','L1'],sorted('cpu').map(m=>[labels[m],number(group[m].cpu,2),number(group[m].modified,2),number(group[m].exact)]))
}
const block=(rule,passes,m)=>sizes.map(n=>data.iso[[rule,passes,m,n].join('/')])
function recovery(){
 const {rules:c,passes:p}=state, get=m=>block(c,p,m)
 const law=c==='random'?'Каждый порог выбирается независимо из семи внутренних границ.':'Пороги в восьмых долях единицы — '+border[c]+'.'
 const count=m=>[m,...get(m).map(v=>({count:v.exact_count}))]
 el('recovery').innerHTML=`<div class="scroll">${table(law+' Число точных решений из 128 при каждом размере выборки.',['Поиск',...sizes],methods.map(count))}</div>`+
 `<p class="note">Заливка показывает долю точных решений. Требуется найти все четыре поля и каждую из четырёх границ. Проход означает одно уточнение порога каждого выбранного поля.</p>`
 const stats=m=>[m,number(mean(get(m).map(v=>v.checks)),1),number(mean(get(m).map(v=>v.risk)),5)]
 el('checks').innerHTML=table('Средние по трём размерам выборки для выбранного закона. Время CPU в этом опыте не измеряли.',['Поиск','Проверки','Потеря'],methods.map(stats))
 const changes=get('growall').map((v,i)=>[sizes[i],sign(v.risk_vs_seedall),number(v.risk_vs_seedall_se,5)])
 el('checks').innerHTML+=table('Парная разность потерь growall минус seedall и стандартная ошибка среднего по 128 повторам.',['Строк','Разность','Ст. ошибка'],changes)
}
function over(){
 const c=state.controls,g=block(c,2,'growall'),s=block(c,2,'seedall')
 const rows=g.map((v,i)=>[sizes[i],s[i].order_4+' → '+v.order_4,v.over_count,sign(v.change,6)])
 el('over').innerHTML=`<div class="scroll">${table('Четыре поля до и после роста, число избыточных условий после роста из 128 и разность потерь с константой.',['Строк','Четвёрки','Избыток','Δ потери'],rows)}</div>`+
 `<p class="note">Избыточное условие содержит больше полей, чем истинное. Положительная разность означает, что константа точнее. При 2 048 строках и выбранном законе она выиграла у growall в ${Math.round(g[1].worse*128)} из 128 повторов.</p>`
}
buttons('cases',Object.fromEntries(Object.entries(cases).map(([k,v])=>[k,v[0]])),boost)
buttons('metrics',{risk:'Риск',error:'Ошибка вкладов'},boost)
buttons('rules',rules,recovery)
buttons('passes',{1:'Один проход',2:'Два прохода'},recovery)
buttons('controls',{null:'Шум',weak:'Слабый сигнал',main:'Сильный сигнал'},over)
boost()
recovery()
over()
el('transfer').textContent='Средняя разность log loss между hybrid и AlignedRouteBoost составила '+interval(data.transfer,6)+'.'
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    content = build()
    if args.build:
        OUTPUT.write_bytes(content)
    require(OUTPUT.read_bytes() == content, "Growth.html differs from its verified summaries")
    print("Growth.html verified")
