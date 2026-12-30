"""Build the standalone paired comparisons. Run from any directory with Python 3."""
import argparse
import csv
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2] / "results"
OUTPUT = ROOT / "074/BoostPaths-071-074.html"
PANELS = [
    ("074", "first", 25, "Новые таблицы, по одной модели",
     "Основное сравнение 074. Три разбиения каждой из 25 дополнительных таблиц Rdatasets. Преобладают обследования. Модель и протокол зафиксированы до обучения на панели. У всех методов по два пути с общей процедурой выбора длины и веса."),
    ("074", "ensemble", 25, "Новые таблицы, лимит CPU",
     "Дополнительная оценка на тех же 25 таблицах. Общий потолок CPU для принятых моделей равен максимуму из 0,25 с и отдельных стоимостей первых моделей. Прогноз и попытка сверх лимита учтены отдельно."),
    ("073", "ensemble", 84, "Ансамбли с лимитом CPU",
     "Знакомые источники 072, два новых разбиения. Для каждого разбиения общий лимит CPU принятых моделей равен максимуму из 0,25 с и стоимости первых шести обучений по отдельности. Реальные затраты различаются. Прогноз и попытка сверх лимита учитываются отдельно."),
    ("073", "first", 84, "Первые модели",
     "Те же разбиения, что у ансамблей 073. По одной модели на метод до добавления новых участников. Стоимость обучения может различаться."),
    ("072", "transfer", 84, "Перенос на знакомые источники",
     "Три разбиения на источниках из предыдущих исследований проекта. Эти задачи не входили в пилот. Время обучения не выравнивали."),
    ("072", "challenge", 12, "После просмотра результатов 071",
     "Повтор на тех же 12 задачах после вскрытия результатов 071. Семь задач с фиксированной границей. Выводы описательные, независимой репликации здесь нет."),
    ("072", "pilot", 20, "Пилот двух путей",
     "Те же 20 таблиц и разбиения, что в разработке 071. Изменения внесены после анализа 071. Оба пути обучаются заново, их логиты взвешены по внутренней проверке."),
    ("071", "external", 12, "Отложенные задачи и сдвиги",
     "Пять задач с повторными разбиениями и семь с фиксированной границей, включая разделение по времени и территории. На covertype отложена одна территория целиком. Отдельные большие ошибки могут заметно сдвигать среднее."),
    ("071", "development", 20, "Разработка ContrastBoost",
     "Знакомые задачи, три разбиения. Конфигурацию и длину выбирали на части обучающих данных. Сравнение при общем числе конфигураций, время различается."),
]
METRICS = ("logloss", "brier", "auc", "cpu")


def records(path, stage):
    with path.open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["stage"] == stage]


def panel(series, stage, n, title, note):
    root = ROOT / series
    prefix = "challenge_" if stage == "challenge" else ""
    target = "split" if series == "071" else "sparse"
    controls = ["catboost", "lightgbm", "xgboost"]
    controls += ["tree", "train"] if series == "071" else ["trees", "soft"]
    tasks = {}
    for r in records(root / (prefix + "tasks.csv"), stage):
        key, model = r["task"], r["model"]
        size = [float(r[k]) for k in ("n_train", "n_test", "features", "splits")]
        values = [float(r[k]) for k in METRICS]
        row = tasks.setdefault(key, {"size": size, "m": {}})
        if (row["size"] != size or model in row["m"] or min(size) <= 0
                or not all(isfinite(x) and x >= 0 for x in size + values)):
            raise ValueError(f"{stage}/{key}/{model}: invalid or unpaired data")
        row["m"][model] = values
    if len(tasks) != n or any(set(t["m"]) != {target, *controls} for t in tasks.values()):
        raise ValueError(f"{stage}: incomplete panel")
    # CSVs have 12 significant digits. Recover full precision near the tie threshold.
    archive = root / ("challenge.jsonl.gz" if prefix else "runs.jsonl.gz")
    raw = {}
    with gzip.open(archive, "rt", encoding="utf-8") as file:
        for r in map(json.loads, file):
            if series not in ("073", "074") and r["stage"] != stage:
                continue
            scores = r[stage] if series in ("073", "074") else r
            key = r["task"], r["model"]
            raw.setdefault(key, []).append([scores[k] for k in METRICS[:3]])
            if stage == "ensemble":
                tasks[key[0]]["m"][key[1]].append([r["members"], r["limit"], r["excluded_cpu"]])
    for task, row in tasks.items():
        for model, values in row["m"].items():
            samples = raw[task, model]
            if len(samples) != row["size"][3]:
                raise ValueError("Inconsistent split counts")
            for i, exact in enumerate(map(mean, zip(*samples))):
                if abs(values[i] - exact) > 1e-10:
                    raise ValueError(f"{stage}/{task}/{model}: table differs from archive")
                values[i] = exact
            if stage == "ensemble":
                values[4:] = list(map(mean, zip(*values[4:])))
    ci = {}
    for effect in records(root / (prefix + "effects.csv"), stage):
        c = effect["model"]
        if c != target:
            ds = [t["m"][target][0] - t["m"][c][0] for t in tasks.values()]
            if abs(mean(ds) - float(effect["delta"])) > 1e-10:
                raise ValueError(f"{stage}/{c}: inconsistent means")
            if (sum(x < -1e-12 for x in ds) != int(effect["wins"])
                    or sum(x > 1e-12 for x in ds) != int(effect["losses"])):
                raise ValueError(f"{stage}/{c}: inconsistent win count")
            ci[c] = [float(effect[k]) for k in ("low", "high", "level")]
    if set(ci) != set(controls):
        raise ValueError(f"{stage}: incomplete intervals")
    return dict(title=series + " · " + title, stage=stage, primary=target, controls=controls,
                note=note, tasks=tasks, ci=ci)


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoostPaths · 071–074 · Сравнение алгоритмов</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#182936;font:15px/1.5 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums;--win:#007967;--loss:#b54525;--muted:#526574;--line:#dce1de}
main{width:min(1190px,94%);margin:0 auto 50px}header{background:#122b36;color:#fff;padding:22px max(calc(50% - 595px),3%) 26px}
.brand{font-size:13px;font-weight:650;letter-spacing:1.6px;color:#a6e7d5;display:flex;align-items:center;gap:12px}
h1,h2,p{margin:0}h1{font-size:clamp(23px,3vw,34px);line-height:1.23;letter-spacing:-.7px;margin:12px 0 7px}
header p{color:#d0dfe4}h2{font-size:19px;letter-spacing:-.2px;margin:3px 0 7px}
.controls{display:grid;grid-template-columns:1.85fr 1fr 1fr;gap:16px;margin:18px 0 10px}
label,small,.muted,footer{font-size:13px;color:var(--muted)}label{font-weight:600}
select,input,button{font:inherit;color:inherit}select,input{padding:9px 10px;border:1px solid #b5c3c4;border-radius:6px;background:#fff;color:#152f3e;width:100%;margin-top:5px;font-size:15px}select,button,summary{cursor:pointer}
:focus-visible{outline:3px solid #267ecc;outline-offset:1px}
#note{font-size:14px;color:#425869;max-width:1070px}
section,.stats{margin-top:17px;background:#fff;border:1px solid var(--line);border-radius:11px;padding:20px 24px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:18px 0}
.stat{padding:0 22px;display:grid;gap:2px}.stat+.stat{border-left:1px solid var(--line)}.stat strong{font-size:clamp(21px,2.4vw,30px);letter-spacing:-.6px;font-weight:640}
.win{color:var(--win)}.loss{color:var(--loss)}
.duo{display:grid;grid-template-columns:1.45fr 1fr;gap:25px}.duo aside{border-left:1px solid var(--line);padding-left:24px}
#explanation{margin:10px 0;font-size:15px}aside small{display:block;margin:10px 0}
.cols,.head{display:grid;align-items:center;gap:12px;grid-template-columns:145px 80px 1fr 105px 100px 100px}
.comparison{display:grid;align-items:center;gap:10px;grid-template-columns:128px 1fr 94px;width:100%;border:0;background:none;text-align:left;border-radius:4px;padding:6px 9px;font-size:14px}
.comparison:hover,.comparison[aria-pressed=true]{background:#e8f1f0;font-weight:650}
.plot{position:relative;height:22px;background:linear-gradient(to right,transparent calc(50% - .5px),#86949c calc(50% - .5px),#86949c calc(50% + .5px),transparent calc(50% + .5px))}
.line,.point,.bar{position:absolute;background:currentColor;top:calc(50% - 1.5px);height:3px}
.point{height:10px;width:10px;top:calc(50% - 5px);margin-left:-5px;border-radius:50%}
.bar{top:calc(50% - 5px);height:10px;border-radius:2px}
.top{display:flex;justify-content:space-between;align-items:center;gap:15px;margin-bottom:10px}.top input{max-width:215px}
.head{background:#f2f5f4;position:sticky;top:0;z-index:2;padding:11px 9px;color:#465963;font-size:12px;font-weight:650}
.cols{padding:5px 9px;font-size:14px}.cols>:first-child{overflow-wrap:anywhere;font-weight:550}
.head>*,.cols>*,.comparison>:last-child{text-align:right}.head>:first-child,.cols>:first-child{text-align:left}
.range{display:flex;justify-content:space-between;font-size:11px}
details{border-bottom:1px solid #e6e9e7}details:hover,details[open]{background:#f5f8f7}
details[open] summary{font-weight:650}summary::-webkit-details-marker{display:none}
summary>:first-child:before{content:'＋ ';color:var(--muted)}details[open] summary>:first-child:before{content:'− '}
.more{padding:8px 14px 14px 25px;font-size:13px;color:#405966;display:grid;gap:5px}
footer{padding:16px 3px}.badge{display:inline-block;background:#eff3f2;padding:4px 8px;border-radius:3px;font-size:13px}
@media(max-width:870px){.duo{grid-template-columns:1fr;gap:15px}.duo aside{border-left:0;border-top:1px solid var(--line);padding:12px 0 0}.controls{grid-template-columns:1fr 1fr;gap:8px}.controls label:first-child{grid-column:1/-1}.stat{padding:0 12px}.cols,.head{grid-template-columns:122px 68px 1fr 92px}.extra{display:none}}
@media(max-width:620px){.stats{grid-template-columns:1fr 1fr;row-gap:12px}.stat:nth-child(3){border:0}.top{align-items:stretch;flex-direction:column;gap:3px}.top input{max-width:100%}section{padding:12px 10px}.cols,.head{grid-template-columns:minmax(82px,1fr) 1.3fr 78px;padding:8px 2px;font-size:12px;gap:5px}.size{display:none}.comparison{grid-template-columns:95px 1fr 81px;padding:6px 3px;font-size:13px}.range{font-size:9px}.range span:nth-child(2){display:none}.more{padding:8px}.controls select{font-size:14px}.stat small{font-size:12px}}
</style></head>
<body><header><div class="brand"><svg width="35" height="19" viewBox="0 0 35 19" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M1 16L10 6 19 11 34 1M1 18L11 14 19 16 34 8"/></svg>BOOSTPATHS &nbsp; / &nbsp; 071–074</div>
<h1>Как меняется качество от задачи к задаче</h1>
<p>Бинарная классификация на таблицах. Сравнения внутри одной панели, равный вес задач.</p></header>
<main><div class="controls">
<label>Исследование и панель<select id="stage"></select></label>
<label>Соперник<select id="other"></select></label>
<label>Метрика<select id="metric"><option>Log Loss</option><option>Brier</option><option>ROC AUC</option></select></label>
</div><p id="note"></p>
<div id="stats" class="stats" aria-live="polite"></div>
<section class="duo"><div><h2 id="heading"></h2><div id="comparisons"></div><small id="legend"></small></div>
<aside><h2>Как читать результат</h2><div id="direction"></div><p id="explanation"></p><small id="uncertainty"></small></aside></section>
<section><div class="top"><div><h2 id="caption"></h2><p class="muted">Раскройте строку для подробностей. Поиск меняет только список.</p></div><input id="query" type="search" aria-label="Поиск по названию задачи" placeholder="Найти задачу"></div>
<div class="head"><span>Задача</span><span class="size">Обучение</span><span class="range" id="axis"></span><span>Разность Δ</span><span class="extra" id="ourLabel"></span><span class="extra" id="theirLabel"></span></div>
<div id="tasks"></div></section>
<footer>Все значения по задаче усреднены по её разбиениям. Размеры выборок округлены. Средние панелей не объединяются, часть источников повторяется. Ничья при |Δ| ≤ 10⁻¹². Результаты экспериментов 071–074 · локальный отчёт без сетевых запросов.</footer></main>
<script>
'use strict';
const panels = __DATA__;
const el=id=>document.getElementById(id);
const labels={split:"split",sparse:"sparse",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost",trees:"trees",soft:"soft",train:"train",tree:"tree"};
const fmt=(x,n=6)=>x.toLocaleString("ru-RU",{minimumFractionDigits:n,maximumFractionDigits:n});
const signed=x=>Math.abs(x)<=1e-12?"0":(x>0?"+":"−")+(Math.abs(x)<0.0000005?Math.abs(x).toExponential(2):fmt(Math.abs(x)));
const esc=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const stat=(key,value,note,cls="")=>'<div class="stat"><small>'+key+'</small><strong class="'+cls+'">'+value+'</strong><small>'+note+'</small></div>';
const cls=(d,k)=>Math.abs(d)<=1e-12?"":(k===2?d>0:d<0)?"win":"loss";
const left=(d,r)=>50+48*d/r;
const line=(a,b,r,type)=>'<i class="'+type+'" style="left:'+left(a,r)+'%;width:'+(48*(b-a)/r)+'%"></i>';
function compare(p,c,k){
  const rows=Object.entries(p.tasks).map(([name,t])=>{
    const a=t.m[p.primary],b=t.m[c];
    return {name,size:t.size,a,b,d:a[k]-b[k]};
  }).sort((x,y)=>x.d-y.d||x.name.localeCompare(y.name));
  const delta=avg(rows.map(t=>t.d));
  const [lo,hi,level]=k===0?p.ci[c]:[delta,delta,0];
  return {c,rows,delta,lo,hi,level};
}
let selected, scale;
function list(){
  const q=el("query").value.trim().toLowerCase(), k=el("metric").selectedIndex;
  const p=panels[el("stage").selectedIndex], c=selected.c;
  const rows=selected.rows.filter(t=>t.name.toLowerCase().includes(q));
  el("caption").textContent="Задачи по возрастанию Δ · "+rows.length+" из "+selected.rows.length;
  el("tasks").innerHTML=rows.map(({name,size,a,b,d})=>{
    const color=cls(d,k);
    let more='<span>Обучение '+fmt(size[0],0)+' · тест '+fmt(size[1],0)+' · признаков '+fmt(size[2],0)+' · разбиений '+size[3]+'</span>';
    for(const [m,v] of [[p.primary,a],[c,b]]){
      more+='<span><b>'+labels[m]+'</b> · Log Loss '+fmt(v[0])+' · Brier '+fmt(v[1])+' · AUC '+fmt(v[2])+' · CPU обучения '+fmt(v[3],3)+' с';
      if(v.length>4)more+=' · принято моделей '+fmt(v[4],1)+' · лимит '+fmt(v[5],3)+' с · исключено '+fmt(v[6],3)+' с CPU';
      more+='</span>';
    }
    return '<details><summary class="cols"><span>'+esc(name)+'</span><span class="size">'+fmt(size[0],0)+'</span><span class="plot '+color+'">'+line(Math.min(0,d),Math.max(0,d),scale,"bar")+'</span><span class="'+color+'">'+signed(d)+'</span><span class="extra">'+fmt(a[k])+'</span><span class="extra">'+fmt(b[k])+'</span></summary><div class="more">'+more+'</div></details>';
  }).join("")||'<p class="muted">Совпадений нет. Измените запрос.</p>';
}
function render(){
  const p=panels[el("stage").selectedIndex],c=el("other").value,k=el("metric").selectedIndex;
  const metric=el("metric").options[k].text, base=p.primary, target=labels[c];
  const contrasts=p.controls.map(m=>compare(p,m,k));
  selected=contrasts.find(e=>e.c===c);
  const {rows,delta,lo,hi,level}=selected;
  const range=Math.max(1e-12,...contrasts.flatMap(t=>[Math.abs(t.lo),Math.abs(t.hi)]));
  scale=Math.max(1e-12,...rows.map(t=>Math.abs(t.d)));
  const wins=rows.filter(t=>cls(t.d,k)==="win").length,losses=rows.filter(t=>cls(t.d,k)==="loss").length;
  const a=avg(rows.map(t=>t.a[k])),b=avg(rows.map(t=>t.b[k]));
  el("note").textContent=p.note;
  el("stats").innerHTML=stat(metric+" · "+base,fmt(a),base==="split"?"ContrastBoost":"PathContrastBoost")
  +stat(metric+" · "+target,fmt(b),"Среднее по задачам")
  +stat("Средняя разность Δ",signed(delta),base+" − "+target,cls(delta,k))
  +stat("Победы "+base,wins+" / "+rows.length,"Поражений "+losses+" · ничьих "+(rows.length-wins-losses));
  el("heading").textContent="Δ "+metric+" относительно каждого соперника";
  el("comparisons").innerHTML=contrasts.map(t=>
    '<button type="button" class="comparison" data-name="'+t.c+'" aria-pressed="'+(c===t.c)+'"><span>'+labels[t.c]+'</span><span class="plot '+cls(t.delta,k)+'">'+line(t.lo,t.hi,range,"line")+'<i class="point" style="left:'+left(t.delta,range)+'%"></i></span><span>'+signed(t.delta)+'</span></button>').join("");
  el("legend").textContent=k===0?"Точка показывает среднюю разность, отрезок — парный t-интервал. Выберите строку для сравнения.":"Точки показывают средние разности. Выберите строку для сравнения.";
  el("direction").innerHTML='<span class="win">В пользу '+base+'</span> при Δ '+(k===2?'&gt;':'&lt;')+' 0 · <span class="loss">в пользу соперника</span> при Δ '+(k===2?'&lt;':'&gt;')+' 0';
  el("explanation").textContent=k===0?"Интервал "+fmt(100*level,2)+"% для разности с "+target+" от "+signed(lo)+" до "+signed(hi)+". "+(lo<=0&&hi>=0?"Интервал включает ноль.":hi<0?"Обе границы ниже нуля.":"Обе границы выше нуля."):"Дополнительная метрика. "+(k===2?"Более высокий ROC AUC означает лучшее ранжирование.":"Меньший Brier означает меньшую среднеквадратичную ошибку вероятностей.");
  el("uncertainty").textContent=(k===0?"Для трёх библиотек уровень 98,33%, для двух внутренних сравнений 97,50%. ":"")+"Интервалы по задачам приблизительны. Повторные разбиения не считаются отдельными источниками. "+(base==="split"?"tree оставляет только деревья, train выбирает поправку на строках поиска.":"trees сохраняет два древесных пути, soft снижает штраф за конкурирующую поправку.");
  el("axis").innerHTML="<span>"+signed(-scale)+"</span><span>0</span><span>"+signed(scale)+"</span>";
  el("ourLabel").textContent=base;el("theirLabel").textContent=target;
  list();
}
function choosePanel(){
  const controls=panels[el("stage").selectedIndex].controls,prev=el("other").value;
  el("other").innerHTML=controls.map(m=>'<option value="'+m+'">'+labels[m]+'</option>').join("");
  el("other").value=controls.includes(prev)?prev:controls[0];
  el("query").value="";render();
}
el("stage").innerHTML=panels.map(p=>"<option>"+esc(p.title)+"</option>").join("");
el("stage").onchange=choosePanel;
el("metric").onchange=el("other").onchange=render;
el("query").oninput=list;
el("comparisons").onclick=e=>{
  const button=e.target.closest("button");
  if(button){el("other").value=button.dataset.name;render();el("comparisons").querySelector('[aria-pressed="true"]').focus({preventScroll:true});}
};
choosePanel();
</script></body></html>"""


def build():
    panels = [panel(*args) for args in PANELS]
    payload = json.dumps(panels, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", r"\u003c")).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check saved HTML against input tables")
    args = parser.parse_args()
    content = build()
    if args.check:
        if OUTPUT.read_bytes() != content:
            raise SystemExit("HTML differs from current data")
    else:
        OUTPUT.write_bytes(content)
    print(f"{OUTPUT}: {len(content)} bytes, {len(PANELS)} panels")
