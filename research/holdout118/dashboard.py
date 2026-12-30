"""Generate and validate the self-contained 118/119 companion (Python + Node.js)."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess


ROOT = Path(__file__).resolve().parents[2] / "results"
DEST = ROOT / "118" / "Benchmark.html"
LIBS = ("catboost", "lightgbm", "xgboost")
METHODS = (*LIBS, "compact_six")


def _archive(series, files):
    folder = ROOT / series
    checks = json.loads((folder / "checksums.json").read_bytes())
    expected = {"protocol.json", "runs.jsonl.gz", *(name + ".csv" for name in files)}
    if series == "119":
        expected.add("118")
    if set(checks) != expected:
        raise ValueError(f"Unexpected {series} registry")
    for name, digest in checks.items():
        path = ROOT / "118/checksums.json" if name == "118" else folder / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed archive input: {path}")

    def convert(v):
        if not v:
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v

    result = {}
    for name in files:
        with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as src:
            result[name] = [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(src)]
    return result


def _index(rows):
    tasks = {}
    for r in rows:
        models = tasks.setdefault(r["task"], {})
        if r["model"] in models:
            raise ValueError("Duplicate method")
        models[r["model"]] = r
    return tasks


def _data():
    panel = _archive("118", ["means", "tasks", "effects", "strata", "native"])
    audit = _archive("119", ["effects", "summary", "tasks", "coalitions"])
    tasks = _index(panel["tasks"])
    explanations = _index(audit["tasks"])
    if len(tasks) != 24 or tasks.keys() != explanations.keys():
        raise ValueError("Misaligned panels")
    names = {"joint", *METHODS}
    for task, records in tasks.items():
        wanted = names | ({"catboost_native"} if records["joint"]["categorical"] else set())
        if set(records) != wanted or set(explanations[task]) != names:
            raise ValueError("Missing or unexpected method")
        if any(v["splits"] != 3 for v in records.values()):
            raise ValueError("Incomplete repeats")
    comps = []
    for row in panel["effects"] + panel["native"] + panel["strata"]:
        group = row.get("group", "all")
        pairs = {}
        for task, records in tasks.items():
            joint = records["joint"]
            if ((group == "small" and joint["n_train"] > 2000)
                    or (group == "large" and joint["n_train"] <= 2000)
                    or (group == "categorical" and not joint["categorical"])):
                continue
            ref = row["reference"]
            if ref == "catboost_native_if_categorical":
                ref = "catboost_native" if joint["categorical"] else "catboost"
            pairs[task] = [records[row["model"]], records[ref]]
        deltas = [a["logloss"] - b["logloss"] for a, b in pairs.values()]
        loo = [(sum(deltas) - d) / (len(deltas)-1) for d in deltas]
        if (len(deltas) != row["tasks"] or abs(mean(deltas)-row["delta"]) > 1e-10
                or abs(max(loo)-row["loo_high"]) > 1e-10 or abs(min(loo)-row["loo_low"]) > 1e-10
                or sum(v < -1e-12 for v in deltas) != row["wins"]):
            raise ValueError("Inconsistent 118 contrasts")
        comps.append(dict(summary=row, tasks={k: v[1]["model"] for k, v in pairs.items()}))
    eligible = {k: v for k, v in explanations.items() if v["joint"]["eligible"]}
    if len(eligible) != 21 or len(comps) != 15 or len(audit["effects"]) != 12:
        raise ValueError("Unexpected coverage")
    if set(tasks) - set(eligible) != {"bd1988", "landmark", "meteorite"}:
        raise ValueError("Changed explanation groups")
    primary = [r for r in panel["effects"] if r["family"] == "libraries"]
    if (len(primary) != 3 or any(r["confirmed"] or not r["loo_negative"]
                                or r["best"] != "solder" for r in primary)):
        raise ValueError("Revisit the primary findings before publishing")
    if any(not r["low"] < 0 < r["high"] for r in panel["native"]):
        raise ValueError("Revisit the native control before publishing")
    for row in audit["effects"]:
        ref, metric = row["competitor"], row["metric"]
        sign = 1 if metric == "fraction90" else -1
        gaps = [sign*(v["joint"][metric]-v[ref][metric]) for v in eligible.values()]
        if abs(mean(gaps)-row["harm"]) > 1e-10 or (row["upper"] < .03) != row["pass_3pp"]:
            raise ValueError("Inconsistent 119 contrasts")
    return dict(tasks=tasks, comps=comps, means=panel["means"], audit=eligible,
                effects=audit["effects"], summary=audit["summary"])


def render():
    data = json.dumps(_data(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = HTML.replace("@DATA@", data.replace("<", r"\u003c"))
    script = page.split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "--check"], input=script.encode(), check=True)
    subprocess.run(["node"], input=(STUB+script+CHECK).encode(), check=True)
    return page.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = render()
    if args.build:
        DEST.write_bytes(html)
    elif DEST.read_bytes() != html:
        raise ValueError("Benchmark.html does not match the two archives")
    print("118/119 OK: archives, 15 contrasts, 24 tasks, 12 explanation checks, Node.js controls")


STUB = r"""
const assert=require("node:assert/strict"),elements={};
const document={getElementById:k=>elements[k]??={value:'0',innerHTML:'',textContent:''}};
"""

CHECK = r"""
for(let i=0;i<D.comps.length;i++){
 for(const mode of ['delta','name','size','influence']){
  $('order').value=mode;chooseContrast(i);
  assert.equal(($('rows').innerHTML.match(/data-task=/g)||[]).length,D.comps[i].summary.tasks);
  for(const name of Object.keys(D.comps[i].tasks))pick(name);
 }
}
for(const m of Object.keys(metrics))for(const r of refs){
 $('metric').value=m;$('ref').value=r;explain();
 assert.equal(($('breakdown').innerHTML.match(/data-task=/g)||[]).length,21);
}
for(const el of Object.values(elements))assert(!/NaN|undefined|Infinity/.test(el.innerHTML));
"""

HTML = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PairedTableBoost · 24 задачи · BoostPaths 118 и 119</title>
<style>
:root{--ink:#172e3c;--dim:#516673;--line:#dce4e6;--teal:#086f62;--green:#def3eb;--red:#a23922;--sand:#f9eae1;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:var(--ink);font:15px/1.48 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,nav{max-width:1180px;padding:0 24px;margin:auto}
header{background:#152e40;color:white}
nav,.flex,footer,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav{height:45px;font-size:13px;gap:20px}
nav strong{margin-right:auto;letter-spacing:.08em}
a{color:#305398;text-underline-offset:3px}
nav a{color:#e5f1fb;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3.2vw,40px);line-height:1.15;letter-spacing:-.04em}
h2{font-size:23px;line-height:1.26;letter-spacing:-.022em}
h3{font-size:18px}
p+p{margin-top:7px}
.hero{margin:22px 0 16px}
.hero p{font-size:16px;margin-top:8px;max-width:970px}
section,.card{background:white;border:1px solid var(--line);border-radius:13px;padding:18px 22px;margin-top:15px;scroll-margin-top:12px}
.flex{justify-content:space-between}
.small,small,th,footer{font-size:13px;color:var(--dim)}
.tag{color:var(--teal);font-weight:700;font-size:11px;letter-spacing:.11em;text-transform:uppercase;margin-bottom:3px}
.banner{display:grid;grid-template-columns:repeat(4,1fr);background:#19394c;padding:14px 0;color:#d4e5e9;font-size:14px;border-radius:12px}
.banner div{padding:0 20px}
.banner div+div{border-left:1px solid #446477}
.banner b{display:block;color:white;font:600 24px/1.4 var(--mono)}
.banner div:first-child b{color:#94ebd7}
.lead{margin:7px 0 11px;color:var(--dim);font-size:14px}
.legend{display:flex;flex-wrap:wrap;justify-content:space-between;font-size:13px;color:var(--dim);margin-top:10px}
.ok{color:var(--teal)}
.bad{color:var(--red)}
.wrap{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;text-align:right}
td,th{padding:8px 10px;border-bottom:1px solid #e6ecee}
th{font-weight:600;white-space:normal;vertical-align:bottom}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border:none}
td{font-variant-numeric:tabular-nums}
td.n,.n{font:14px var(--mono)}
tr.selected td{background:#e8f6f1}
button,select{cursor:pointer;background:white;font:inherit;font-weight:600;color:var(--ink);padding:6px 10px;border:1px solid #b7c8cd;border-radius:7px;min-height:34px}
select{max-width:100%;font-size:14px}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #e59f2a;outline-offset:3px}
button:hover,select:hover{border-color:var(--teal);color:var(--teal)}
.pick{border:0;background:transparent;padding:0;min-height:20px;color:#245387;text-decoration:underline;text-underline-offset:3px;text-decoration-color:#bccadb}
.plot{width:35%;min-width:195px}
.bar{height:22px;position:relative;background:linear-gradient(to right,#f1f5f5 49.8%,#718c98 49.8%,#718c98 50.2%,#f1f5f5 50.2%);border-radius:3px}
.bar b,.bar i,.bar em{position:absolute;display:block}
.bar b{top:3px;bottom:3px;background:var(--k)}
.bar i{top:50%;height:3px;transform:translateY(-50%);background:#557885}
.bar i:before,.bar i:after{content:"";position:absolute;top:-4px;width:2px;height:11px;background:#557885}
.bar i:after{right:0}
.bar i:before{left:0}
.bar em{top:50%;height:10px;width:10px;transform:translate(-50%,-50%);border-radius:50%;background:var(--teal);outline:1px solid white}
.note{padding:11px 14px;background:#eef3f6;border-radius:8px;margin-top:11px;font-size:14px}
.note strong{white-space:nowrap}
.info{padding-top:10px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0 10px}
.stats div{border-radius:8px;padding:9px 13px;background:#f1f5f6;font-size:13px;color:var(--dim)}
.stats strong{display:block;font:600 18px/1.5 var(--mono);color:var(--ink)}
.grid{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(0,1fr);gap:18px;align-items:start}
aside{background:#f1f5f6;border-radius:10px;padding:15px;position:sticky;top:10px}
aside table{font-size:13px}
aside th,aside td{padding:6px 4px}
aside .n{font-size:13px}
aside p{font-size:14px;margin-top:10px}
.scroller{overflow:auto;max-height:535px}
.scroller thead th{position:sticky;top:0;background:white;z-index:2}
.scroller td{padding:5px 8px}
.scroller tr:hover td{background:#eef5f8}
.scroller .plot{width:53%;min-width:130px}
.scroller button{font-size:14px}
label{font-size:13px;color:var(--dim);display:flex;flex-direction:column;gap:3px}
details{border-top:1px solid var(--line);margin-top:12px;padding-top:10px}
summary{cursor:pointer;font-weight:600;color:#245387;font-size:14px}
.audit{border-top:4px solid #455d90}
.badge{font-size:12px;border-radius:5px;padding:3px 7px;background:var(--green);font-weight:600}
.badge.bad{background:var(--sand)}
footer{padding:20px 2px 38px;gap:15px}
@media(max-width:930px){
 .grid{grid-template-columns:1fr}
 aside{position:static;order:-1}
 .banner div{padding:0 12px}
 .stats strong{font-size:16px}
 .banner b{font-size:22px}
}
@media(max-width:700px){
 main,nav{padding:0 12px}
 nav{gap:10px;font-size:12px}
 .hero p{font-size:15px}
 section{padding:14px}
 .stats,.banner{grid-template-columns:repeat(2,1fr);row-gap:12px}
 .banner div:nth-child(3){border:0}
 .banner{font-size:13px}
 .stats div{padding:7px}
 .stats strong{font-size:15px}
 th,td{padding:6px}
 .wrap,.scroller{margin:0 -6px}
 .wrap td:first-child,.wrap th:first-child{position:sticky;left:0;background:white;z-index:1}
 .line,label{width:100%;min-width:0}
 select{font-size:13px}
 .scroller .plot{min-width:115px}
 .scroller td{padding:5px 4px}
 .scroller .n,.scroller button{font-size:12px}
 .scroller .hide{display:none}
}
</style></head>
<body><header><nav><strong>BOOSTPATHS</strong><a href="#main">118 · Качество</a><a href="#tasks">Задачи</a><a href="#audit">119 · Объяснения</a></nav></header>
<main><div class="hero"><h1>PairedTableBoost на 24 реальных задачах</h1>
<p>У модели наименьшая средняя Log Loss среди пяти методов. Во всех трёх сравнениях с библиотеками интервалы включают ноль. <b>Преимущество не подтверждено.</b></p></div>
<div class="banner" id="top"></div>
<section id="main">
<div class="flex"><div><div class="tag">118 · Общая числовая матрица</div><h2>Разность Log Loss и её неопределённость</h2></div><a class="small" href="#tasks">По отдельным задачам ↓</a></div>
<p class="lead">Из потери PairedTableBoost вычитаем потерю соперника. Точка показывает среднее по задачам, отрезок — парный интервал Стьюдента. Нулевая линия посередине.</p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Победы / поражения</th><th class="plot">← лучше PairedTableBoost · хуже →</th><th>Среднее Δ</th><th>Интервал</th><th>Уровень</th></tr></thead><tbody id="forest"></tbody></table></div>
<p class="small info">Первые три сравнения первичные, с поправкой Бонферрони. Внутренний контроль CompactBoostSix рассматривается отдельно. Единица анализа — задача после усреднения трёх внешних разбиений. Веса задач одинаковы.</p>
<div class="note">После исключения любой одной задачи средняя разность остаётся отрицательной во всех четырёх сравнениях. При этом ни одна верхняя граница не опустилась ниже нуля. Сильнее всего на сравнения с библиотеками влияет <b>solder</b>. Без этой задачи средняя разность с CatBoost меняется с −0,001661 до −0,000424.</div>
<details open><summary>Время и вторичные показатели</summary>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Log Loss ↓</th><th>Brier ↓</th><th>AUC ↑</th><th>Ранг ↓</th><th>CPU, с ↓</th><th>Прогноз, мс ↓</th></tr></thead><tbody id="means"></tbody></table></div>
<p class="small info">У каждого метода шесть траекторий с внутренним подбором. Время CPU на подгонку не уравнивали. Для тестового прогноза указано прошедшее время на весь тест. Подготовка данных и прогрев исключены.</p></details>
</section>
<section>
<div class="tag">118 · Дополнительный контроль</div>
<h2>CatBoost с исходными категориями</h2>
<p class="lead">На 19 задачах CatBoost обучали дополнительно на исходных полях. В сравнении по всей панели на пяти чисто числовых задачах взят обычный CatBoost. Правило зафиксировано до обучения.</p>
<div class="wrap"><table><thead><tr><th>Сравнение с нативным CatBoost</th><th>Задач</th><th>Победы / поражения</th><th>Δ Log Loss</th><th>Интервал 95%</th></tr></thead><tbody id="native"></tbody></table></div>
<p class="small info">В этих строках из потери указанного метода вычитается потеря CatBoost с нативными категориями там, где они есть. Все три интервала описательные, без поправки, и включают ноль.</p>
<p class="small" id="nativeTime"></p>
</section>
<section id="tasks">
<div class="flex"><div><div class="tag">118 · Вклад отдельных источников</div><h2>Где меняется результат</h2></div>
<a class="small" href="#main">К первичным сравнениям ↑</a></div>
<div class="line" style="margin-top:12px">
<label>Сравнение<select id="comp" onchange="chooseContrast(Number(this.value))"></select></label>
<label>Сортировка<select id="order" onchange="sortTasks()"><option value="delta">От выигрыша к проигрышу</option><option value="influence">По влиянию на среднее</option><option value="name">По названию</option><option value="size">По размеру обучения</option></select></label></div>
<div class="stats" id="stats"></div>
<p class="lead" id="contrast"></p>
<div class="grid">
<div class="scroller"><table><thead><tr><th>Задача</th><th class="hide">Обучение</th><th class="plot">← меньше Δ · больше Δ →</th><th>Δ</th></tr></thead><tbody id="rows"></tbody></table></div>
<aside id="focus" aria-live="polite"></aside>
</div>
<p class="small info">Выберите название задачи для оценки влияния. В столбце обучения показано среднее число строк внешней обучающей части, округлённое до целого. Исключение меняет только описательное среднее. Интервалы и критерии сохраняют исходный набор задач.</p>
</section>
<section class="audit" id="audit">
<div class="tag">119 · Повторное обучение на одном внешнем разбиении</div>
<h2>Стабильность ведущих полей остаётся слабым местом</h2>
<p class="lead">На 21 подходящей задаче не удалось подтвердить неухудшение относительно трёх библиотек. В сравнении с CompactBoostSix модель прошла все три проверки. Измерены свойства объяснений логита, понятность для человека не проверялась.</p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Компактность</th><th>Устойчивость</th><th>Маскирование</th><th>Выполнено</th></tr></thead><tbody id="limits"></tbody></table></div>
<div class="note">В ячейках — <b>верхняя граница возможного ухудшения</b> в процентных пунктах. Условие выполнено только при границе строго ниже +3 п. п. Поправка Бонферрони применяется отдельно к девяти сравнениям с библиотеками и к трём внутренним при семейном уровне 95%. Непрохождение проверки оставляет вопрос открытым.</div>
<div class="line" style="margin-top:16px">
<label>Показатель<select id="metric" onchange="explain()"><option value="top3">Устойчивость ведущей тройки</option><option value="fraction90">Компактность объяснения</option><option value="mask_win">Маскирование</option></select></label>
<label>Соперник<select id="ref" onchange="explain()"></select></label></div>
<div id="explain"></div>
<details><summary>Разности по 21 задаче в процентных пунктах</summary>
<div class="wrap"><table><thead><tr><th>Задача</th><th>PairedTableBoost</th><th>Соперник</th><th class="plot">← лучше · хуже →</th><th>Ухудшение</th></tr></thead><tbody id="breakdown"></tbody></table></div></details>
<details><summary>Какие объяснения и строки проверены</summary>
<p class="lead">Один внешний разрез 118011 и два семени внутреннего подбора и обучения, 118011 и 118014. Используем первые 32 тестовые строки. Из основного сопоставления исключены bd1988, landmark и meteorite с тремя исходными полями. На них ведущая тройка исчерпывает набор.</p>
<p class="small">Все пять моделей объясняются одной процедурой перестановок. Одно поле включает все его индикаторы. Использованы четыре общие опоры и 32 пути добавления полей. Для обеих собственных моделей встроенное разложение логита проверено отдельно. Совпадение суммы вкладов с логитом не гарантирует устойчивости ранжирования. Маскирование может порождать маловероятные сочетания полей и не даёт причинной интерпретации.</p></details>
</section>
<section><h3>Границы вывода</h3>
<p class="lead">Панель собрана вручную из открытых источников. Результат ограничен выбранными задачами, бинарными метками и процедурами подбора. Интервалы предполагают независимость источников. Во внешнем разрезе связанные объекты сохраняются вместе по правилам каждой таблицы, во внутреннем группируются только одинаковые числовые профили. Фиксация протоколов локальная.</p>
<p class="small">В 118 использованы семена 118011–118013. На 24 задачах проведено 360 основных подгонок и 57 дополнительных с нативными категориями. Каждая подгонка включает подбор и повторное обучение. Оценки по размерам обучения и нативным категориям не входят в первичную проверку.</p></section>
<footer><a href="../115/PredicateSearch.html">115 · Механизм поиска</a>
<a href="../../research/holdout118/plan.md">План 118</a><a href="../../research/holdout118/sources.md">Источники</a>
<a href="tasks.csv">Задачи 118</a><a href="effects.csv">Интервалы 118</a><a href="native.csv">Категории</a>
<a href="../../research/audit119/plan.md">План 119</a><a href="../119/effects.csv">Границы 119</a></footer>
</main>
<script>
const D=@DATA@;
const $=id=>document.getElementById(id);
const show=(id,v)=>$(id).innerHTML=v;
const fmt=(n,d=5)=>n.toFixed(d).replace('.',',').replace('-','−');
const sig=(n,d=5)=>(n>0?'+':'')+fmt(n,d);
const pct=(v,d=2)=>fmt(v*100,d)+' %';
const num=(v,d=6)=>'<td class="n">'+fmt(v,d)+'</td>';
const badge=(s,pass)=>'<span class="badge '+(pass?'ok':'bad')+'">'+s+'</span>';
const cls=v=>v<0?'ok':v>0?'bad':'';
const pair=v=>v.wins+' / '+v.losses;
const ci=v=>'['+sig(v.low,6)+'…'+sig(v.high,6)+']';
const model={joint:'PairedTableBoost',compact_six:'CompactBoostSix',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',catboost_native:'CatBoost, категории',catboost_native_if_categorical:'CatBoost, смешанный режим'};
const refs=['catboost','lightgbm','xgboost','compact_six'];
const metrics={
 fraction90:'Минимальная доля исходных полей, покрывающих 90% суммы абсолютных вкладов. Чем меньше, тем компактнее объяснение.',
 top3:'Число совпавших полей среди трёх ведущих при повторном обучении, делённое на три. Чем выше, тем стабильнее тройка.',
 mask_win:'Доля побед ведущей тройки над случайной по модулю изменения логита после замены значений. По 16 случайных троек на каждую из четырёх резервных строк. Ничья даёт половину балла.'
};
const stat=(key,v)=>'<div>'+key+'<strong>'+v+'</strong></div>';
const primary=refs.map(k=>D.comps.findIndex(c=>c.summary.reference===k&&c.summary.family));
const byIndex=[...primary,4,5,6,...D.comps.map((_,i)=>i).slice(7)];
const names=v=>{
 const g={small:'≤ 2 000 строк',large:'> 2 000 строк',categorical:'19 задач с категориями',all:'Все 24 задачи'};
 if(v.group==='categorical')return g[v.group]+' · '+model[v.model]+' − нативный CatBoost';
 if(v.group==='all')return '24 задачи · нативный CatBoost при наличии категорий';
 return (v.group?g[v.group]:'24 задачи')+' · '+model[v.reference];
};
const exp=(k,m)=>D.effects.find(r=>r.competitor===k&&r.metric===m);
const avg=(k,m)=>D.summary.find(r=>r.model===k)[m];
let idx,selected,data;
function bar(d,peak){
 return '<div class="bar"><b style="width:'+(50*Math.abs(d)/peak)+'%;'+(d<0?'right:50%;--k:#086f62':'left:50%;--k:#b65335')+'"></b></div>';
}
function link(i,content){
 return '<button class="pick" onclick="jump('+i+')">'+content+'</button>';
}
function jump(i){
 chooseContrast(i);$('tasks').scrollIntoView({block:'start'});
}
function overview(){
 const joint=D.means.find(r=>r.model==='joint');
 const entries=primary.map(i=>D.comps[i].summary);
 const peak=Math.max(...entries.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1.07;
 const pos=d=>50+50*d/peak;
 show('top','<div>Средняя Log Loss<b>'+fmt(joint.logloss,6)+'</b></div><div>Средний ранг из 5<b>'+fmt(joint.rank,2)+'</b></div><div>Преимущество в 118<b>'+entries.filter(r=>r.family==='libraries'&&r.confirmed).length+' из 3</b></div><div>Условия 119 с библиотеками<b>'+D.effects.filter(r=>r.family==='libraries'&&r.pass_3pp).length+' из 9</b></div>');
 show('forest',entries.map((r,j)=>'<tr><td>'+link(primary[j],model[r.reference])+'</td><td>'+pair(r)+'</td><td class="plot"><div class="bar"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><em style="left:'+pos(r.delta)+'%"></em></div></td><td class="n">'+sig(r.delta,6)+'</td><td class="n">'+ci(r)+'</td><td>'+pct(r.level,r.family==='libraries'?2:0)+'</td></tr>').join(''));
 show('native',[4,5,6].map(i=>{
  const r=D.comps[i].summary;
  return '<tr><td>'+link(i,model[r.model]+(i===6?' · вся панель':' · категории'))+'</td><td>'+r.tasks+'</td><td>'+pair(r)+'</td><td class="n">'+sig(r.delta,6)+'</td><td class="n">'+ci(r)+'</td></tr>';
 }).join(''));
 const cat=Object.values(D.tasks).filter(v=>v.catboost_native);
 const cost=k=>fmt(cat.reduce((s,v)=>s+v[k].cpu,0)/cat.length,2)+' с';
 show('nativeTime','Среднее время CPU за подгонку на 19 задачах с категориями у PairedTableBoost — '+cost('joint')+', у обычного CatBoost — '+cost('catboost')+', у нативного — '+cost('catboost_native')+'.');
 show('means',D.means.slice().sort((a,b)=>a.logloss-b.logloss).map(r=>'<tr'+(r.model==='joint'?' class="selected"':'')+'><td><strong>'+model[r.model]+'</strong></td>'+num(r.logloss)+num(r.brier)+num(r.auc)+num(r.rank,2)+num(r.cpu,3)+num(r.predict*1000,2)+'</tr>').join(''));
 show('comp',byIndex.map(i=>'<option value="'+i+'">'+names(D.comps[i].summary)+'</option>').join(''));
 show('limits',refs.map(k=>{
  const rows=Object.keys(metrics).map(m=>exp(k,m));
  return '<tr><td>'+model[k]+'</td>'+rows.map(v=>'<td>'+badge(sig(100*v.upper,2)+' п. п.',v.pass_3pp)+'</td>').join('')+'<td><b>'+rows.filter(v=>v.pass_3pp).length+' / 3</b></td></tr>';
 }).join(''));
 show('ref',refs.map(k=>'<option value="'+k+'">'+model[k]+'</option>').join(''));
 $('metric').value='top3';$('ref').value='xgboost';$('order').value='delta';
 chooseContrast(primary[0]);explain();
}
function chooseContrast(i){
 idx=i;$('comp').value=String(i);
 const c=D.comps[i],r=c.summary;
 data=Object.entries(c.tasks).map(([name,key])=>{
  const a=D.tasks[name][r.model],b=D.tasks[name][key],d=a.logloss-b.logloss;
  return {name,a,b,d,impact:Math.abs(r.delta-d)/(r.tasks-1),loo:(r.tasks*r.delta-d)/(r.tasks-1)};
 });
 const level=r.family==='libraries'?'98,33%':'95%';
 show('stats',stat('Среднее Δ',sig(r.delta,6))+stat('Медиана Δ',sig(r.median,6))+stat('Победы / поражения',pair(r))+stat('Задачи',r.tasks));
 show('contrast',model[r.model]+' − '+model[r.reference]+'. '+(r.family==='libraries'?'Первичный':r.family==='internal'?'Внутренний':'Описательный')+' интервал '+level+' <b>'+ci(r)+'</b>. При исключении одной задачи среднее меняется от '+sig(r.loo_low,6)+' до '+sig(r.loo_high,6)+'.');
 selected=data.reduce((a,b)=>a.impact>b.impact?a:b).name;
 sortTasks();
}
function sortTasks(){
 const sorts={delta:(a,b)=>a.d-b.d,name:(a,b)=>a.name.localeCompare(b.name),size:(a,b)=>b.a.n_train-a.a.n_train,influence:(a,b)=>b.impact-a.impact};
 data.sort(sorts[$('order').value]);pick(selected);
}
function pick(name){
 selected=name;
 const peak=Math.max(...data.map(r=>Math.abs(r.d)));
 show('rows',data.map(r=>'<tr data-task="'+r.name+'"'+(r.name===name?' class="selected"':'')+'><td><button class="pick" aria-pressed="'+(r.name===name)+'" onclick="pick(\''+r.name+'\')">'+r.name+'</button></td><td class="hide">'+Math.round(r.a.n_train)+'</td><td class="plot">'+bar(r.d,peak)+'</td><td class="n '+cls(r.d)+'">'+sig(r.d,6)+'</td></tr>').join(''));
 const r=data.find(v=>v.name===name),a=r.a,b=r.b;
 const line=(k,title,d=6)=>'<tr><td>'+title+'</td>'+num(a[k],d)+num(b[k],d)+'</tr>';
 const methods=['joint','compact_six','catboost','lightgbm','xgboost','catboost_native'];
 const full=methods.map(k=>D.tasks[name][k]).filter(Boolean).sort((a,b)=>a.logloss-b.logloss);
 show('focus','<div class="tag">Выбранная задача</div><h3>'+name+'</h3>'+
 '<div class="small">'+a.groups+' исх. полей · '+a.categorical+' категориальных · '+Math.round(a.n_test)+' тестовых строк в среднем</div>'+
 '<p>'+model[a.model]+' (A) и '+model[b.model]+' (B)</p>'+
 '<table><thead><tr><th>Метрика</th><th>A</th><th>B</th></tr></thead><tbody>'+line('logloss','Log Loss')+line('brier','Brier')+line('auc','AUC')+line('cpu','CPU, с',3)+'</tbody></table>'+
 '<p>Разность на задаче <strong class="'+cls(r.d)+'">'+sig(r.d,6)+'</strong>. Без неё среднее Δ равно <strong>'+sig(r.loo,6)+'</strong>.</p>'+
 '<details><summary>Все методы на этой задаче</summary><table>'+full.map(m=>'<tr><td>'+model[m.model]+'</td>'+num(m.logloss)+'</tr>').join('')+'</table></details>');
}
function explain(){
 const m=$('metric').value,k=$('ref').value,r=exp(k,m);
 const list=Object.entries(D.audit).map(([name,record])=>{
  const a=record.joint[m],b=record[k][m];
  return {name,a,b,d:(m==='fraction90'?1:-1)*(a-b)};
 }).sort((a,b)=>a.d-b.d);
 const peak=Math.max(...list.map(v=>Math.abs(v.d)));
 show('explain','<div class="stats">'+stat('PairedTableBoost',pct(avg('joint',m)))+stat(model[k],pct(avg(k,m)))+stat('Среднее ухудшение',sig(r.harm*100,2)+' п. п.')+stat('Верхняя граница',sig(r.upper*100,2)+' п. п.')+'</div>'+
 '<p class="lead">'+metrics[m]+'</p><p>'+badge(r.pass_3pp?'Условие выполнено':'Условие не выполнено',r.pass_3pp)+' Лучше на '+r.better+' задачах, хуже на '+r.worse+'. Наибольшее ухудшение у <b>'+r.worst+'</b> ('+sig(r.worst_harm*100,2)+' п. п.).</p>'+
 '<p class="small info">Положительное ухудшение означает менее благоприятный результат PairedTableBoost. Для устойчивости и маскирования из оценки соперника вычитается оценка PairedTableBoost, для компактности порядок обратный.</p>');
 show('breakdown',list.map(r=>'<tr data-task="'+r.name+'"><td>'+r.name+'</td><td>'+pct(r.a)+'</td><td>'+pct(r.b)+'</td><td class="plot">'+bar(r.d,peak)+'</td><td class="n '+cls(r.d)+'">'+sig(100*r.d,2)+'</td></tr>').join(''));
}
overview();
</script></body></html>"""


if __name__ == "__main__":
    main()
