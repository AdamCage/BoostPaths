"""Offline review of source-level comparisons in study 250."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common250 import ledger


OUTPUT = ledger.OUT / "Review.html"
EPS = 1e-12
METRICS = ("loss", "auc", "brier", "cpu", "trees", "frac", "fixed10", "free10")


def _validate(panel):
    """Keep the public page independent of row-level predictions and timing logs."""
    require = ledger.require
    require(type(panel) is dict and panel, "Empty panel")
    for task, row in panel.items():
        require(type(task) is str and task.isascii() and task.replace("_", "").isalnum()
                and task not in ("__proto__", "constructor"), "Invalid source ID")
        require(type(row) is dict and set(row) == {"n", "width", "fields", "models"}
                and type(row["width"]) is int and type(row["fields"]) is int
                and 0 < row["fields"] <= row["width"], "Source metadata")
        require(len(row["n"]) == 3 and all(len(part) == 3 and
                all(type(n) is int and n > 0 for n in part) for part in row["n"]), "Partition")
        require(len({v[2] for v in row["n"]}) == 1, "Fixed external test")
        require(set(row["models"]) == set(ledger.MODES), "Methods")
        for model in ledger.MODES:
            runs = row["models"][model]
            require(len(runs) == 3, "Replications")
            for run in runs:
                require(set(run) == {"best", "pools"} and type(run["best"]) is int
                        and 0 <= run["best"] < ledger.slots(model), "Validation winner")
                require(set(run["pools"]) == set(ledger.policies(model)), "Policy schedule")
                for pool in run["pools"].values():
                    require(set(pool) == set(METRICS) and
                            all(ledger.finite(pool[k]) and pool[k] >= 0 for k in METRICS[:5]) and
                            type(pool["trees"]) is int and pool["trees"] >= 1 and
                            max(pool["auc"], pool["brier"]) <= 1 + EPS, "Metrics")
                    for k in METRICS[5:]:
                        value = pool[k]
                        require(value is None if model == ledger.IF else
                                ledger.finite(value) and 0 <= value <= 1 + EPS, "Explanation fields")


def _aggregate(data):
    """Average three splits before giving each source the same weight."""
    return {(model, rule): {
        task: {key: mean(r["pools"][rule][key] for r in item["models"][model])
               for key in (METRICS[:5] if model == ledger.IF else METRICS)}
        for task, item in data.items()}
        for model in ledger.MODES for rule in ledger.policies(model)}


def _comparison(agg, left, model, rule):
    first, opponent = agg[left, rule], agg[model, rule]
    diff = [x["loss"] - opponent[task]["loss"] for task, x in first.items()]
    wins = sum(d < -EPS for d in diff)
    losses = sum(d > EPS for d in diff)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(left=left, model=model, rule=rule, delta=mean(diff),
                wins=wins, ties=len(diff)-n, losses=losses, p=p, median=median(diff))


def _family(agg, rivals, left="common"):
    rows = [_comparison(agg, left, method, rule) for method, rule in rivals]
    bound = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        bound = max(bound, min(1., row["p"] * (len(rows)-i)))
        row["holm"] = bound
    return rows


def render(data=None):
    if data is None:
        from research.common250.tables import interactive
        data = interactive()
    _validate(data)
    agg = _aggregate(data)
    main = _family(agg, [(m, "first") for m in ledger.LIBS])
    cpu = _family(agg, [(m, "cpu") for m in ledger.LIBS])
    both = _family(agg, [(m, r) for r in ("first", "cpu") for m in ledger.LIBS])
    secondary = _family(agg, [(m, r) for r in ("three", "full") for m in ledger.LIBS])
    variants = _family(agg, [(m, "first") for m in ledger.MODES if m not in ledger.ALL])
    expanded = _family(agg, [(m, "five") for m in ledger.ALL[1:]])
    forest = _family(agg, [(ledger.IF, r) for r in ("first", "three")])
    template = _family(agg, [(m, "first") for m in ledger.ALL[1:]], left="template")
    overall = {r: {m: {key: mean(row[key] for row in agg[m, r].values())
                       for key in (METRICS[:5] if m == ledger.IF else METRICS)}
                   for m in ledger.MODES if r in ledger.policies(m)} for r in ledger.RULES}
    gates = {}
    for family, rows in (("first", main), ("cpu", cpu), ("template", template)):
        avgs = overall[rows[0]["rule"]]
        ours = avgs[rows[0]["left"]]
        rivals = [avgs[m] for m in ledger.LIBS]
        gates[family] = dict(
            descriptive=all(x["delta"] < 0 and 2*x["wins"] > len(data) for x in rows),
            adjusted=all(x["holm"] <= .05 for x in rows),
            concentration=all(ours["frac"] <= x["frac"] for x in rivals),
            stability=all(ours["fixed10"] >= x["fixed10"] for x in rivals))
    payload = dict(panel=data, methods=ledger.MODES, core=ledger.CORE, rules=ledger.RULES,
                   policies={m: ledger.policies(m) for m in ledger.MODES},
                   main=main, cpu=cpu, both=both, secondary=secondary, variants=variants,
                   expanded=expanded, forest=forest, template=template, overall=overall, gates=gates, eps=EPS)
    packed = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", packed.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Общее правило и локальные правки · Проверка 250</title>
<style>
:root{--ink:#182d39;--soft:#4d6574;--rule:#d6e0e3;--green:#00695e;--red:#a83927;--wash:#edf4f3;--blue:#245ba1}
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}button,select{font:inherit;color:inherit;background:white;cursor:pointer;border:1px solid #becdd3;border-radius:8px;padding:8px 11px}button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #df922d;outline-offset:3px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-.043em;font-weight:680;max-width:900px;margin:12px 0}
h2{font-size:25px;line-height:1.23;letter-spacing:-.025em}h3{font-size:18px}strong,b{font-weight:650}p{max-width:900px}
.wrap{width:min(1200px,93%);margin:auto}header{background:linear-gradient(110deg,#102a3a 20%,#15484d);color:#fff;padding:19px 0 53px}header p{color:#d7e5ed;font-size:16px}
nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{border-bottom:1px solid #365064;padding-bottom:15px;margin-bottom:26px;font-size:14px}nav b{font-size:17px}
nav a{margin-left:17px;color:#dcf6ef}.logo{display:flex;gap:10px;align-items:center}.logo svg{width:26px;height:26px}
.tag{font-size:12px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--green)}header .tag{color:#96e6d4}.wrap>*{min-width:0}
main.wrap{margin-top:-26px;margin-bottom:44px}.paper{background:white;border:1px solid var(--rule);border-radius:16px;padding:22px;box-shadow:0 3px 6px #19344a05}
section{margin-bottom:20px;scroll-margin-top:12px}.small,small{font-size:13px;color:var(--soft)}.small{margin-top:7px}.good{color:var(--green)}.bad{color:var(--red)}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right}td,th{padding:9px 5px;border-bottom:1px solid #e3eaec;white-space:nowrap}th{font-size:12px;color:var(--soft);font-weight:550}td:first-child,th:first-child{text-align:left;padding-left:0}tr:last-child td{border-bottom:0}
.band{display:flex;border-radius:3px;overflow:hidden;height:9px;min-width:76px;background:#d7e0e6;margin:4px auto}.win{background:#078477}.lose{background:#cf634c}
.stat{margin:12px 0}.scroll{overflow:auto}.stat td:first-child{font-weight:650}.note{border-left:3px solid var(--blue);background:#f1f5fa;padding:12px 15px;font-size:14px;margin:11px 0 6px}
details{padding-top:12px;margin-top:12px;border-top:1px solid var(--rule)}summary{cursor:pointer;color:var(--blue);font-weight:600}details p{margin:10px 0}
.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0 9px}label{font-size:13px;color:var(--soft)}
select{display:block;width:100%;margin-top:4px;color:var(--ink);font-size:14px;min-height:39px}
.quick button[aria-pressed=true]{background:#244657;color:white;border-color:#244657}.quick{display:flex;gap:7px;flex-wrap:wrap}.quick button{font-size:13px;padding:6px 9px}
.methods{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:16px 0 5px}.methods button{padding:12px;text-align:left;background:#f8fafb;border-color:#dbe4e6}
.methods button[aria-pressed=true]{border-color:#284e65;box-shadow:inset 0 0 0 1px #284e65;background:#edf5fa}
.methods strong{font-size:22px;display:block;margin:4px 0}.methods small{display:block}
.two{display:grid;grid-template-columns:1fr 1.08fr;gap:16px;align-items:start}.two>*{min-width:0}
.chart{margin:12px 0 3px}.chart button,.key{display:grid;grid-template-columns:95px minmax(0,1fr) 83px;gap:6px;align-items:center;width:100%;padding:6px 8px;line-height:1.4;border-radius:6px;border:1px solid transparent;text-align:left;font-size:13px}
.chart button:hover{background:#f0f5f7}.chart button[aria-pressed=true]{background:#e8f0f7;border-color:#cddde9}.chart button span:first-child{overflow:hidden;text-overflow:ellipsis}.chart b,.key span:last-child{text-align:right}
.key{color:var(--soft);font-size:12px;padding-bottom:3px;margin-top:11px}.track{height:13px;position:relative;background:linear-gradient(to right,transparent 49.65%,#9fb1bf 49.65%,#9fb1bf 50.35%,transparent 50.35%)}
.track i{position:absolute;height:9px;top:2px;border-radius:2px}.key div{display:flex;justify-content:space-between}
.detail{scroll-margin-top:10px}.detail h2{overflow-wrap:anywhere}.detail table{font-size:13px}.detail td,.detail th{padding:7px 4px}.detail table td:first-child{padding-left:0}
.focus{background:#f0f6f7}.detail h3{margin:17px 0 6px}.back{display:none}.muted{color:var(--soft)}
ul{padding-left:20px;margin-bottom:0}li{margin:5px 0}.rules strong{color:var(--ink)}.rules{columns:2;column-gap:30px}.rules p{break-inside:avoid}
@media(min-width:1000px) and (min-height:910px){.detail{position:sticky;top:10px}}
@media(max-width:930px){.two{grid-template-columns:1fr}.back{display:inline}.methods{grid-template-columns:repeat(3,1fr)}.controls{grid-template-columns:1fr 1fr}.chart{margin-top:3px}.chart button{min-height:38px}}
@media(max-width:660px){body{font-size:14px}.paper{padding:15px;border-radius:12px}nav a{margin:0 14px 0 0}.methods{grid-template-columns:1fr 1fr}.methods button{padding:9px}.methods strong{font-size:18px}.methods small{font-size:12px}.controls{gap:9px}.controls label{min-width:0}
select{padding:7px 6px;font-size:13px}.stat td,.stat th{font-size:12px;padding:7px 3px}.stat .hide{display:none}.stat td:first-child{white-space:normal}.band{min-width:52px}.rulecell{display:block}
h2{font-size:21px}.key,.chart button{grid-template-columns:80px minmax(0,1fr) 79px;gap:4px;padding:6px 3px;font-size:12px}.key{font-size:11px}.rules{columns:1}.detail td,.detail th{padding:7px 3px;font-size:12px}.detail small{font-size:12px}.two{gap:12px}.row{gap:7px}.detail td:first-child{white-space:normal}}
@media(max-width:600px){
.contrast td,.contrast th{font-size:12px;padding:7px 2px}.contrast th{white-space:normal}}


#methods.variantList{grid-template-columns:repeat(auto-fit,minmax(218px,1fr))}
.variantList button{padding:9px 11px}.variantList strong{font-size:17px;margin:0}
.pick{display:inline-block;background:var(--wash);padding:3px 8px;border-radius:5px;font-weight:600}
#chartinfo{line-height:1.75}.fields td,.fields th{font-size:13px}.fields td:first-child{min-width:76px}
@media(max-width:700px){.methods{grid-template-columns:1fr 1fr}#methods.variantList{grid-template-columns:repeat(2,minmax(0,1fr))}.variantList button{font-size:12px}.variantList strong{font-size:15px}}
.summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:12px 0}
.summary>div{border:1px solid var(--rule);padding:11px 14px;border-radius:10px;background:#f8fafb}
.summary b{display:block;font-size:19px;letter-spacing:-.02em}
.gates{font-size:13px;font-weight:600;display:flex;gap:7px;flex-wrap:wrap;margin:5px 0}
.gates span{border-radius:8px;padding:5px 8px;background:#e5f4ec}
.gates span.bad{background:#ffede5}.rows{margin:22px 0 0;padding-top:16px;border-top:1px solid var(--rule)}
.hero-text{font-size:16px;font-weight:600}.panelNote{color:var(--soft);font-size:14px}

@media(max-width:700px){.summary{grid-template-columns:1fr;gap:6px}.summary>div{padding:9px 12px}
.summary b{font-size:16px}.gates{font-size:12px}
.stat{margin:8px 0}}
@media(max-width:390px){.methods button{padding:7px}.key div{font-size:10px}}
button:disabled,select:disabled{opacity:.64;cursor:default}
.paper,.two>*{min-width:0}.methods{grid-template-columns:repeat(auto-fit,minmax(210px,1fr))}
.methods button{overflow-wrap:anywhere;min-width:0}.methods button:hover:enabled{border-color:var(--blue)}
.scroll{max-width:100%}.maskset{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 15px}
.maskset button{flex:1;min-width:78px;text-align:center;padding:8px 7px;font-size:13px;font-weight:600;background:#fbfcfc}
.maskset button[aria-pressed=true]{border-color:#17615c;background:#e6f4f1;box-shadow:inset 0 0 0 1px #17615c}
.mask{display:grid;grid-template-columns:repeat(2,1fr);width:46px;gap:2px;margin:0 auto 5px}
.mask i{aspect-ratio:1;border-radius:4px;background:#d7e3eb}
.mask i.on{background:#056e62}.box{padding:15px 19px;border:1px solid var(--rule);border-radius:11px;margin:14px 0}
#edits{font-size:15px;background:#e9f4f3;padding:10px 14px;border-radius:8px}
#edits b{color:#145246}.quick{margin:8px 0 0}.methods strong{font-variant-numeric:tabular-nums}
@media(max-width:700px){.maskset button{min-width:52px;font-size:12px;padding:7px 4px}
.mask{width:37px}.box{padding:12px}.methods{grid-template-columns:repeat(2,minmax(0,1fr))}
.methods button{font-size:13px}.methods button strong{font-size:16px}.controlbox{min-width:0}.quick button{min-height:36px}}
@media(max-width:380px){.methods strong{font-size:14px}.maskset{gap:4px}.maskset button{min-width:45px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="logo"><svg viewBox="0 0 30 30" aria-hidden="true"><path d="M5 25V5M5 10H17V4M17 10v7h9M5 20h7v5" fill="none" stroke="#90e5d2" stroke-width="3"/></svg><b>BoostPaths</b> / 250</div>
<div><a href="#primary">Главный итог</a><a href="#mechanism">Шаблон</a><a href="#explore">Разбор</a><a href="#limits">Методика</a></div></nav>
<span class="tag" id="stamp"></span>
<h1>Одно правило для всего уровня</h1>
<p>Подтверждается ли преимущество режима common на новых данных? Что меняется, если разрешить отдельным узлам отступать от общего правила?</p>
</div></header>
<main class="wrap">
<noscript>Включите JavaScript для просмотра локальных таблиц. Подключение к сети не требуется.</noscript>
<section class="paper" id="primary">
<div class="row"><h2>Две обязательные проверки</h2><span class="tag">Основной итог</span></div>
<p class="small">Основной метод — SharedBoost в режиме <b>common</b>. Δ Log Loss = common − библиотека. Отрицательная разность выгодна common. Один источник даёт один голос после усреднения трёх разрезов.</p>
<div id="summary"></div>
<p class="panelNote">Требования к качеству действуют против каждой библиотеки в обоих режимах. Средняя Δ должна быть отрицательной, число побед должно превышать половину числа источников. Двусторонний точный знаковый тест исключает ничьи. Для статистического подтверждения нужны все p ≤ 0,05 после поправки Холма внутри каждой тройки. В / Н / П — победы, ничьи и поражения common.</p>
<div class="rows"><div class="row"><h3>Одна траектория</h3><span class="tag">first</span></div>
<p class="small">По одной заранее заданной конфигурации с темпом 0,05 и выбором длины по валидации. Полного поиска настроек здесь нет.</p>
<div id="result"></div></div>
<div class="rows"><div class="row"><h3>Общий лимит поиска</h3><span class="tag">cpu</span></div>
<p class="small">Лимит одинаков на одном разрезе. Он равен наибольшему расходу на две первые настройки среди четырёх методов. Каждый выбирает лучшую на валидации из допустимого начала своей сетки. Число проб и фактический расход CPU могут различаться.</p>
<div id="budget"></div></div>
<details><summary>Средние потери, AUC, Brier и затраты</summary>
<p>CPU в секундах показывает расход на все попытки в пределах выбранного режима. Число деревьев относится только к сохранённой модели. Оба показателя усреднены.</p>
<div id="quality"></div></details>
<details><summary>Объяснения · размер и устойчивость</summary>
<p>Для каждого режима common должен в среднем использовать не больше полей для покрытия 90 % абсолютной массы вкладов и сохранять состав и знаки тройки не реже, чем каждая библиотека. Свободный вариант указан отдельно. В критерий входит перенос до 10 % массы с сохранением среднего опорного логита.</p>
<div id="contrast"></div></details>
<details><summary>Общая поправка Холма на шесть сравнений</summary>
<p>Здесь объединены обе тройки. Это дополнительная проверка чувствительности к выбору семейства.</p>
<div id="combined"></div></details>
<details><summary>Одинаковое число попыток · три и шесть</summary>
<p>Сравниваем первые три и все шесть настроек при выборе по валидации. Для этих шести сравнений действует собственная поправка Холма. Результаты не заменяют обязательные проверки.</p>
<div id="secondary"></div></details>
<details><summary>Общий лимит пяти методов и сравнение с Interaction Forests</summary>
<p>Для <b>five</b> лимит по двум первым попыткам рассчитан заново с учётом пятого метода. На эту семью приходится четыре сравнения. У Interaction Forests три варианта по 128 деревьев, без ранней остановки. Показатели объяснений для леса не измерялись.</p>
<div id="expanded"></div>
<h3>Одинаковое число попыток с лесом</h3>
<p>Для одной и трёх попыток сделана отдельная поправка на два сравнения.</p>
<div id="forest"></div></details>
</section>
<section class="paper" id="mechanism">
<div class="row"><h2>Сколько стоит изменить правило?</h2><span class="tag">Механизм TemplateBoost</span></div>
<p class="small">В common все разделяемые узлы уровня используют одно условие. TemplateBoost может исправить его по-разному в каждом узле. Попробуйте выбрать шаблон уровня и вариант для конкретного узла.</p>
<div class="box">
<p><b>1. Шаблон уровня</b></p>
<p class="small">Строки обозначают исход порога A, столбцы — исход B. Ноль сверху и слева. Зелёные клетки уходят в одну ветвь, светлые — в другую.</p>
<div id="pattern" class="maskset" aria-label="Шаблон"></div>
<p><b>2. Локальное правило</b></p>
<p class="small">Помимо четырёх углов и XOR можно оставить только A или только B. Перестановка ветвей бесплатна.</p>
<div id="local" class="maskset" aria-label="Условие родителя"></div>
<div id="edits" aria-live="polite"></div></div>
<p class="small">Показана только цена локальных изменений. За парный шаблон ещё взимается общий штраф на уровне. Оба порога фиксируются для всего уровня. При остановке узла плату за правки не берут. Демонстрация не зависит от данных панели.</p>
<div class="rows"><h3>TemplateBoost против четырёх соперников</h3>
<p class="small">Одна попытка у каждого. Здесь Δ Log Loss = TemplateBoost − соперник. Поправка Холма на четыре сравнения. Объяснения сравнимы только с тремя бустингами. Это дополнительная гипотеза, которая не меняет основной итог.</p>
<div id="templateStats"></div>
<details><summary>Вклады TemplateBoost и трёх библиотек</summary><div id="templateFields"></div></details>
<details><summary>Шесть контролей первой конфигурации</summary>
<p>Δ Log Loss = common − контроль. Поправка Холма по шести строкам. Для детального просмотра нажмите «Контроли».</p>
<div id="variants"></div><div class="rules" id="info"></div></details></div>
</section>
<section class="paper" id="explore">
<div class="row"><h2>Подробное сравнение</h2><div class="quick">
<button id="libs">Одна</button><button id="matched">Лимит CPU</button><button id="three">Три</button><button id="full">Шесть</button><button id="five">Лимит пяти</button><button id="controls">Контроли</button><button id="template">TemplateBoost</button></div></div>
<div class="controls">
<label>Метрика<select id="metric">
<option value="loss">Log Loss ↓</option><option value="auc">AUC ↑</option><option value="brier">Brier ↓</option>
<option value="cpu">CPU, секунды ↓</option><option value="trees">Число деревьев ↓</option>
<option value="frac">Поля для 90 % ↓</option><option value="fixed10">Тройка, фиксация ↑</option><option value="free10">Тройка, свободно ↑</option></select></label>
<label>Правило слева<select id="left"></select></label><label>Правило соперника<select id="right"></select></label>
<label>Разрезы<select id="rep"><option value="all">Среднее трёх</option><option value="0">Разрез 0</option><option value="1">Разрез 1</option><option value="2">Разрез 2</option></select></label></div>
<p class="small" id="direction"></p>
<div class="methods" id="methods" aria-label="Выбор соперника"></div>
<p class="small">Выберите карточку, чтобы разобрать пару. По умолчанию слева common. На карточке указаны средняя разность, число побед, ничьих и поражений метода слева по выбранной метрике.</p>
<div id="ruleinfo" class="note"></div>
<details><summary>Средние по панели и частота выбора настроек</summary>
<div id="byrule"></div></details>
</section>
<section class="two">
<article class="paper" id="sources"><div class="row"><h2>По источникам</h2><label>Упорядочить
<select id="sort"><option value="delta">От побед к поражениям</option><option value="size">По модулю Δ</option><option value="id" selected>По названию</option></select></label></div>
<div id="chartinfo" class="small"></div>
<div class="key"><span>Источник</span><div><span class="good">Лучше</span><span>0</span><span class="bad">Хуже</span></div><span>Δ</span></div>
<div id="chart" class="chart"></div>
<p class="small">Общая линейная шкала для видимых строк. Выберите строку, чтобы увидеть исходные оценки и выбор конфигураций. Цвет отражает направление разности, а не её значимость.</p></article>
<article class="paper detail" id="detail" aria-live="polite"></article>
</section>
<section class="paper" id="limits">
<h2>Границы сравнения</h2>
<ul>
<li>Режим common выделили после просмотра результатов 249 и заранее зафиксировали для этой проверки. Здесь только новые источники с общим внешним тестом для трёх разрезов внутри каждого источника. Сначала усредняются разрезы, затем источники с равными весами. Переключение разреза меняет только описательный разбор. В задаче piractive сильно меняются доли классов между обучением и валидацией. Показываем отдельно чувствительность средней к исключению этой задачи, сохраняя её в основной проверке.</li>
<li>У четырёх бустингов на первой траектории темп 0,05, глубина 8 либо 63 листа у LightGBM, регуляризация 6 в собственной шкале каждого метода. Максимум 1536 шагов, остановка после 50 шагов без строгого улучшения. Берём первый минимум по валидации. После выбора обучающие и валидационные строки не объединяем. У библиотек те же числовые входы. Полный поиск настроек и встроенная обработка категорий здесь не проверяются.</li>
<li>Стоимость поиска — максимум двух измерений накопленного времени обучения на одном потоке, включая валидацию и сохранение деревьев. Для диагностик «Замер 1» и «Замер 2» лимит и расходы рассчитываются по отдельному измерению. Общий лимит применяется ретроспективно. Для исследования достроили все шесть траекторий. Тестовые прогнозы и объяснения в расход CPU на подбор не включены. Указано фактическое число оставленных деревьев, которое у LightGBM иногда меньше номера шага. Меньший размер леса сам по себе не означает лучшего прогноза.</li>
<li>На 32 тестовых объектах каждого разреза вклад измеряется на шкале логита с четырьмя основными опорами и четырьмя резервными. Проверяется сохранение состава и знаков трёх ведущих полей при любом переносе до 10 % массы. Фиксация сохраняет средний опорный логит данной модели. Свободный режим снимает это условие. Доли от 0 до 1 описывают свойства объяснений, а не понимание людьми.</li>
<li>Ничья при |Δ| ≤ 10⁻¹². Поправка Холма применяется внутри каждого заданного семейства, без общей коррекции между дополнительными семействами. Знаковый тест предполагает независимые равновероятные знаки при нулевой гипотезе. Источники не отбирались случайно и могут быть связаны общими событиями. Выигрыши на дополнительных метриках и контролях не меняют основной критерий.</li>
</ul></section>
<div class="row small"><span>BoostPaths · 250 · Локальные агрегаты без исходных записей</span><a href="#primary">К главному итогу ↑</a></div>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {panel,methods,core,policies,rules,main,cpu,both,secondary,variants,expanded,forest,template,overall,gates,eps}=JSON.parse($('payload').textContent);
const tasks=Object.keys(panel).sort(), all=[0,1,2], n=tasks.length;
const labels=Object.fromEntries(methods.map(m=>[m,({catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',shared:'shared',common:'common',template:'TemplateBoost',iforest:'Interaction Forests'})[m]||m]));
const names={first:'Одна',cpu:'Лимит CPU',three:'Три',full:'Шесть',five:'Лимит пяти',earlier:'Замер 1',later:'Замер 2'};
const policyText={
 first:'первая настройка каждого метода',
 five:'общий лимит CPU для четырёх бустингов и леса',
 cpu:'выбор по валидации при общем лимите CPU, расходы в пределах лимита могут различаться',
 three:'минимум валидационной потери по трём настройкам',
 full:'минимум валидационной потери по всем шести настройкам',
 earlier:'проверка чувствительности, лимит и расходы только по первому замеру',
 later:'проверка чувствительности, лимит и расходы только по второму замеру'
};
const descriptions={
 ewf:'Победа хозяев в английской лиге',sevens:'Победа первой команды в регби-7',emmy:'Награда Emmy для программы',
 spi9:'Экстремальная засуха в штате',msrs:'Снижение розничного оборота в штате',melwalk:'Рост пешеходного потока в Мельбурне',
 noxrise:'Рост концентрации оксидов азота',cartrade:'Снижение стоимости экспорта автомобилей',
 bayclass:'Класс суточной загрузки дорог',harstairs:'Движение по лестнице',roommove:'Смена комнаты',rfclutter:'Радиоканал в помещении',
 vestibule:'Радиометки в тамбуре',vaflow:'Изменение транспортного потока',latencyup:'Замедление обработки запроса',
 piractive:'Активность в поле ИК-датчика',roundct:'Победа CT в раунде',appfee:'Платное приложение в Google Play',
 cartday:'Покупка в течение суток',aflhalf:'Победа в австралийском футболе',sungain:'Рост мощности за час',
 consolejp:'Положительные продажи игры в Японии',metglass:'Образование металлического стекла',
 zmetal:'Металлические свойства материала',hklead:'Сохранение лидерства на скачках'
};
const variantsInfo={
 shared:'Только общая ось A. В каждом разделяемом узле величина скачка своя.',
 template:'В каждом узле доступна любая из семи форм. Цена одной изменённой клетки равна двум.',
 free:'Те же формы, но изменение клетки бесплатно.',
 corners:'Из парных правил доступны только четыре способа выделить угол.',
 parity:'Единственное парное правило — XOR.',
 selective:'Выбор между осью A и общей парой в каждом узле. За использование пары платим ещё два.'
};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const num=(x,d=5)=>x.toFixed(d).replace('.',',').replace('-','−');
function sig(x){
 if(Math.abs(x)<=eps)return '0';
 const m=Math.abs(x);
 if(m>=1)return (x<0?'−':'+')+num(m,Number.isInteger(m)?0:3);
 return (x<0?'−':'+')+(m<.000005?m.toExponential(2).replace('.',','):num(m));
}
const pval=x=>x<.0001?'&lt;0,0001':num(x,Math.abs(.05-x)<.00005?7:4);
const cls=x=>x < -eps?'good':x>eps?'bad':'muted';
let rival='catboost', task=null, method='common', left, right, metric, reps, ablating=false, sign, rows;
const explainKeys=['frac','fixed10','free10'];
const fiveMethods=[...core,'iforest'];
function stat(items,showRule){
 const result=items.map(x=>`<tr><td>${labels[x.model]}${showRule?` <small class="rulecell">${names[x.rule]}</small>`:''}</td>
 <td class="${cls(x.delta)}"><b>${sig(x.delta)}</b></td><td class="hide">${sig(x.median)}</td>
 <td class="hide"><div class="band"><div class="win" style="width:${100*x.wins/n}%"></div><div style="width:${100*x.ties/n}%"></div><div class="lose" style="width:${100*x.losses/n}%"></div></div></td>
 <td><span class="good">${x.wins}</span> / ${x.ties} / <span class="bad">${x.losses}</span></td>
 <td class="hide">${pval(x.p)}</td><td>${pval(x.holm)}</td></tr>`).join('');
 return `<div class="scroll"><table class="stat"><thead><tr><th>Соперник</th><th>Средняя Δ</th><th class="hide">Медиана Δ</th><th class="hide"></th>
 <th><abbr title="Победы, ничьи, поражения">В / Н / П</abbr></th><th class="hide">p</th><th>p Холма</th></tr></thead><tbody>${result}</tbody></table></div>`;
}
const masks=[1,2,4,8,6,12,10], maskNames=['Угол 00','Угол 01','Угол 10','Угол 11','XOR','Ось A','Ось B'];
let pattern=4, local=3;
function price(i,j){
 const mismatch=masks[i]^masks[j];
 const d=[1,2,4,8].filter(k=>mismatch&k).length;
 return Math.min(d,4-d);
}
function showPrice(){
 function buttons(id,count,focus){
  $(id).innerHTML=masks.slice(0,count).map((m,index)=>{
    const cells=[1,2,4,8].map(t=>`<i class="${m&t?'on':''}"></i>`).join('');
    return `<button data-index="${index}" aria-pressed="${index===focus}"><span class="mask" aria-hidden="true">${cells}</span>${maskNames[index]}</button>`;
  }).join('');
 }
 buttons('pattern',5,pattern);
 buttons('local',7,local);
 const cost=price(pattern,local);
 $('edits').innerHTML=`<b>${maskNames[pattern]} → ${maskNames[local]}</b> · Правок с учётом обмена ветвей — ${cost}. Штраф в TemplateBoost <b>${cost} × 2 = ${2*cost}</b>. В free он равен 0. ${cost?'В common такая замена запрещена.':'В common это допустимо.'}`;
}
for(const id of ['pattern','local'])$(id).onclick=e=>{
 const b=e.target.closest('button');
 if(!b)return;
 if(id==='pattern')pattern=Number(b.dataset.index);else local=Number(b.dataset.index);
 showPrice();
 $(id).querySelector('[aria-pressed=true]').focus({preventScroll:true});
};
function fields(r,models){
 const cells=models.map(m=>{
   const s=overall[r][m];
   return `<tr><td>${labels[m]}</td><td>${num(s.frac,4)}</td><td>${num(s.fixed10,4)}</td><td>${num(s.free10,4)}</td></tr>`;
 }).join('');
 return `<div class="scroll"><table class="contrast"><thead><tr><th>Метод</th>
  <th>Поля для 90 % ↓</th><th>Тройка с фиксацией ↑</th><th>Тройка свободно ↑</th></tr></thead>
  <tbody>${cells}</tbody></table></div>`;
}
const checks=[
 ['descriptive','Средняя Δ и победы'],['adjusted','Все p Холма ≤ 0,05'],
 ['concentration','Доля полей'],['stability','Устойчивость']
];
function flags(rule){
 const g=gates[rule];
 return '<div class="gates">'+checks.map(([key,label])=>
   `<span class="${g[key]?'good':'bad'}">${label} · ${g[key]?'да':'нет'}</span>`).join('')+'</div>';
}
function headline(){
 $('stamp').textContent=`Проверка 250   ·   Источников — ${n}   ·   Разрезов на каждый — 3`;
 const required=['first','cpu'];
 const pass=(...keys)=>required.every(r=>keys.every(k=>gates[r][k]));
 const descriptive=pass('descriptive'), significance=pass('adjusted')&&descriptive;
 const explain=pass('concentration','stability');
 function mark(label,ok,text){
   return `<div><span class="small">${label}</span><b class="${ok?'good':'bad'}">${ok?'Выполнено':'Не выполнено'}</b><span class="small">${text}</span></div>`;
 }
 $('summary').innerHTML=`<div class="summary">
   ${mark('Качество',descriptive,'Средняя Δ и большинство побед')}
   ${mark('Статистический критерий',significance,'Качество и поправка Холма')}
   ${mark('Свойства объяснений',explain,'Доля полей и устойчивость тройки')}
   </div><p class="hero-text">${significance&&explain?'На этой панели выполнены все заданные критерии.':'Совместное подтверждение по плану не получено.'}</p>`;
 $('result').innerHTML=stat(main,false)+flags('first');
 $('budget').innerHTML=stat(cpu,false)+flags('cpu');
 $('combined').innerHTML=stat(both,true);
 $('secondary').innerHTML=stat(secondary,true);
 $('variants').innerHTML=stat(variants,false);
 $('expanded').innerHTML=stat(expanded,false);
 $('forest').innerHTML=stat(forest,true);
 $('templateStats').innerHTML=stat(template,false);
 const g=gates.template;
 $('templateFields').innerHTML=fields('first',['template',...core.slice(1)])+
   '<p>По сравнению со всеми тремя библиотеками критерий доли полей '+
   (g.concentration?'выполнен':'не выполнен')+', критерий устойчивости '+(g.stability?'выполнен':'не выполнен')+'.</p>';
 showPrice();
 const tag=r=>`<h3>${r==='first'?'Одна траектория':'Общий лимит CPU'}</h3>`;
 $('quality').innerHTML=required.map(r=>{
   const cells=(r==='first'?[...fiveMethods,'template']:core).map(m=>{
     const z=overall[r][m];
     return `<tr><td>${labels[m]}</td><td>${num(z.loss)}</td><td>${num(z.auc)}</td><td>${num(z.brier)}</td>
       <td>${num(z.cpu,4)}</td><td>${num(z.trees,2)}</td></tr>`;
   }).join('');
   return tag(r)+`<div class="scroll"><table class="fields"><thead><tr><th>Метод</th>
   <th>Log Loss ↓</th><th>AUC ↑</th><th>Brier ↓</th><th>CPU ↓</th><th>Деревья</th></tr></thead><tbody>${cells}</tbody></table></div>`;
 }).join('');
 $('info').innerHTML=variants.map(x=>`<p><b>${labels[x.model]}</b> · ${variantsInfo[x.model]}</p>`).join('');
 $('contrast').innerHTML=required.map(r=>tag(r)+fields(r,core)).join('');
}
const run=(t,m,i)=>panel[t].models[m][i];
const score=(r,rule,key=metric)=>r.pools[rule][key];
const offered=(m,r,k=metric)=>policies[m].includes(r)&&!(m==='iforest'&&explainKeys.includes(k));
const value=(t,m,rule,key=metric)=>offered(m,rule,key)?mean(reps.map(i=>score(run(t,m,i),rule,key))):null;
function comparison(m){
 const samples=tasks.map(t=>{
   const x=value(t,method,left), y=value(t,m,right);
   return {t,x,y,d:x-y};
 });
 const ds=samples.map(s=>s.d),avg=mean(ds);
 const w=ds.filter(d=>d*sign < -eps).length,l=ds.filter(d=>d*sign>eps).length;
 return {samples,avg,w,l};
}
function policyTable(){
 const titles=rules.map(r=>`<th>${names[r]}</th>`).join('');
 const cells=methods.map(m=>{
   const counts=Array(m==='iforest'?3:core.includes(m)?6:1).fill(0);
   for(const t of tasks)for(const i of reps)counts[run(t,m,i).best]++;
   const values=rules.map(r=>`<td>${offered(m,r)?fmt(mean(tasks.map(t=>value(t,m,r)))):'—'}</td>`).join('');
   return `<tr><td>${labels[m]}</td>${values}<td>${counts.join(' / ')}</td></tr>`;
 }).join('');
 $('byrule').innerHTML=`<p>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</p>
 <div class="scroll"><table class="fields"><thead><tr><th>Метод</th>${titles}<th>Выбор 1 / 2 / 3 / 4 / 5 / 6</th></tr></thead><tbody>${cells}</tbody></table></div>
 <p class="small">Режим «Шесть» использует минимум валидационной потери среди всех настроек.
 Последний столбец показывает, сколько раз каждая настройка победила по всей сетке. У Interaction Forests три попытки, у каждого контроля одна. Прочерк означает отсутствие режима или измерения. Всего ${n*reps.length} решений на метод, в том числе повторные разрезы одних источников.</p>`;
}
function update(){
 left=$('left').value;right=$('right').value;metric=$('metric').value;
 reps=$('rep').value==='all'?all:[Number($('rep').value)];
 sign=['auc','fixed10','free10'].includes(metric)?-1:1;
 const extra=({trees:'Сравниваем размер сохранённого леса.',cpu:'Время процессора показано в секундах.',frac:'Средняя доля полей для 90 % абсолютных вкладов.',
    fixed10:'Доля устойчивых троек при сохранении базового логита.',free10:'Доля устойчивых троек без сохранения базового логита.'})[metric]||'';
 const choices=ablating?variants.map(x=>x.model):fiveMethods.slice(1).filter(m=>policies[m].includes(right));
 if(!choices.includes(rival)||!offered(rival,right))rival=choices.find(m=>offered(m,right));
 $('direction').textContent=`Δ = ${labels[method]} − соперник. Лучше для ${labels[method]}, когда Δ ${sign===1?'ниже':'выше'} нуля. ${extra}`;
 $('ruleinfo').innerHTML=ablating?`<b>common − ${labels[rival]}</b> · ${variantsInfo[rival]} Обе стороны используют первую траекторию.`:
   left===right?`<b>Обе стороны</b> · ${policyText[left]}.`:
   `<b>${labels[method]}</b> · ${policyText[left]}.<br><b>Соперник</b> · ${policyText[right]}. Правила разные, сравнение описательное.`;
 for(const [id,key] of Object.entries(presets))
   $(id).setAttribute('aria-pressed',String(ablating?id==='controls':method==='template'?id==='template':
     !['controls','template'].includes(id)&&left===right&&key===left));
 $('methods').className=ablating?'methods variantList':'methods';
 $('methods').innerHTML=choices.map(m=>{
   if(!offered(m,right))return '<button disabled><b>Interaction Forests</b><small>Вклады не измерялись</small></button>';
   const {samples,avg,w,l}=comparison(m);
   if(m===rival)rows=samples;
   return `<button data-id="${m}" aria-pressed="${m===rival}" title="${variantsInfo[m]||labels[m]}"><b>${labels[m]}</b>
     <strong class="${cls(avg*sign)}">${sig(avg)}</strong><small>${w} / ${n-w-l} / ${l} · В / Н / П</small></button>`;
 }).join('');
 policyTable();
 draw();
}
function draw(){
 const order=$('sort').value;
 rows.sort((a,b)=>(order==='size'?Math.abs(b.d)-Math.abs(a.d):order==='delta'?(a.d-b.d)*sign:0)||a.t.localeCompare(b.t,'en'));
 if(!task)task=rows[0].t;
 const max=Math.max(eps,...rows.map(v=>Math.abs(v.d)));
 const avg=mean(rows.map(v=>v.d)),direction=d=>cls(d*sign);
 const ordered=rows.map(v=>v.d).sort((a,b)=>a-b);
 const med=(ordered[(n-1)>>1]+ordered[n>>1])/2;
 const loo=n>1?` Без одного источника средняя Δ от ${sig((avg*n-ordered[n-1])/(n-1))} до ${sig((avg*n-ordered[0])/(n-1))}.`:'';
 const pair=n>2?` Без двух — от ${sig((avg*n-ordered[n-1]-ordered[n-2])/(n-2))} до ${sig((avg*n-ordered[0]-ordered[1])/(n-2))}.`:'';
 const a=mean(rows.map(v=>v.x)), b=mean(rows.map(v=>v.y));
 const noPir=n>1&&panel.piractive?` Без piractive средняя Δ ${sig(mean(rows.filter(x=>x.t!=='piractive').map(x=>x.d)))}.`:'';
 $('chartinfo').innerHTML=`<b>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</b><br>
 ${labels[method]} (${names[left]}) ${num(a)} − ${labels[rival]} (${names[right]}) ${num(b)}<br>
 Средняя Δ <b class="${direction(avg)}">${sig(avg)}</b>, медиана ${sig(med)}.${loo}${pair}${noPir}`;
 $('chart').innerHTML=rows.map(({t,d})=>{
   const c=direction(d), width=50*Math.abs(d)/max;
   const bar=c==='muted'?'':`<i class="${c==='good'?'win':'lose'}" style="${c==='good'?'right':'left'}:50%;width:${width}%"></i>`;
   return `<button data-id="${t}" aria-pressed="${t===task}" title="${descriptions[t]||t}"><span>${t}</span>
     <span class="track">${bar}</span><b class="${c}">${sig(d)}</b></button>`;
 }).join('');
 details();
}

function fmt(x,kind=metric){
 if(x===null)return "—";
 return kind==='trees'?num(x,Number.isInteger(x)?0:2):num(x);
}
function details(){
 const item=panel[task], name=labels[rival], selected=rows.find(v=>v.t===task);
 const metricLabel=$('metric').selectedOptions[0].textContent;
 function pairRow(label,x,y,focus){
   return `<tr class="${focus?'focus':''}"><td>${label}</td><td>${fmt(x)}</td><td>${fmt(y)}</td>
   <td class="${cls(sign*(x-y))}"><b>${sig(x-y)}</b></td></tr>`;
 }
 const splits=all.map(i=>pairRow('Разрез '+i,score(run(task,method,i),left),score(run(task,rival,i),right),reps.length===1 && reps.includes(i))).join('');
 const avg=pairRow('Среднее',mean(all.map(i=>score(run(task,method,i),left))),mean(all.map(i=>score(run(task,rival,i),right))),reps.length===3);
 const sets=item.n.map((s,i)=>`<tr><td>${i}</td>${s.map(v=>`<td>${v.toLocaleString('ru-RU')}</td>`).join('')}</tr>`).join('');
 const metrics=[...$('metric').options].map(option=>{
   const key=option.value,a=value(task,method,left,key),b=value(task,rival,right,key);
   if(b===null)return `<tr><td>${option.textContent}</td><td>${fmt(a,key)}</td><td>—</td><td>—</td></tr>`;
   const higher=['auc','fixed10','free10'].includes(key);
   return `<tr class="${key===metric?'focus':''}"><td>${option.textContent}</td><td>${fmt(a,key)}</td><td>${fmt(b,key)}</td>
    <td class="${cls((higher?-1:1)*(a-b))}">${sig(a-b)}</td></tr>`;
 }).join('');
 const choices=ablating?'':`<h3>Выбор по валидации</h3>
 <p class="small">Победитель по всей сетке независимо от выбранного режима. Шесть настроек для каждого из четырёх бустингов, три для Interaction Forests, одна для TemplateBoost. Темпы шести настроек по порядку — 0,05, 0,09, 0,12, 0,07, 0,07 и 0,10.</p>
 <table><thead><tr><th>Разрез</th><th>0</th><th>1</th><th>2</th></tr></thead><tbody>
 ${[method,rival].map(m=>`<tr><td>${labels[m]}</td>${all.map(i=>`<td><span class="pick">${run(task,m,i).best+1}</span></td>`).join('')}</tr>`).join('')}</tbody></table>`;
 const allRules=rules.map(r=>`<tr><td>${names[r]}</td>${fiveMethods.map(m=>`<td>${fmt(value(task,m,r))}</td>`).join('')}</tr>`).join('');
 $('detail').innerHTML=`<div class="row"><span class="tag">${task}</span><a class="back small" href="#sources">К списку ↑</a></div>
 <h2>${descriptions[task]||task}</h2><p class="small">Исходных полей — ${item.fields}, числовых столбцов — ${item.width}.</p>
 <h3>${metricLabel} · <span class="${cls(sign*selected.d)}">Δ ${sig(selected.d)}</span></h3>
 <p class="small">${labels[method]} (${names[left]}) − ${name} (${names[right]})</p>
 <div class="scroll"><table><thead><tr><th>Выборка</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead>
 <tbody>${splits}${avg}</tbody></table></div>
 <h3>Все показатели</h3><p class="small">${$('rep').selectedOptions[0].textContent} · Стрелка указывает желаемое направление. Прочерк у леса означает отсутствие измерения.</p>
 <div class="scroll"><table><thead><tr><th>Метрика</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead><tbody>${metrics}</tbody></table></div>
 ${choices}
 <details><summary>Размеры выборок</summary>
 <div class="scroll"><table><thead><tr><th>№</th><th>Обучение</th><th>Валидация</th><th>Тест</th></tr></thead><tbody>${sets}</tbody></table></div></details>
 <details><summary>Все правила пяти основных методов для ${task}</summary><p class="small">${metricLabel} · ${$('rep').selectedOptions[0].textContent}</p><div class="scroll">
 <table><thead><tr><th>Правило</th>${fiveMethods.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead><tbody>${allRules}</tbody></table></div></details>`;
}
const presets={libs:'first',matched:'cpu',three:'three',full:'full',five:'five',controls:'first',template:'first'};
function preset(mode){
 ablating=mode==='controls';
 method=mode==='template'?'template':'common';
 for(const id of ['left','right']){
   $(id).disabled=ablating||method==='template';
   const opts=$(id).disabled?['first']:rules;
   $(id).innerHTML=opts.map(r=>`<option value="${r}">${names[r]}</option>`).join('');
   $(id).value=presets[mode];
 }
 update();
}
for(const btn of Object.keys(presets))$(btn).onclick=()=>preset(btn);
for(const el of ['left','right','metric','rep'])$(el).onchange=update;
$('sort').onchange=draw;
$('methods').onclick=e=>{
 const b=e.target.closest('button');
 if(b){rival=b.dataset.id;update();$('methods').querySelector('[aria-pressed=true]').focus({preventScroll:true})}
};
$('chart').onclick=e=>{
 const b=e.target.closest('button');
 if(!b)return;
 task=b.dataset.id;
 for(const row of $('chart').children)row.setAttribute('aria-pressed',String(row===b));
 details();
 const box=$('detail').getBoundingClientRect();
 if(matchMedia('(max-width:930px)').matches || box.top < -40 || box.top>innerHeight-200)$('detail').scrollIntoView();
};
headline();preset('libs');
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Review.html once")
    args = parser.parse_args()
    html = render()
    if args.build:
        with OUTPUT.open("xb") as f:
            f.write(html)
        print("Created", OUTPUT.name)
    else:
        ledger.require(OUTPUT.read_bytes() == html, "Review.html differs from archive")
        print("Verified", OUTPUT.name)


if __name__ == "__main__":
    main()
