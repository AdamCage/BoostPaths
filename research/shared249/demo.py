"""Offline review of source-level comparisons in study 249."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.shared249 import ledger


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
                count = len(ledger.policies(model))
                require(set(run) == {"best", "pools"} and type(run["best"]) is int
                        and 0 <= run["best"] < (ledger.SLOTS if model in ledger.CORE else 1), "Validation winner")
                require(set(run["pools"]) == set(ledger.policies(model)), "Policy schedule")
                for pool in run["pools"].values():
                    require(set(pool) == set(METRICS) and
                            all(ledger.finite(v) and v >= 0 for v in pool.values()) and
                            type(pool["trees"]) is int and pool["trees"] >= 1 and
                            all(pool[m] <= 1 + EPS for m in ("auc", "brier", "frac", "fixed10", "free10")), "Metrics")


def _aggregate(data):
    """Average three splits before giving each source the same weight."""
    return {(model, rule): {
        task: {key: mean(r["pools"][rule][key] for r in item["models"][model]) for key in METRICS}
        for task, item in data.items()}
        for model in ledger.MODES for rule in ledger.policies(model)}


def _comparison(agg, model, rule):
    first, opponent = agg["shared", rule], agg[model, rule]
    diff = [x["loss"] - opponent[task]["loss"] for task, x in first.items()]
    wins = sum(d < -EPS for d in diff)
    losses = sum(d > EPS for d in diff)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(model=model, rule=rule, delta=mean(diff),
                wins=wins, ties=len(diff)-n, losses=losses, p=p, median=median(diff))


def _family(agg, rivals):
    rows = [_comparison(agg, method, rule) for method, rule in rivals]
    bound = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        bound = max(bound, min(1., row["p"] * (len(rows)-i)))
        row["holm"] = bound
    return rows


def render(data=None):
    if data is None:
        from research.shared249.tables import interactive
        data = interactive()
    _validate(data)
    agg = _aggregate(data)
    main = _family(agg, [(m, "first") for m in ledger.LIBS])
    cpu = _family(agg, [(m, "cpu") for m in ledger.LIBS])
    both = _family(agg, [(m, r) for r in ("first", "cpu") for m in ledger.LIBS])
    secondary = _family(agg, [(m, r) for r in ("three", "full") for m in ledger.LIBS])
    variants = _family(agg, [(m, "first") for m in ledger.MODES if m not in ledger.CORE])
    overall = {r: {m: {key: mean(row[key] for row in agg[m, r].values()) for key in METRICS}
                   for m in ledger.CORE} for r in ("first", "cpu")}
    gates = {}
    for family, rows in (("first", main), ("cpu", cpu)):
        ours = overall[family]["shared"]
        rivals = [overall[family][m] for m in ledger.LIBS]
        gates[family] = dict(
            descriptive=all(x["delta"] < 0 and 2*x["wins"] > len(data) for x in rows),
            adjusted=all(x["holm"] <= .05 for x in rows),
            concentration=all(ours["frac"] <= x["frac"] for x in rivals),
            stability=all(ours["fixed10"] >= x["fixed10"] for x in rivals))
    payload = dict(panel=data, methods=ledger.MODES, core=ledger.CORE, rules=ledger.RULES,
                   policies={m: ledger.policies(m) for m in ledger.MODES},
                   main=main, cpu=cpu, both=both, secondary=secondary, variants=variants,
                   overall=overall, gates=gates, eps=EPS)
    packed = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", packed.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>SharedBoost · Проверка 249</title>
<style>
:root{--ink:#172e42;--soft:#516475;--rule:#d6e0e3;--green:#00695e;--red:#a83927;--wash:#edf4f3;--blue:#245ba1}
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}button,select{font:inherit;color:inherit;background:white;cursor:pointer;border:1px solid #becdd3;border-radius:8px;padding:8px 11px}button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #df922d;outline-offset:3px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-.043em;font-weight:680;max-width:900px;margin:12px 0}
h2{font-size:25px;line-height:1.23;letter-spacing:-.025em}h3{font-size:18px}strong,b{font-weight:650}p{max-width:900px}
.wrap{width:min(1200px,93%);margin:auto}header{background:#122c40;color:#fff;padding:19px 0 53px}header p{color:#d7e5ed;font-size:16px}
nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{border-bottom:1px solid #365064;padding-bottom:15px;margin-bottom:26px;font-size:14px}nav b{font-size:17px}
nav a{margin-left:17px;color:#dcf6ef}.logo{display:flex;gap:10px;align-items:center}.logo svg{width:26px;height:26px}
.tag{font-size:12px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--green)}header .tag{color:#96e6d4}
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

.diagram{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:17px 0 11px}.diagram>div{border:1px solid #d5e0e5;padding:12px;border-radius:10px}.diagram svg{width:100%;height:62px;display:block;margin-bottom:8px}.diagram p{font-size:13px;margin-top:3px}
#methods.variantList{grid-template-columns:repeat(auto-fit,minmax(218px,1fr))}
.variantList button{padding:9px 11px}.variantList strong{font-size:17px;margin:0}
.pick{display:inline-block;background:var(--wash);padding:3px 8px;border-radius:5px;font-weight:600}
#chartinfo{line-height:1.75}.fields td,.fields th{font-size:13px}.fields td:first-child{min-width:76px}
@media(max-width:700px){.diagram{display:block}.diagram>div{display:grid;grid-template-columns:100px auto;align-items:center;margin-bottom:7px;column-gap:13px}.diagram svg{grid-row:span 2;margin:0}.methods{grid-template-columns:1fr 1fr}.diagram p{font-size:12px}#methods.variantList{grid-template-columns:repeat(2,minmax(0,1fr))}.variantList button{font-size:12px}.variantList strong{font-size:15px}}
.summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:12px 0}
.summary>div{border:1px solid var(--rule);padding:11px 14px;border-radius:10px;background:#f8fafb}
.summary b{display:block;font-size:19px;letter-spacing:-.02em}
.gates{font-size:13px;font-weight:600;display:flex;gap:7px;flex-wrap:wrap;margin:5px 0}
.gates span{border-radius:8px;padding:5px 8px;background:#e5f4ec}
.gates span.bad{background:#ffede5}.rows{margin:22px 0 0;padding-top:16px;border-top:1px solid var(--rule)}
.hero-text{font-size:16px;font-weight:600}.panelNote{color:var(--soft);font-size:14px}
@media(min-width:701px) and (max-width:970px){.diagram{grid-template-columns:1fr 1fr}}
@media(max-width:700px){.summary{grid-template-columns:1fr;gap:6px}.summary>div{padding:9px 12px}
.summary b{font-size:16px}.gates{font-size:12px}.diagram>div{grid-template-columns:110px minmax(0,1fr)}
.diagram svg{height:auto}.stat{margin:8px 0}}
@media(max-width:390px){.diagram>div{grid-template-columns:90px minmax(0,1fr)}.methods button{padding:7px}.key div{font-size:10px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="logo"><svg viewBox="0 0 30 30" aria-hidden="true"><path d="M5 25V5M5 10H17V4M17 10v7h9M5 20h7v5" fill="none" stroke="#90e5d2" stroke-width="3"/></svg><b>BoostPaths</b> / 249</div>
<div><a href="#primary">Главный итог</a><a href="#explore">Разбор</a><a href="#limits">Методика</a></div></nav>
<span class="tag" id="stamp"></span>
<h1>Один порог для всего уровня</h1>
<p>Сохраняется ли результат SharedBoost на новых источниках данных при одной попытке и при общем лимите CPU?</p>
</div></header>
<main class="wrap">
<noscript>Включите JavaScript для просмотра локальных таблиц. Подключение к сети не требуется.</noscript>
<section class="paper" id="primary">
<div class="row"><h2>Две обязательные проверки</h2><span class="tag">Основной итог</span></div>
<p class="small">Δ Log Loss = SharedBoost − библиотека. Отрицательная разность выгодна SharedBoost. Один источник даёт один голос после усреднения трёх разрезов.</p>
<div id="summary"></div>
<p class="panelNote">Требования к качеству действуют против каждой библиотеки в обоих режимах. Средняя Δ должна быть отрицательной, число побед должно превышать половину числа источников. Двусторонний точный знаковый тест исключает ничьи. Для статистического подтверждения нужны все p ≤ 0,05 после поправки Холма внутри каждой тройки. В / Н / П — победы, ничьи и поражения SharedBoost.</p>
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
<p>Для каждого режима SharedBoost должен в среднем использовать не больше полей для покрытия 90 % абсолютной массы вкладов и сохранять состав и знаки тройки не реже, чем каждая библиотека. В критерий входит перенос до 10 % массы с сохранением среднего опорного логита. Свободный перенос приведён отдельно.</p>
<div id="contrast"></div></details>
<details><summary>Общая поправка Холма на шесть сравнений</summary>
<p>Здесь объединены обе тройки. Это дополнительная проверка чувствительности к выбору семейства.</p>
<div id="combined"></div></details>
<details><summary>Одинаковое число попыток · три и шесть</summary>
<p>Сравниваем первые три и все шесть настроек при выборе по валидации. Для этих шести сравнений действует собственная поправка Холма. Результаты не заменяют обязательные проверки.</p>
<div id="secondary"></div></details>
</section>
<section class="paper" id="mechanism">
<h2>Что можно изменить на уровне дерева</h2>
<p class="small">Синим показано условие A по одному полю. Оранжевым — общее условие P по двум полям, например XOR. Высота столбиков обозначает разные величины скачка. Это иллюстрация вариантов, а не дерево из эксперимента.</p>
<div class="diagram" id="diagrams"></div>
<p>За применение парного правила взимается штраф. Вариант <b>scout</b> только в корне дополнительно перебирает пары сбалансированных порогов, до 64 полей. Он может выбрать XOR, не содержащий лучший одиночный порог. Ни один контроль не заменяет заранее выбранный <b>shared</b>.</p>
<details><summary>Пять контрольных вариантов</summary>
<p>Сравниваются первые траектории. Δ Log Loss = shared − контроль. Поправка Холма рассчитана по пяти строкам. Для детального просмотра нажмите «Варианты дерева».</p>
<div id="variants"></div><div class="rules" id="info"></div></details>
</section>
<section class="paper" id="explore">
<div class="row"><h2>Подробное сравнение</h2><div class="quick">
<button id="libs">Одна</button><button id="matched">Лимит CPU</button><button id="three">Три</button><button id="full">Шесть</button><button id="controls">Варианты дерева</button></div></div>
<div class="controls">
<label>Метрика<select id="metric">
<option value="loss">Log Loss ↓</option><option value="auc">AUC ↑</option><option value="brier">Brier ↓</option>
<option value="cpu">CPU, секунды ↓</option><option value="trees">Число деревьев ↓</option>
<option value="frac">Поля для 90 % ↓</option><option value="fixed10">Тройка, фиксация ↑</option><option value="free10">Тройка, свободно ↑</option></select></label>
<label>Правило SharedBoost<select id="left"></select></label><label>Правило соперника<select id="right"></select></label>
<label>Разрезы<select id="rep"><option value="all">Среднее трёх</option><option value="0">Разрез 0</option><option value="1">Разрез 1</option><option value="2">Разрез 2</option></select></label></div>
<p class="small" id="direction"></p>
<div class="methods" id="methods" aria-label="Выбор соперника"></div>
<p class="small">Выберите карточку, чтобы разобрать пару. На карточке указаны средняя разность, число побед, ничьих и поражений SharedBoost по выбранной метрике.</p>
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
<li>Метод shared выделили после просмотра результатов 248 и заранее зафиксировали для этой проверки. Здесь только новые источники с общим внешним тестом для трёх разрезов внутри каждого источника. Сначала усредняются разрезы, затем источники с равными весами. Переключение разреза меняет только описательный разбор.</li>
<li>На первой траектории темп 0,05, глубина 8 либо 63 листа у LightGBM, регуляризация 6 в собственной шкале каждого метода. Максимум 1536 шагов, остановка после 50 шагов без строгого улучшения. Берём первый минимум по валидации. После выбора обучающие и валидационные строки не объединяем. У библиотек те же числовые входы. Полный поиск настроек и встроенная обработка категорий здесь не проверяются.</li>
<li>Стоимость поиска — максимум двух измерений накопленного времени обучения на одном потоке, включая валидацию и сохранение деревьев. Для диагностик «Замер 1» и «Замер 2» лимит и расходы рассчитываются по отдельному измерению. Общий лимит применяется ретроспективно. Для исследования достроили все шесть траекторий. Тестовые прогнозы и объяснения в расход CPU на подбор не включены. Указано фактическое число оставленных деревьев, которое у LightGBM иногда меньше номера шага. Меньший размер леса сам по себе не означает лучшего прогноза.</li>
<li>На 32 тестовых объектах каждого разреза вклад измеряется на шкале логита с четырьмя основными опорами и четырьмя резервными. Проверяется сохранение состава и знаков трёх ведущих полей при любом переносе до 10 % массы. Фиксация сохраняет средний опорный логит данной модели. Свободный режим снимает это условие. Доли от 0 до 1 описывают свойства объяснений, а не понимание людьми.</li>
<li>Ничья при |Δ| ≤ 10⁻¹². Знаковый тест предполагает независимые равновероятные знаки при нулевой гипотезе. Источники не отбирались случайно и могут быть связаны общими событиями. Выигрыши на дополнительных метриках и контролях не меняют основной критерий.</li>
</ul></section>
<div class="row small"><span>BoostPaths · 249 · Локальные агрегаты без исходных записей</span><a href="#primary">К главному итогу ↑</a></div>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {panel,methods,core,policies,rules,main,cpu,both,secondary,variants,overall,gates,eps}=JSON.parse($('payload').textContent);
const tasks=Object.keys(panel).sort(), all=[0,1,2], n=tasks.length;
const labels=Object.fromEntries(methods.map(m=>[m,({catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',shared:'SharedBoost'})[m]||m]));
const names={first:'Одна',cpu:'Лимит CPU',three:'Три',full:'Шесть',earlier:'Замер 1',later:'Замер 2'};
const policyText={
 first:'первый набор настроек с темпом 0,05',
 cpu:'выбор по валидации при общем лимите CPU, расходы в пределах лимита могут различаться',
 three:'минимум валидационной потери по трём настройкам',
 full:'минимум валидационной потери по всем шести настройкам',
 earlier:'проверка чувствительности, лимит и расходы только по первому замеру',
 later:'проверка чувствительности, лимит и расходы только по второму замеру'
};
const descriptions={
 chartup:'Продвижение в Billboard Hot 100',windmake:'Производитель ветротурбины',
 forecastus:'Знак ошибки прогноза температуры',cycleway:'Направление велопотока в Сиэтле',fuelcut:'Изменение выбросов',
 tranlake:'Подсчёты журавлей',ansett:'Недельный пассажиропоток Ansett',
 gasstim:'Газовые датчики',stadium:'Трафик у стадиона',penupper:'Рукописные символы',scitos:'Навигация робота',
 arabiczero:'Распознавание цифр на слух',gestrest:'Фазы жестов',cargodelay:'Сроки грузоперевозок',
 weeksale:'Недельные продажи',valve:'Состояние клапана',basketweek:'Заказы Instacart',olistlate:'Доставка Olist',
 steamos:'Игры Steam',atprank:'Матчи ATP',nhlhome:'Хоккей NHL',deload:'Электрическая нагрузка в Германии'
};
const variantsInfo={
 common:'Общее правило уровня можно заменить одной парой для всех разделяемых узлов. Один штраф за уровень.',
 selective:'Родители могут сохранить порог A или использовать одну и ту же пару P. Доплата за замену у каждого родителя.',
 scout:'Как selective, плюс отдельный поиск XOR в корне без привязки к полю A.',
 untethered:'Снята регуляризация логитов относительно начального значения.',
 joint:'PooledBoost из серии 248. Локальные исключения, стягивание общих скачков и свой поиск пар.'
};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const num=(x,d=5)=>x.toFixed(d).replace('.',',').replace('-','−');
function sig(x){
 if(Math.abs(x)<=eps)return '0';
 const m=Math.abs(x);
 if(m>=1)return (x<0?'−':'+')+num(m,Number.isInteger(m)?0:3);
 return (x<0?'−':'+')+(m<.000005?m.toExponential(2).replace('.',','):num(m));
}
const pval=x=>x<.0001?'&lt;0,0001':num(x,4);
const cls=x=>x < -eps?'good':x>eps?'bad':'muted';
let rival='catboost', task=null, left, right, metric, reps, ablating=false, sign, rows;
function stat(items,showRule){
 const result=items.map(x=>`<tr><td>${labels[x.model]}${showRule?` <small class="rulecell">${names[x.rule]}</small>`:''}</td>
 <td class="${cls(x.delta)}"><b>${sig(x.delta)}</b></td><td class="hide">${sig(x.median)}</td>
 <td class="hide"><div class="band"><div class="win" style="width:${100*x.wins/n}%"></div><div style="width:${100*x.ties/n}%"></div><div class="lose" style="width:${100*x.losses/n}%"></div></div></td>
 <td><span class="good">${x.wins}</span> / ${x.ties} / <span class="bad">${x.losses}</span></td>
 <td class="hide">${pval(x.p)}</td><td>${pval(x.holm)}</td></tr>`).join('');
 return `<div class="scroll"><table class="stat"><thead><tr><th>Соперник</th><th>Средняя Δ</th><th class="hide">Медиана Δ</th><th class="hide"></th>
 <th><abbr title="Победы, ничьи, поражения">В / Н / П</abbr></th><th class="hide">p</th><th>p Холма</th></tr></thead><tbody>${result}</tbody></table></div>`;
}
function diagram(which,title,text){
 function fork(x,symbol,height){
  const color=symbol==='A'?'#245ba1':'#a44a23';
  return `<g transform="translate(${x},0)" stroke="${color}" fill="white" stroke-width="1.8">
    <path d="M0,18 L-22,39 M0,18 L22,39" fill="none"/>
    <circle cx="0" cy="14" r="13"/>
    <text x="0" y="18" stroke="none" fill="${color}" text-anchor="middle" font-size="12" font-weight="700">${symbol}</text>
    <rect x="-32" y="39" width="20" height="9" rx="2" fill="${color}"/>
    <rect x="12" y="39" width="20" height="${height}" rx="2" fill="${color}"/></g>`;
 }
 const body=which===3?
   `<g transform="translate(24,7)"><rect width="43" height="37" rx="7" fill="#ecf1f8"/>
    <rect x="71" width="43" height="37" rx="7" fill="#ecf1f8"/>
    <path d="M132 18h36l-7 -6 m7 6l-7 6" fill="none" stroke="#52758b" stroke-width="2"/>
    <g fill="#245ba1" font-size="17" font-weight="650"><text x="16" y="24">C</text>
    <text x="86" y="24">D</text><text x="49" y="24">⊕</text></g></g>${fork(238,'⊕',22)}`:
   [38,136,234].map((x,i)=>fork(x,which===0||which===2&&i===1?'A':'P',[5,26,17][i])).join('');
 return `<div><svg viewBox="0 0 272 70" aria-hidden="true">${body}</svg><b>${title}</b><p>${text}</p></div>`;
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
 $('stamp').textContent=`Проверка 249   ·   Источников — ${n}   ·   Разрезов на каждый — 3`;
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
 const tag=r=>`<h3>${r==='first'?'Одна траектория':'Общий лимит CPU'}</h3>`;
 $('quality').innerHTML=required.map(r=>{
   const cells=core.map(m=>{
     const z=overall[r][m];
     return `<tr><td>${labels[m]}</td><td>${num(z.loss)}</td><td>${num(z.auc)}</td><td>${num(z.brier)}</td>
       <td>${num(z.cpu,4)}</td><td>${num(z.trees,2)}</td></tr>`;
   }).join('');
   return tag(r)+`<div class="scroll"><table class="fields"><thead><tr><th>Метод</th>
   <th>Log Loss ↓</th><th>AUC ↑</th><th>Brier ↓</th><th>CPU ↓</th><th>Деревья</th></tr></thead><tbody>${cells}</tbody></table></div>`;
 }).join('');
 $('info').innerHTML=variants.map(x=>`<p><b>${labels[x.model]}</b> · ${variantsInfo[x.model]}</p>`).join('');
 $('diagrams').innerHTML=diagram(0,'1. Порог · shared','Один порог A у всех участников уровня, величина скачка в каждом узле своя.')+
    diagram(1,'2. Пара · common','Все разделяемые узлы переходят к одной паре P, если она выгоднее A.')+
    diagram(2,'3. Выбор · selective','Пара P применяется только в части узлов. Остальные могут сохранить A.')+
    diagram(3,'4. Корень · scout','Дополнительно можно взять XOR двух порогов C и D из других полей.');
 $('contrast').innerHTML=required.map(r=>{
   const cells=core.map(m=>{
     const s=overall[r][m];
     return `<tr><td>${labels[m]}</td><td>${num(s.frac,4)}</td><td>${num(s.fixed10,4)}</td><td>${num(s.free10,4)}</td></tr>`;
   }).join('');
   return tag(r)+`<div class="scroll"><table class="contrast"><thead><tr><th>Метод</th>
    <th>Поля для 90 % ↓</th><th>Тройка с фиксацией ↑</th><th>Тройка свободно ↑</th></tr></thead>
    <tbody>${cells}</tbody></table></div>`;
 }).join('');
}
const run=(t,m,i)=>panel[t].models[m][i];
const score=(r,rule,key=metric)=>r.pools[rule][key];
const value=(t,m,rule,key=metric)=>mean(reps.map(i=>score(run(t,m,i),rule,key)));
function comparison(m){
 const samples=tasks.map(t=>{
   const x=value(t,'shared',left), y=value(t,m,right);
   return {t,x,y,d:x-y};
 });
 const ds=samples.map(s=>s.d),avg=mean(ds);
 const w=ds.filter(d=>d*sign < -eps).length,l=ds.filter(d=>d*sign>eps).length;
 return {samples,avg,w,l};
}
function policyTable(){
 const titles=rules.map(r=>`<th>${names[r]}</th>`).join('');
 const cells=core.map(m=>{
   const counts=Array(6).fill(0);
   for(const t of tasks)for(const i of reps)counts[run(t,m,i).best]++;
   const values=rules.map(r=>`<td>${fmt(mean(tasks.map(t=>value(t,m,r))))}</td>`).join('');
   return `<tr><td>${labels[m]}</td>${values}<td>${counts.join(' / ')}</td></tr>`;
 }).join('');
 $('byrule').innerHTML=`<p>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</p>
 <div class="scroll"><table class="fields"><thead><tr><th>Метод</th>${titles}<th>Выбор 1 / 2 / 3 / 4 / 5 / 6</th></tr></thead><tbody>${cells}</tbody></table></div>
 <p class="small">Режим «Шесть» использует минимум валидационной потери среди всех настроек.
 Последний столбец показывает, сколько раз каждая настройка победила в режиме «Шесть». Всего ${n*reps.length} решений на метод, в том числе повторные разрезы одних источников.</p>`;
}
function update(){
 left=$('left').value;right=$('right').value;metric=$('metric').value;
 reps=$('rep').value==='all'?all:[Number($('rep').value)];
 sign=['auc','fixed10','free10'].includes(metric)?-1:1;
 const extra=({trees:'Сравниваем размер сохранённого леса.',cpu:'Время процессора показано в секундах.',frac:'Средняя доля полей для 90 % абсолютных вкладов.',
    fixed10:'Доля устойчивых троек при сохранении базового логита.',free10:'Доля устойчивых троек без сохранения базового логита.'})[metric]||'';
 $('direction').textContent=`Δ = SharedBoost − соперник. Лучше для SharedBoost, когда Δ ${sign===1?'ниже':'выше'} нуля. ${extra}`;
 $('ruleinfo').innerHTML=ablating?`<b>shared − ${labels[rival]}</b> · ${variantsInfo[rival]} Обе стороны используют первую траекторию.`:
   left===right?`<b>Обе стороны</b> · ${policyText[left]}.`:
   `<b>SharedBoost</b> · ${policyText[left]}.<br><b>Соперник</b> · ${policyText[right]}. Правила разные, сравнение описательное.`;
 for(const [id,key] of Object.entries(presets))
   $(id).setAttribute('aria-pressed',String(ablating?id==='controls':id!=='controls'&&left===right&&key===left));
 const choices=methods.filter(m=>m!=='shared'&&core.includes(m)!==ablating);
 $('methods').className=ablating?'methods variantList':'methods';
 $('methods').innerHTML=choices.map(m=>{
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
 $('chartinfo').innerHTML=`<b>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</b><br>
 SharedBoost (${names[left]}) ${num(a)} − ${labels[rival]} (${names[right]}) ${num(b)}<br>
 Средняя Δ <b class="${direction(avg)}">${sig(avg)}</b>, медиана ${sig(med)}.${loo}${pair}`;
 $('chart').innerHTML=rows.map(({t,d})=>{
   const c=direction(d), width=50*Math.abs(d)/max;
   const bar=c==='muted'?'':`<i class="${c==='good'?'win':'lose'}" style="${c==='good'?'right':'left'}:50%;width:${width}%"></i>`;
   return `<button data-id="${t}" aria-pressed="${t===task}" title="${descriptions[t]||t}"><span>${t}</span>
     <span class="track">${bar}</span><b class="${c}">${sig(d)}</b></button>`;
 }).join('');
 details();
}

function fmt(x,kind=metric){
 return kind==='trees'?num(x,Number.isInteger(x)?0:2):num(x);
}
function details(){
 const item=panel[task], name=labels[rival], selected=rows.find(v=>v.t===task);
 const metricLabel=$('metric').selectedOptions[0].textContent;
 function pairRow(label,x,y,focus){
   return `<tr class="${focus?'focus':''}"><td>${label}</td><td>${fmt(x)}</td><td>${fmt(y)}</td>
   <td class="${cls(sign*(x-y))}"><b>${sig(x-y)}</b></td></tr>`;
 }
 const splits=all.map(i=>pairRow('Разрез '+i,score(run(task,'shared',i),left),score(run(task,rival,i),right),reps.length===1 && reps.includes(i))).join('');
 const avg=pairRow('Среднее',mean(all.map(i=>score(run(task,'shared',i),left))),mean(all.map(i=>score(run(task,rival,i),right))),reps.length===3);
 const sets=item.n.map((s,i)=>`<tr><td>${i}</td>${s.map(v=>`<td>${v.toLocaleString('ru-RU')}</td>`).join('')}</tr>`).join('');
 const metrics=[...$('metric').options].map(option=>{
   const key=option.value,a=value(task,'shared',left,key),b=value(task,rival,right,key);
   const higher=['auc','fixed10','free10'].includes(key);
   return `<tr class="${key===metric?'focus':''}"><td>${option.textContent}</td><td>${fmt(a,key)}</td><td>${fmt(b,key)}</td>
    <td class="${cls((higher?-1:1)*(a-b))}">${sig(a-b)}</td></tr>`;
 }).join('');
 const choices=ablating?'':`<h3>Выбор по валидации</h3>
 <p class="small">Номер победителя среди всех шести настроек независимо от выбранного режима вверху. Темпы по порядку — 0,05, 0,09, 0,12, 0,07, 0,07 и 0,10.</p>
 <table><thead><tr><th>Разрез</th><th>0</th><th>1</th><th>2</th></tr></thead><tbody>
 ${['shared',rival].map(m=>`<tr><td>${labels[m]}</td>${all.map(i=>`<td><span class="pick">${run(task,m,i).best+1}</span></td>`).join('')}</tr>`).join('')}</tbody></table>`;
 const allRules=rules.map(r=>`<tr><td>${names[r]}</td>${core.map(m=>`<td>${fmt(value(task,m,r))}</td>`).join('')}</tr>`).join('');
 $('detail').innerHTML=`<div class="row"><span class="tag">${task}</span><a class="back small" href="#sources">К списку ↑</a></div>
 <h2>${descriptions[task]||task}</h2><p class="small">Исходных полей — ${item.fields}, числовых столбцов — ${item.width}.</p>
 <h3>${metricLabel} · <span class="${cls(sign*selected.d)}">Δ ${sig(selected.d)}</span></h3>
 <p class="small">SharedBoost (${names[left]}) − ${name} (${names[right]})</p>
 <div class="scroll"><table><thead><tr><th>Выборка</th><th>shared</th><th>${name}</th><th>Δ</th></tr></thead>
 <tbody>${splits}${avg}</tbody></table></div>
 <h3>Все показатели</h3><p class="small">${$('rep').selectedOptions[0].textContent} · Стрелка указывает желаемое направление.</p>
 <div class="scroll"><table><thead><tr><th>Метрика</th><th>shared</th><th>${name}</th><th>Δ</th></tr></thead><tbody>${metrics}</tbody></table></div>
 ${choices}
 <details><summary>Размеры выборок</summary>
 <div class="scroll"><table><thead><tr><th>№</th><th>Обучение</th><th>Валидация</th><th>Тест</th></tr></thead><tbody>${sets}</tbody></table></div></details>
 <details><summary>Все правила и библиотеки для ${task}</summary><p class="small">${metricLabel} · ${$('rep').selectedOptions[0].textContent}</p><div class="scroll">
 <table><thead><tr><th>Правило</th>${core.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead><tbody>${allRules}</tbody></table></div></details>`;
}
const presets={libs:'first',matched:'cpu',three:'three',full:'full',controls:'first'};
function preset(mode){
 ablating=mode==='controls';
 if(core.includes(rival)===ablating)rival=ablating?'common':'catboost';
 for(const id of ['left','right']){
   $(id).disabled=ablating;
   const opts=ablating?policies[rival]:rules;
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
