"""Offline review of source-level comparisons in study 251."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.corner251 import ledger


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
                for rule, pool in run["pools"].items():
                    require(set(pool) == {*METRICS, "slot", "weights"} and
                            all(ledger.finite(pool[k]) and pool[k] >= 0 for k in METRICS) and
                            type(pool["trees"]) is int and pool["trees"] >= 1 and
                            max(pool[k] for k in ("auc", "brier", "frac", "fixed10", "free10")) <= 1 + EPS,
                            "Metrics")
                    w = pool["weights"]
                    slot = pool["slot"]
                    require(type(w) is list and 1 <= len(w) <= ledger.slots(model) and
                            all(ledger.finite(v) and 0 <= v <= 1 for v in w) and abs(sum(w)-1.) <= 1.e-10
                            and ledger.integer(slot, 1, len(w)) and slot == 1 + w.index(max(w)), "Mixture")
                    expected = dict(first=1, three=3, threevote=3, fourth=4, full=6, fullvote=6, avgfull=6)
                    require(len(w) == expected[rule] if rule in expected else len(w) >= ledger.FLOOR,
                            "Candidate count")
                if model in ledger.CORE:
                    lengths = {r: len(pool["weights"]) for r, pool in run["pools"].items()}
                    require(lengths["vote"] == lengths["matched"] == lengths["mean"] == lengths["boot"]
                            <= lengths["best"], "Budget prefix")


def _aggregate(data):
    """Average three splits before giving each source the same weight."""
    return {(model, rule): {
        task: {key: mean(r["pools"][rule][key] for r in item["models"][model])
               for key in METRICS}
        for task, item in data.items()}
        for model in ledger.MODES for rule in ledger.policies(model)}


def _comparison(agg, left, rival, right):
    ours, other = agg["corner", left], agg[rival, right]
    diff = [x["loss"] - other[task]["loss"] for task, x in ours.items()]
    wins = sum(d < -EPS for d in diff)
    losses = sum(d > EPS for d in diff)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)
    return dict(left=left, model=rival, right=right, delta=mean(diff), wins=wins,
                ties=len(diff)-n, losses=losses, p=p, median=median(diff))


def _holm(rows, key):
    bound = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        bound = max(bound, min(1., row["p"] * (len(rows)-i)))
        row[key] = bound


def render(data=None):
    if data is None:
        from research.corner251.tables import interactive
        data = interactive()
    _validate(data)
    agg = _aggregate(data)
    overall = {r: {m: {key: mean(row[key] for row in agg[m, r].values()) for key in METRICS}
                   for m in ledger.MODES if r in ledger.policies(m)} for r in ledger.RULES}
    families, gates = {}, {}
    for family, left, right in (("first", "first", "first"), ("vote", "vote", "vote"),
                                ("direct", "vote", "best")):
        rows = [_comparison(agg, left, m, right) for m in ledger.LIBS]
        _holm(rows, "holm")
        families[family] = rows
        ours = overall[left]["corner"]
        rivals = [overall[right][m] for m in ledger.LIBS]
        gates[family] = dict(
            descriptive=all(x["delta"] < 0 and 2*x["wins"] > len(data) for x in rows),
            adjusted=all(x["holm"] <= .05 for x in rows),
            concentration=all(ours["frac"] <= x["frac"] for x in rivals),
            stability=all(ours["fixed10"] >= x["fixed10"] for x in rivals))
    _holm([row for rows in families.values() for row in rows], "holm9")
    payload = dict(panel=data, methods=ledger.MODES, core=ledger.CORE, rules=ledger.RULES,
                   policies={m: ledger.policies(m) for m in ledger.MODES},
                   families=families, overall=overall, gates=gates, eps=EPS)
    packed = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", packed.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>CornerBoost и CornerVote · Проверка 251</title>
<style>
:root{--ink:#182d39;--soft:#4d6574;--rule:#d6e0e3;--green:#00695e;--red:#a83927;--wash:#edf4f3;--blue:#245ba1}
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}button,select{font:inherit;color:inherit;background:white;cursor:pointer;border:1px solid #becdd3;border-radius:8px;padding:8px 11px}button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #df922d;outline-offset:3px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-.043em;font-weight:680;max-width:900px;margin:12px 0}
h2{font-size:25px;line-height:1.23;letter-spacing:-.025em}h3{font-size:18px}strong,b{font-weight:650}p{max-width:900px}
.wrap{width:min(1200px,93%);margin:auto}header{background:linear-gradient(116deg,#102837 20%,#174b54 80%,#206862);color:#fff;padding:19px 0 53px}header p{color:#d7e5ed;font-size:16px}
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
.controls{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:16px 0 9px}label{font-size:13px;color:var(--soft)}
select{display:block;width:100%;margin-top:4px;color:var(--ink);font-size:14px;min-height:39px}
.quick button[aria-pressed=true]{background:#244657;color:white;border-color:#244657}.quick{display:flex;gap:7px;flex-wrap:wrap}.quick button{font-size:13px;padding:6px 9px}
.two{display:grid;grid-template-columns:1fr 1.08fr;gap:16px;align-items:start}.two>*{min-width:0}
.chart{margin:12px 0 3px}.chart button,.key{display:grid;grid-template-columns:95px minmax(0,1fr) 83px;gap:6px;align-items:center;width:100%;padding:6px 8px;line-height:1.4;border-radius:6px;border:1px solid transparent;text-align:left;font-size:13px}
.chart button:hover{background:#f0f5f7}.chart button[aria-pressed=true]{background:#e8f0f7;border-color:#cddde9}.chart button span:first-child{overflow:hidden;text-overflow:ellipsis}.chart b,.key span:last-child{text-align:right}
.key{color:var(--soft);font-size:12px;padding-bottom:3px;margin-top:11px}.track{height:13px;position:relative;background:linear-gradient(to right,transparent 49.65%,#9fb1bf 49.65%,#9fb1bf 50.35%,transparent 50.35%)}
.track i{position:absolute;height:9px;top:2px;border-radius:2px}.key div{display:flex;justify-content:space-between}
.detail{scroll-margin-top:10px}.detail h2{overflow-wrap:anywhere}.detail table{font-size:13px}.detail td,.detail th{padding:7px 4px}.detail table td:first-child{padding-left:0}
.focus{background:#f0f6f7}.detail h3{margin:17px 0 6px}.back{display:none}.muted{color:var(--soft)}
ul{padding-left:20px;margin-bottom:0}li{margin:5px 0}
@media(min-width:1000px) and (min-height:910px){.detail{position:sticky;top:10px}}
@media(max-width:930px){.two{grid-template-columns:1fr}.back{display:inline}.controls{grid-template-columns:1fr 1fr}.chart{margin-top:3px}.chart button{min-height:38px}}
@media(max-width:660px){body{font-size:14px}.paper{padding:15px;border-radius:12px}nav a{margin:0 14px 0 0}.controls{gap:9px}.controls label{min-width:0}
select{padding:7px 6px;font-size:13px}.stat td,.stat th{font-size:12px;padding:7px 3px}.stat .hide{display:none}.stat td:first-child{white-space:normal}.band{min-width:52px}
h2{font-size:21px}.key,.chart button{grid-template-columns:80px minmax(0,1fr) 79px;gap:4px;padding:6px 3px;font-size:12px}.key{font-size:11px}.detail td,.detail th{padding:7px 3px;font-size:12px}.detail small{font-size:12px}.two{gap:12px}.row{gap:7px}.detail td:first-child{white-space:normal}}


#chartinfo{line-height:1.75}.fields td,.fields th{font-size:13px}.fields td:first-child{min-width:76px}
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
@media(max-width:390px){.key div{font-size:10px}}
button:disabled,select:disabled{opacity:.64;cursor:default}
.paper,.two>*{min-width:0}

.scroll{max-width:100%}
label{min-width:0}select{font-weight:550}
#summary .summary b{margin:4px 0}
a.run{display:inline-block;text-decoration:none;padding:5px 9px;border-radius:6px;border:1px solid #ccdcdf;color:#1c555c;font-size:13px;font-weight:600;background:white}
a.run:hover{background:#e2f5ef}.stat .run{padding:3px 7px}.stat td:first-child{width:125px}
.rows .small{max-width:90ch}
.stack{display:flex;height:23px;border-radius:5px;overflow:hidden;font-size:11px;color:white;font-weight:600}
.stack span{display:grid;align-content:center;justify-content:center;overflow:hidden;white-space:nowrap;min-width:0}
.mix{margin:10px 0 15px}.mix .row{margin-bottom:5px;gap:4px}.dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px}
.inline{display:flex;flex-wrap:wrap;gap:4px 10px;margin:6px 0 0}.inline small{color:#243d4a}
.demo{display:grid;grid-template-columns:minmax(0,.96fr) minmax(0,1.04fr);gap:22px;margin-top:16px;align-items:start}
.sim{background:#f5f8fa;border:1px solid var(--rule);padding:16px;border-radius:12px}
.sim input{accent-color:#007f74;width:100%;margin:12px 0 7px}.sim .row{gap:4px}.sim select{background:white}
.sim p{margin:8px 0}.sim strong{color:var(--blue)}.sim .strip{margin:10px 0;position:relative}
.cursor{position:absolute;height:34px;top:-5px;border-right:2px solid #143442;box-shadow:-1px 0 0 #fff;pointer-events:none}
#formula{padding:11px 15px;background:#edf5f4;border-radius:9px;margin:12px 0;color:#163835}
#panelNote{margin-top:14px}.summary .pass{border-left:4px solid #078477}
.summary .fail{border-left:4px solid #bc543e}.summary h3{margin:0 0 9px}
#profiles table{table-layout:auto}.band{max-width:155px}
#comparison{display:flex;gap:10px 23px;flex-wrap:wrap;margin:15px 0 9px}
#comparison b{display:block;font-size:23px;line-height:1.28}
.quick{margin-top:8px}.quick button{min-height:35px}
.coef{margin:12px 0;border-top:1px solid var(--rule);padding-top:10px}
td .stack{max-width:200px;margin-left:auto;min-width:100px;height:18px}
@media(max-width:930px){.demo{grid-template-columns:minmax(0,1fr)}.controls{grid-template-columns:1fr 1fr}}
@media(max-width:660px){.sim{padding:11px}#comparison b{font-size:18px}.stat .run{font-size:12px;padding:3px 4px}.stat th{font-size:11px}.stat td:first-child{width:auto}.stat td{padding:9px 3px}.rows h3{font-size:16px}.rows{margin:14px 0 0;padding-top:12px}.summary h3{font-size:15px;margin-bottom:4px}#summary .summary b{margin:0}.hero-text{font-size:15px}.quick button{font-size:12px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="logo"><svg viewBox="0 0 30 30" aria-hidden="true"><path d="M5 25V5M5 10H17V4M17 10v7h9M5 20h7v5" fill="none" stroke="#90e5d2" stroke-width="3"/></svg><b>BoostPaths</b> / 251</div>
<div><a href="#primary">Итог</a><a href="#mechanism">Вес модели</a><a href="#explore">Разбор</a><a href="#limits">Методика</a></div></nav>
<span class="tag" id="stamp"></span>
<h1>Одна модель или смесь?</h1>
<p>Сравниваем CornerBoost с CatBoost, LightGBM и XGBoost. Проверяем одну настройку, усреднение по валидации и обычный выбор лучшей модели при общем лимите CPU.</p>
</div></header>
<main class="wrap">
<noscript>Включите JavaScript для просмотра локальных таблиц. Подключение к сети не требуется.</noscript>
<section class="paper" id="primary">
<div class="row"><h2>Три обязательные проверки</h2><span class="tag">Основной итог</span></div>
<div id="summary"></div>
<p class="panelNote" id="panelNote">Δ Log Loss = наш метод − библиотека. Отрицательная разность лучше для нашего метода. Сначала берём среднее трёх разрезов с одним и тем же тестом, затем даём каждому источнику один голос. В / Н / П — победы, ничьи и поражения. Нажмите на имя соперника для подробного сравнения.</p>
<div id="families"></div>
<details><summary>Как засчитывается результат</summary>
<p>В каждом из девяти сравнений требуются отрицательная средняя Δ и победы более чем на половине всех источников. Двусторонний точный знаковый тест исключает ничьи. Для положительного вывода нужны все p ≤ 0,05 после поправки Холма внутри каждой тройки. Общая поправка на девять приведена дополнительно.</p>
<p>Два критерия объяснений описательные. В среднем для покрытия 90 % абсолютной массы вкладов доля полей должна быть не выше, а доля устойчивых троек при переносе до 10 % массы с фиксацией среднего опорного логита — не ниже, чем у соперника. Свободный перенос рассматриваем отдельно.</p>
</details>
<details><summary>Средние потери, AUC, Brier и расходы</summary>
<p>Фактическое время в секундах и число деревьев итоговой модели усреднены по тем же источникам.</p>
<div id="quality"></div></details>
<details><summary>Размер объяснений и устойчивость троек</summary>
<p>Стрелка показывает желаемое направление. Доли от 0 до 1. В режиме «Фиксация» сохраняется средний опорный логит.</p>
<div id="contrast"></div></details>
</section>
<section class="paper" id="mechanism">
<div class="row"><h2>Как CornerVote распределяет вес</h2><span class="tag">Механизм</span></div>
<div class="demo"><div>
<h3>Чья потеря ниже?</h3>
<p>Для каждой строки валидации временно увеличим её вес, равномерно забрав столько же у всех строк её класса, включая саму выбранную строку. Суммарный вес каждого класса сохраняется. Длину траекторий фиксируем заранее.</p>
<div id="formula">При изменении доли переноса меняется взвешенная Log Loss каждой настройки. Вместе с ней может смениться победитель. Доля отрезка, где побеждает настройка, даёт её вес для этой строки. Среднее по всем строкам даёт веса для смешивания логитов.</div>
<p>В примере шесть условных строк, по три в каждом классе, и три настройки. Ползунок меняет только победителя в одной точке. Итоговые веса используют весь отрезок для каждой строки.</p>
<details><summary>Формула и контроль boot</summary>
<p>При N строках и размере класса n максимальный перенос T = min(n, √(3Nn / (n + 1))). Выбранная строка получает добавку uT, из каждой строки класса вычитается uT/n. Доля u равномерна на отрезке от 0 до 1. Потери меняются линейно. При полном совпадении прямых побеждает более ранняя конфигурация.</p>
<p>Контроль boot использует 512 случайных наборов весов Дирихле внутри классов. Средние и ковариации весов наблюдений те же, но вероятности победы конфигураций могут отличаться.</p></details>
</div>
<div class="sim"><div class="row"><h3>Разбор одной строки</h3><span class="tag">Иллюстрация</span></div>
<label>Строка для перераспределения<select id="observation"></select></label>
<div class="strip" id="intervals"></div>
<label for="mass">Доля переноса u · <b id="massValue"></b></label>
<input id="mass" type="range" min="0" max="1000" value="640">
<div id="example" aria-live="polite"></div></div></div>
<div class="rows"><div class="row"><h3>Реальные веса на панели</h3><span class="tag">vote</span></div>
<p class="small">Средние доли шести настроек по всем разрезам и источникам. Недоступные настройки получают ноль. Номер означает место в сетке своего метода. В соседних столбцах показаны среднее число рассмотренных настроек и доля случаев, когда положительный вес получили несколько моделей.</p>
<div id="profiles"></div>
<details><summary>Что меняется при выборе на том же наборе попыток</summary>
<p>Средняя Δ Log Loss для vote относительно других правил того же метода. Отрицательная разность в пользу vote. Это описание механизма, отдельные сравнения здесь не заменяют основные проверки.</p>
<div id="selection"></div></details></div>
</section>
<section class="paper" id="explore">
<div class="row"><h2>Сравнить любую пару</h2><div class="quick">
<button id="first">Одна</button><button id="vote">Оба vote</button><button id="direct">vote − best</button><button id="bootstrap">vote − boot</button><button id="geometry">Углы и оси</button><button id="sampling">Подвыборка</button>
</div></div>
<div class="controls">
<label>Метод слева<select id="method"></select></label>
<label>Метод справа<select id="rival"></select></label>
<label>Метрика<select id="metric">
<option value="loss">Log Loss ↓</option><option value="auc">AUC ↑</option><option value="brier">Brier ↓</option>
<option value="cpu">CPU, секунды ↓</option><option value="trees">Число деревьев ↓</option>
<option value="frac">Поля для 90 % ↓</option><option value="fixed10">Тройка, фиксация ↑</option><option value="free10">Тройка, свободно ↑</option></select></label>
<label>Правило слева<select id="left"></select></label><label>Правило соперника<select id="right"></select></label>
<label>Разрезы<select id="rep"><option value="all">Среднее трёх</option><option value="0">Разрез 0</option><option value="1">Разрез 1</option><option value="2">Разрез 2</option></select></label></div>

<p class="small" id="direction"></p>
<div id="comparison" aria-live="polite"></div>
<div id="ruleinfo" class="note"></div>
<details><summary>Все правила и средние по панели</summary><div id="byrule"></div></details>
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

<section class="paper" id="limits"><h2>Методика и ограничения</h2>
<ul>
<li>В первой настройке CornerBoost ищет общую для уровня ось. Парное условие может отделить одну из четырёх комбинаций двух порогов за дополнительный штраф. В каждом узле можно остановиться. Выбор этого варианта основан на предыдущей серии и зафиксирован до текущей проверки.</li>
<li>До шести настроек на каждый бустинг. В каждой до 1 536 шагов и остановка после 50 шагов без строгого улучшения. Берём первый минимум по валидации, без объединения обучения с валидацией. Библиотеки получают те же числовые матрицы. Встроенная обработка категорий здесь не сравнивается.</li>
<li>Общий лимит поиска на разрезе равен максимальной стоимости первых двух попыток с интегрированием среди четырёх методов. Каждый получает столько полных попыток подряд, сколько укладывается в этот лимит. Обычный выбор best не тратит время на расчёт весов, поэтому может получить больше попыток. Для каждого числа попыток берём максимум двух замеров суммарного времени CPU на одном потоке.</li>
<li>Бюджет применяется ретроспективно. Все шесть траекторий построены до расчёта лимита. Затраты на тест, вклады и подготовку данных исключены. Для vote, threevote и fullvote в расход входит интегрирование после каждой попытки. Варианты mean и avgfull учитывают обучение всех разрешённых попыток, fourth — только четвёртой. Диагностический boot использует список попыток vote и дополнительно учитывает полное время бутстрэпа по всем шести попыткам, поэтому его расход может превысить лимит. Время подбора и число сохранённых деревьев не измеряют скорость применения модели.</li>
<li>Объяснения измерены на 32 объектах теста каждой задачи с четырьмя основными опорами и четырьмя резервными. Считаем тройку устойчивой, если при любом допустимом переносе до 10 % массы сохраняются состав и знаки трёх ведущих полей с отрывом более 10⁻¹⁰. Порядок внутри тройки может меняться. Вес каждой опоры ограничен четвертью. При фиксации среднего опорного логита набор допустимых переносов зависит от модели. Эти показатели не измеряют понятность человеку.</li>
<li>Ничья при |Δ| ≤ 10⁻¹². Знаковый тест предполагает независимые равновероятные знаки под нулём и не проверяет размер средней разности. Источники не отобраны случайно, могут иметь общие условия наблюдения и разные определения целевого события. В последовательных задачах для текущей строки доступны предыдущие наблюдения. При смене метрики или разреза обновляется только описательный разбор.</li>
</ul></section>
<div class="row small"><span>BoostPaths · 251 · Локальные агрегаты без исходных записей</span><a href="#primary">К главному итогу ↑</a></div>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {panel,methods,core,policies,rules,families,overall,gates,eps}=JSON.parse($('payload').textContent);
const tasks=Object.keys(panel).sort(), all=[0,1,2], n=tasks.length;
const labels={corner:'CornerBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',
 common:'common',shared:'shared',old:'old',dry:'dry',legacy:'legacy'};
const names={first:'Одна',vote:'vote',best:'best',matched:'matched',mean:'mean',
 three:'Три · выбор',full:'Шесть · выбор',threevote:'Три · vote',fullvote:'Шесть · vote',
 fourth:'Четвёртая',avgfull:'Шесть · среднее',boot:'boot'};
const policyText={
 first:'первый вариант с выбором длины по валидации',
 vote:'усреднение логитов по отрезкам победы в общем лимите CPU',
 best:'минимум валидационной потери в лимите CPU без затрат на интегрирование',
 matched:'один победитель из тех же попыток, что в vote',
 mean:'равные веса логитов тех же попыток, что в vote',
 three:'минимум валидационной потери по трём настройкам',full:'минимум валидационной потери по шести настройкам',
 threevote:'усреднение по отрезкам победы среди трёх настроек',fullvote:'усреднение по отрезкам победы среди шести настроек',
 fourth:'только четвёртая конфигурация',avgfull:'равные веса логитов шести моделей',
 boot:'бутстрэп внутри классов по тем же попыткам, что в vote'
};
const controls={
 common:'общая ось, углы и XOR', shared:'только общая ось',
 old:'прежняя реализация углов для проверки тождества',
 dry:'четвёртая настройка CornerBoost без подвыборки',
 legacy:'прежняя четвёртая настройка глубины 4'
};
const descriptions={
 ramen5:'Высшая оценка лапши',escwin:'Победа в финале Евровидения',kart30:'Новый рекорд за 30 дней',
 milkfall:'Снижение выпуска молока',brewfall:'Снижение отпуска пива',macprice:'Рост цены в местной валюте',
 novasea:'Потепление прибрежной воды за неделю',clemfrost:'Температура воздуха до 0 °C и ниже',
 vicload:'Спрос на электричество выше прошлой недели',stockfall:'Снижение объёма убоя за год',
 calls5:'Больше звонков, чем в среднем за предыдущие 15 минут',
 moving:'Движение робота',calevent:'Мероприятие в здании',tagmotion:'Ходьба или сидение',
 kitchen:'Нагрузка на кухонный счётчик',cycling:'Занятие на велотренажёре',
 zonedemand:'Рост нагрузки за час',oiltemp:'Рост температуры масла',
 nyctoll:'Дорожный сбор за поездку',bothscore:'Обе команды забили',
 we90:'Оценка вина от 90 баллов',tvtype:'Сериал в каталоге Netflix',craftipa:'Стиль IPA',
 coursefee:'Платный курс',kcellar:'Подвал в доме',breadcup:'Кофе в чеке с другими товарами',
 casual:'Повседневное назначение товара',manualuk:'Механическая коробка передач',
 seatac:'Осадки в следующие сутки',pjpeak:'Рост максимума нагрузки',indair:'Качество воздуха на следующий день'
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
const palette=['#00766d','#295597','#9c4920','#744693','#31575c','#ae2f58'];
const pct=x=>x>0&&x<.0005?'&lt;0,1 %':num(x*100,1)+' %';
function mixbar(weights,print=true){
 return `<div class="stack">${weights.map((w,i)=>w<=0?'':`<span style="width:${100*w}%;background:${palette[i]}"
 title="Настройка ${i+1} · ${pct(w)}">${print&&w>.12?'№ '+(i+1):''}</span>`).join('')}</div>`;
}
function legend(weights){
 return '<div class="inline">'+weights.map((w,i)=>`<small><i class="dot" style="background:${palette[i]}"></i>№ ${i+1} · ${pct(w)}</small>`).join('')+'</div>';
}
const familyIds=['first','vote','direct'];
const titles={first:'Одна настройка',vote:'Общее правило vote',direct:'vote против best'};
const subtitles={
 first:'CornerBoost и каждая библиотека используют свою первую настройку. Длина выбрана по валидации.',
 vote:'Обе стороны усредняют логиты по одному правилу vote. Лимит CPU общий, расходы могут различаться.',
 direct:'CornerVote против лучшей настройки библиотеки по валидации. При том же лимите у best нет платы за интегрирование.'
};
const checks=[
 ['descriptive','Средняя Δ и победы'],['adjusted','Все p Холма ≤ 0,05'],
 ['concentration','Доля полей'],['stability','Устойчивость']
];
function flags(id){
 return '<div class="gates">'+checks.map(([key,label])=>
   `<span class="${gates[id][key]?'good':'bad'}">${label} · ${gates[id][key]?'да':'нет'}</span>`).join('')+'</div>';
}
function headline(){
 $('stamp').textContent=`Проверка 251   ·   Источников — ${n}   ·   Разрезов на каждый — 3`;
 const allPassed=familyIds.every(id=>Object.values(gates[id]).every(Boolean));
 const cards=familyIds.map(id=>{
   const pass=Object.values(gates[id]).every(Boolean);
   const count=families[id].filter(r=>r.delta<0 && r.wins>n/2 && r.holm<=.05).length;
   return `<div class="${pass?'pass':'fail'}"><h3>${titles[id]}</h3>
   <b class="${pass?'good':'bad'}">${pass?'Все критерии выполнены':'Часть условий не выполнена'}</b>
   <small>Качество с поправкой · ${count} из 3</small></div>`;
 }).join('');
 $('summary').innerHTML=`<div class="summary">${cards}</div><p class="hero-text">${allPassed?
   'На этой панели все девять сравнений удовлетворяют требованиям качества и объяснений.':
   'Совместное преимущество по качеству и свойствам объяснений на этой панели не подтверждено.'}</p>`;
 $('families').innerHTML=familyIds.map((id,i)=>{
   const rows=families[id].map(r=>`<tr>
    <td><a class="run" href="#explore" data-family="${id}" data-model="${r.model}">${labels[r.model]} ↘</a></td>
    <td class="${cls(r.delta)}"><b>${sig(r.delta)}</b></td><td class="hide">${sig(r.median)}</td>
    <td class="hide"><div class="band"><div class="win" style="width:${100*r.wins/n}%"></div><div style="width:${100*r.ties/n}%"></div><div class="lose" style="width:${100*r.losses/n}%"></div></div></td>
    <td><span class="good">${r.wins}</span> / ${r.ties} / <span class="bad">${r.losses}</span></td>
    <td class="hide">${pval(r.p)}</td><td>${pval(r.holm)}</td><td>${pval(r.holm9)}</td></tr>`).join('');
   return `<div class="rows"><div class="row"><h3>${i+1}. ${titles[id]}</h3><span class="tag">${id}</span></div>
    <p class="small">${subtitles[id]}</p>
    <div class="scroll"><table class="stat"><thead><tr><th>Соперник</th><th>Средняя Δ</th><th class="hide">Медиана</th>
    <th class="hide">Доли исходов</th><th>В / Н / П</th><th class="hide">p</th><th>Холм 3</th><th>Холм 9</th></tr></thead>
    <tbody>${rows}</tbody></table></div>${flags(id)}</div>`;
 }).join('');
 const rows=[['first','corner'],['vote','corner'],...core.slice(1).flatMap(m=>['first','vote','best'].map(r=>[r,m]))];
 function report(keys,head){
   const cells=rows.map(([r,m])=>`<tr><td>${labels[m]} · ${r}</td>${keys.map(k=>
     `<td>${num(overall[r][m][k],k==='trees'?2:5)}</td>`).join('')}</tr>`).join('');
   return `<div class="scroll"><table class="fields"><thead><tr><th>Метод · правило</th>${head.map(k=>`<th>${k}</th>`).join('')}</tr></thead>
    <tbody>${cells}</tbody></table></div>`;
 }
 $('quality').innerHTML=report(['loss','auc','brier','cpu','trees'],['Log Loss ↓','AUC ↑','Brier ↓','CPU, с ↓','Деревья']);
 $('contrast').innerHTML=report(['frac','fixed10','free10'],['Поля для 90 % ↓','Фиксация ↑','Свободно ↑']);
}
function weightsPanel(){
 $('profiles').innerHTML='<div class="scroll"><table class="fields"><thead><tr><th>Метод</th><th>Средний вес</th><th>Попыток</th><th>Смесей</th></tr></thead><tbody>'+
  core.map(m=>{
    const ww=tasks.flatMap(t=>panel[t].models[m].map(run=>run.pools.vote.weights));
    const avg=Array.from({length:6},(_,k)=>mean(ww.map(w=>w[k]||0)));
    const soft=ww.filter(w=>w.filter(x=>x>0).length>1).length;
    return `<tr><td>${labels[m]}</td><td>${mixbar(avg,false)}</td><td>${num(mean(ww.map(w=>w.length)),2)}</td><td>${pct(soft/ww.length)}</td></tr>
      <tr><td colspan="4">${legend(avg)}</td></tr>`;
  }).join('')+'</tbody></table></div>';
 $('selection').innerHTML='<div class="scroll"><table><thead><tr><th>Метод</th><th>Один · matched</th><th>Среднее · mean</th><th>Бутстрэп · boot</th></tr></thead><tbody>'+
   core.map(m=>`<tr><td>${labels[m]}</td>${['matched','mean','boot'].map(r=>{
     const x=overall.vote[m].loss-overall[r][m].loss;
     return `<td class="${cls(x)}">${sig(x)}</td>`;
   }).join('')}</tr>`).join('')+'</tbody></table></div>';
}
// Six synthetic observations and three candidates. The first three rows have label zero.
const toy=[[.7,.35,.15],[.1,.45,.8],[.2,.4,.65],[.6,.2,.3],[.2,.3,.2],[.1,.25,.3]];
function envelope(i){
 const g=toy.slice(i<3?0:3,i<3?3:6), T=Math.min(g.length,Math.sqrt(3*toy.length*g.length/(g.length+1)));
 const lines=toy[i].map((loss,k)=>[mean(toy.map(r=>r[k])),(loss-mean(g.map(r=>r[k])))*T/toy.length]);
 const at=u=>lines.map(([a,b])=>a+u*b);
 const selected=u=>{const values=at(u);return values.indexOf(Math.min(...values))};
 const cuts=[0,1];
 lines.forEach(([a,b],k)=>lines.slice(0,k).forEach(([c,d])=>{
   const t=(c-a)/(b-d);
   if(t>0&&t<1)cuts.push(t);
 }));
 cuts.sort((a,b)=>a-b);
 const weights=[0,0,0],parts=[];
 for(let j=1;j<cuts.length;j++){
   const from=cuts[j-1],to=cuts[j],k=selected((from+to)/2);
   if(to<=from)continue;
   weights[k]+=to-from;
   if(parts.length&&parts.at(-1).k===k)parts.at(-1).to=to;
   else parts.push({k,from,to});
 }
 return {weights,parts,at,selected};
}
const envelopes=toy.map((_,i)=>envelope(i));
const outcome=toy[0].map((_,k)=>mean(envelopes.map(e=>e.weights[k])));
function showExample(){
 const i=Number($('observation').value), u=Number($('mass').value)/1000, e=envelopes[i], k=e.selected(u);
 $('massValue').textContent=num(u,3);
 $('intervals').innerHTML=`<div class="stack">${e.parts.map(p=>`<span style="background:${palette[p.k]};width:${100*(p.to-p.from)}%">${(p.to-p.from)>.09?'№ '+(p.k+1):''}</span>`).join('')}</div>
 <i class="cursor" style="left:${u*100}%"></i>`;
 $('example').innerHTML=`<p>Побеждает настройка <strong>№ ${k+1}</strong></p><table>
 <thead><tr><th>№</th><th>Потеря при u</th><th>Доля отрезка</th></tr></thead><tbody>
 ${e.at(u).map((v,j)=>`<tr class="${k===j?'focus':''}"><td><i class="dot" style="background:${palette[j]}"></i>${j+1}</td>
 <td>${num(v)}</td><td>${pct(e.weights[j])}</td></tr>`).join('')}</tbody></table>
 <p><b>Среднее по всем шести строкам</b></p>${mixbar(outcome)}${legend(outcome)}`;
}
$('observation').innerHTML=toy.map((_,i)=>`<option value="${i}">Строка ${i+1} · класс ${i<3?0:1}</option>`).join('');
$('observation').value='0';
$('mass').oninput=showExample;
$('observation').onchange=showExample;

let task=null, method, rival, left, right, metric, reps, sign, rows;
const run=(t,m,i)=>panel[t].models[m][i];
const score=(r,rule,key=metric)=>r.pools[rule][key];
const value=(t,m,rule,key=metric)=>mean(reps.map(i=>score(run(t,m,i),rule,key)));
function comparison(){
 const samples=tasks.map(t=>{
   const x=value(t,method,left), y=value(t,rival,right);
   return {t,x,y,d:x-y};
 });
 const ds=samples.map(s=>s.d),avg=mean(ds);
 const w=ds.filter(d=>d*sign < -eps).length,l=ds.filter(d=>d*sign>eps).length;
 return {samples,avg,w,l};
}
function policyTable(){
 const cells=rules.map(r=>`<tr><td>${names[r]}</td>${core.map(m=>`<td>${fmt(mean(tasks.map(t=>value(t,m,r))))}</td>`).join('')}</tr>`).join('');
 const controlsOnly=methods.filter(m=>!core.includes(m)).map(m=>`<tr><td>${labels[m]}</td><td>${fmt(mean(tasks.map(t=>value(t,m,'first'))))}</td><td>${controls[m]}</td></tr>`).join('');
 $('byrule').innerHTML=`<p>${$('metric').selectedOptions[0].textContent} · ${$('rep').selectedOptions[0].textContent}</p>
 <div class="scroll"><table><thead><tr><th>Выбор</th>${core.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead>
 <tbody>${cells}</tbody></table></div>
 <div class="scroll"><table><thead><tr><th>Контроль</th><th>Одна настройка</th><th>Описание</th></tr></thead><tbody>${controlsOnly}</tbody></table></div>`;
}
function update(){
 method=$('method').value;rival=$('rival').value;
 left=$('left').value;right=$('right').value;metric=$('metric').value;
 reps=$('rep').value==='all'?all:[Number($('rep').value)];
 sign=['auc','fixed10','free10'].includes(metric)?-1:1;
 const extra=({trees:'Для смеси суммируются деревья моделей с положительным весом.',cpu:'Время процессора показано в секундах.',frac:'Доля полей для 90 % абсолютной массы вкладов.',
    fixed10:'Доля устойчивых троек при сохранении базового логита.',free10:'Доля устойчивых троек без ограничений на базовый логит.'})[metric]||'';
 $('direction').textContent=`Δ = левый метод − правый. Лучше для левого, когда Δ ${sign===1?'< 0':'> 0'}. ${extra}`;
 function describe(m,r){return `<b>${labels[m]} · ${r}</b> — ${controls[m]||policyText[r]}.`}
 $('ruleinfo').innerHTML=describe(method,left)+'<br>'+describe(rival,right);
 const result=comparison();
 rows=result.samples;
 const {avg,w,l}=result;
 $('comparison').innerHTML=`<div><small>Средняя Δ</small><b class="${cls(sign*avg)}">${sig(avg)}</b></div>
 <div><small>Победы слева</small><b class="good">${w}</b></div><div><small>Ничьи</small><b>${n-w-l}</b></div>
 <div><small>Победы справа</small><b class="bad">${l}</b></div>`;
 for(const [id,[m,a,r,b]] of Object.entries(presets)){
   const active=m===method&&a===left&&(r===null?core.slice(1).includes(rival):r===rival)&&b===right;
   $(id).setAttribute('aria-pressed',String(active));
 }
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
 ${labels[method]} (${names[left]}) ${num(a)} − ${labels[rival]} (${names[right]}) ${num(b)}<br>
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
   const higher=['auc','fixed10','free10'].includes(key);
   return `<tr class="${key===metric?'focus':''}"><td>${option.textContent}</td><td>${fmt(a,key)}</td><td>${fmt(b,key)}</td>
    <td class="${cls((higher?-1:1)*(a-b))}">${sig(a-b)}</td></tr>`;
 }).join('');
 function contributions(m,r){
   const ps=reps.map(i=>run(task,m,i));
   const parts=ps.map((entry,j)=>{
     const pool=entry.pools[r],w=pool.weights;
     return `<div class="mix"><div class="row"><small>Разрез ${reps[j]} · максимум № ${pool.slot}</small><small>Лидер всей сетки № ${entry.best+1}</small></div>
     ${mixbar(w)}${legend(w)}</div>`;
   }).join('');
   return `<div class="coef"><b>${labels[m]} · ${r}</b>${parts}</div>`;
 }
 const choices=`<h3>Веса конфигураций</h3>
 <p class="small">Цвет кодирует порядковый номер настройки внутри своего метода. Лидер всей сетки — победитель по валидации до применения лимита. Для смесей показан первый максимум веса.</p>
 ${contributions(method,left)}${contributions(rival,right)}`;
 const allRules=rules.map(r=>`<tr><td>${names[r]}</td>${core.map(m=>`<td>${fmt(value(task,m,r))}</td>`).join('')}</tr>`).join('');
 $('detail').innerHTML=`<div class="row"><span class="tag">${task}</span><a class="back small" href="#sources">К списку ↑</a></div>
 <h2>${descriptions[task]||task}</h2><p class="small">Исходных полей — ${item.fields}, числовых столбцов — ${item.width}.</p>
 <h3>${metricLabel} · <span class="${cls(sign*selected.d)}">Δ ${sig(selected.d)}</span></h3>
 <p class="small">${labels[method]} (${names[left]}) − ${name} (${names[right]})</p>
 <div class="scroll"><table><thead><tr><th>Выборка</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead>
 <tbody>${splits}${avg}</tbody></table></div>
 <h3>Все показатели</h3><p class="small">${$('rep').selectedOptions[0].textContent} · Стрелка указывает желаемое направление.</p>
 <div class="scroll"><table><thead><tr><th>Метрика</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead><tbody>${metrics}</tbody></table></div>
 ${choices}
 <details><summary>Размеры выборок</summary>
 <div class="scroll"><table><thead><tr><th>№</th><th>Обучение</th><th>Валидация</th><th>Тест</th></tr></thead><tbody>${sets}</tbody></table></div></details>
 <details><summary>Все правила четырёх методов для ${task}</summary><p class="small">${metricLabel} · ${$('rep').selectedOptions[0].textContent}</p><div class="scroll">
 <table><thead><tr><th>Правило</th>${core.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead><tbody>${allRules}</tbody></table></div></details>`;
}
const presets={
 first:['corner','first',null,'first'],vote:['corner','vote',null,'vote'],direct:['corner','vote',null,'best'],
 bootstrap:['corner','vote','corner','boot'],geometry:['corner','first','shared','first'],sampling:['corner','fourth','dry','first']
};
function fillRules(methodId,ruleId,wanted){
 const opts=policies[$(methodId).value], select=$(ruleId);
 select.innerHTML=opts.map(r=>`<option value="${r}">${names[r]}</option>`).join('');
 select.value=opts.includes(wanted)?wanted:opts[0];select.disabled=opts.length===1;
}
function preset(mode,opponent){
 const [m,a,r,b]=presets[mode];
 $('method').value=m;
 $('rival').value=opponent||r||(core.slice(1).includes(rival)?rival:core[1]);
 fillRules('method','left',a);fillRules('rival','right',b);
 update();
}
for(const [id,key] of [['method','left'],['rival','right']]){
 $(id).innerHTML=methods.map(m=>`<option value="${m}">${labels[m]}</option>`).join('');
 $(id).onchange=()=>{fillRules(id,key,$(key).value);update()};
}
for(const btn of Object.keys(presets))$(btn).onclick=()=>preset(btn);
for(const el of ['left','right','metric','rep'])$(el).onchange=update;
$('sort').onchange=draw;
$('families').onclick=e=>{
 const a=e.target.closest('a[data-family]');
 if(!a)return;
 $('rep').value='all';$('metric').value='loss';
 preset(a.dataset.family,a.dataset.model);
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
headline();weightsPanel();showExample();preset('vote');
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
