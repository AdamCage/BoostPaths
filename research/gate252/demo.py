"""Offline review of source-level comparisons in study 252."""
import argparse
import json
from math import ceil, comb, log, sqrt
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.gate252 import ledger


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
        require(type(row) is dict and set(row)-{"width"} == {"n", "widths", "fields", "models"}
                and type(row["fields"]) is int and row["fields"] >= 4
                and len(row["widths"]) == 3 and all(type(w) is int and w >= row["fields"]
                                                     for w in row["widths"]), "Source metadata")
        if "width" in row:
            require(type(row["width"]) is int and row["width"] in row["widths"], "Source width")
        require(len(row["n"]) == 3 and all(len(part) == 3 and
                all(type(n) is int and n > 0 for n in part) for part in row["n"]), "Partition")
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
                    sizes = dict(first=1, three=3, avgthree=3, full=6, avgfull=6)
                    require(len(w) == sizes[rule] if rule in sizes else len(w) >= ledger.FLOOR,
                            "Candidate count")
                    if rule in ("mean", "avgthree", "avgfull"):
                        require(all(v == 1./len(w) for v in w), "Nonuniform mean")
                    else:
                        require(max(w) == 1. and sum(v > 0. for v in w) == 1, "Winner count")
                if model in ledger.CORE:
                    pools = run["pools"]
                    require(len(pools["mean"]["weights"]) == len(pools["best"]["weights"])
                            and pools["full"]["slot"] == run["best"]+1, "Search prefix")


def _example(shift):
    """First boosting step, two binary columns and 40 rows per cell."""
    counts = [9+shift, 22-shift, 32-shift, 17+shift]
    h = 40*(.25+.05/sqrt(160))
    # With balanced overall labels, each raw contrast is centered at half the cell count.
    axis = (counts[2]+counts[3]-40)**2/(6.+h)
    z = [v-20 for v in counts] + [counts[1]+counts[2]-40]
    denom = [6.+.75*h]*4 + [6.+h]
    fee = 2*log(5)
    scores = [v*v/d-fee for v, d in zip(z, denom)]
    winner = scores.index(max(scores))
    k = (1, -1, -1, 1, -2)[winner]
    budget = ceil(sqrt(h/4))
    # Here both diagonal capacities exceed this budget at every displayed point.
    shrunk = max(0., abs(z[winner])-abs(k)*budget)
    guarded = shrunk**2/denom[winner]-fee
    return dict(counts=counts, axis=axis, mask=winner, budget=budget, fee=fee,
                raw=scores[winner], protected=guarded)


def _aggregate(data):
    """Average three splits before giving each source the same weight."""
    return {(model, rule): {
        task: {key: mean(r["pools"][rule][key] for r in item["models"][model])
               for key in METRICS}
        for task, item in data.items()}
        for model in ledger.MODES for rule in ledger.policies(model)}


def _comparison(agg, left, rival, right):
    ours, other = agg["cycle", left], agg[rival, right]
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
        from research.gate252.tables import interactive
        data = interactive()
    _validate(data)
    agg = _aggregate(data)
    overall = {r: {m: {key: mean(row[key] for row in agg[m, r].values()) for key in METRICS}
                   for m in ledger.MODES if r in ledger.policies(m)} for r in ledger.RULES}
    families, gates = {}, {}
    for family, left, right in (("first", "first", "first"), ("mean", "mean", "mean"),
                                ("direct", "mean", "best"), ("avgfull", "avgfull", "avgfull")):
        rows = [_comparison(agg, left, m, right) for m in ledger.LIBS]
        _holm(rows, "holm")
        families[family] = rows
        ours = overall[left]["cycle"]
        rivals = [overall[right][m] for m in ledger.LIBS]
        gates[family] = dict(
            descriptive=all(x["delta"] < 0 and 2*x["wins"] > len(data) for x in rows),
            adjusted=all(x["holm"] <= .05 for x in rows),
            concentration=all(ours["frac"] <= x["frac"] for x in rivals),
            stability=all(ours["fixed10"] >= x["fixed10"] for x in rivals))
    _holm([row for rows in families.values() for row in rows], "holm12")
    payload = dict(panel=data, methods=ledger.MODES, core=ledger.CORE, rules=ledger.RULES,
                   policies={m: ledger.policies(m) for m in ledger.MODES},
                   toy=[_example(t) for t in range(-4, 5)],
                   families=families, overall=overall, gates=gates, eps=EPS)
    packed = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", packed.replace("<", r"\u003c")).encode("utf-8")


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>CycleBoost · Проверка 252</title>
<style>
:root{--ink:#182d39;--soft:#4d6574;--rule:#d6e0e3;--green:#00695e;--red:#a83927;--wash:#edf4f3;--blue:#245ba1}
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}button,select{font:inherit;color:inherit;background:white;cursor:pointer;border:1px solid #becdd3;border-radius:8px;padding:8px 11px}button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #df922d;outline-offset:3px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-.043em;font-weight:680;max-width:900px;margin:12px 0}
h2{font-size:25px;line-height:1.23;letter-spacing:-.025em}h3{font-size:18px}strong,b{font-weight:650}p{max-width:900px}
.wrap{width:min(1200px,93%);margin:auto}header{background:linear-gradient(116deg,#172440 12%,#243963 65%,#215963);color:#fff;padding:19px 0 53px}header p{color:#d7e5ed;font-size:16px}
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
.chart{margin:12px 0 3px}.chart button,.key{display:grid;grid-template-columns:114px minmax(0,1fr) 87px;gap:6px;align-items:center;width:100%;padding:6px 8px;line-height:1.4;border-radius:6px;border:1px solid transparent;text-align:left;font-size:13px}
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
h2{font-size:21px}.key,.chart button{grid-template-columns:96px minmax(0,1fr) 75px;gap:4px;padding:6px 3px;font-size:12px}.key{font-size:11px}.detail td,.detail th{padding:7px 3px;font-size:12px}.detail small{font-size:12px}.two{gap:12px}.row{gap:7px}.detail td:first-child{white-space:normal}}


#chartinfo{line-height:1.75}.fields td,.fields th{font-size:13px}.fields td:first-child{min-width:76px}
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0}
.summary>div{border:1px solid var(--rule);padding:11px 14px;border-radius:10px;background:#f8fafb}
.summary b{display:block;font-size:17px;letter-spacing:-.02em}
.gates{font-size:13px;font-weight:600;display:flex;gap:7px;flex-wrap:wrap;margin:5px 0}
.gates span{border-radius:8px;padding:5px 8px;background:#e5f4ec}
.gates span.bad{background:#ffede5}.rows{margin:22px 0 0;padding-top:16px;border-top:1px solid var(--rule)}
.hero-text{font-size:16px;font-weight:600}.panelNote{color:var(--soft);font-size:14px}

@media(max-width:1020px){.summary{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:600px){.summary{grid-template-columns:1fr;gap:6px}.summary>div{padding:9px 12px}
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
.sim input{accent-color:#007f74;width:100%;margin:12px 0 7px}.sim .row{gap:4px}
.sim p{margin:8px 0}.sim strong{color:var(--blue)}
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
.summary h3{font-size:16px}.summary a{display:block;text-decoration:none}.summary a:hover h3{text-decoration:underline}
.rows{scroll-margin:20px}.sim .row button{padding:5px 10px;font-size:13px;font-weight:600}
#sums{display:grid;grid-template-columns:1fr 1.1fr 1.1fr 1fr;gap:6px;align-items:stretch;margin:15px auto 8px;max-width:380px}
#sums>span{display:flex;align-items:center;justify-content:center;min-height:24px;padding:2px 6px;font-size:13px;color:var(--soft);border-radius:8px}
#sums .cell{min-height:52px;font-weight:600;text-align:center;background:#e0e6f4;color:#204079;font-size:20px;gap:7px;flex-wrap:wrap}
#sums .cell small{color:inherit;font-weight:500}#sums .diag{background:#d4ede6;color:#056557}#sums .sum{background:white;font-weight:650}
#decision{color:#1e355c;font-weight:650;background:#e6edf9;padding:12px;border-radius:9px}
.level{display:grid;align-items:center;grid-template-columns:minmax(0,1fr) minmax(55px,1.3fr) 55px;font-size:13px;gap:5px;margin:12px 0}
.level i{height:9px;border-radius:4px;display:block}.level b{text-align:right}
.level span{background:#e2e8ef;border-radius:4px}#mechanism .sim .small{max-width:380px;margin:4px auto}
#controlTable td:nth-child(2){white-space:normal;text-align:left;min-width:145px;font-size:13px}
#controlTable th:nth-child(2){text-align:left}#quality table tr:nth-child(4n+1){border-top:2px solid #dfe7ea}
#quality tbody tr:first-child{border-top:0}.hero-text{max-width:none}.shape{display:grid;grid-template-columns:1fr 1fr;gap:3px;transform:rotate(-8deg)}
.shape i{width:11px;height:11px;border-radius:3px;background:#a2e8d1}.shape i:nth-child(2),.shape i:nth-child(3){background:#89a7da}
@media(max-width:470px){#sums .cell{gap:1px}#sums>span{padding:0 3px;font-size:12px}#sums .cell{font-size:17px}#sums{gap:3px}
#sums .cell small{font-size:11px}.level{font-size:12px}.summary h3{font-size:14px}.summary a{display:flex;flex-wrap:wrap;gap:0 8px;justify-content:space-between}
.summary a small{display:block;flex-basis:100%}.summary .pass,.summary .fail{padding:8px 10px}.quick{gap:5px}.summary b{font-size:14px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="logo"><span class="shape" aria-hidden="true"><i></i><i></i><i></i><i></i></span><b>BoostPaths</b> / 252</div>
<div><a href="#primary">Итог</a><a href="#mechanism">Пример</a><a href="#explore">Разбор</a><a href="#limits">Методика</a></div></nav>
<span class="tag" id="stamp"></span>
<h1>Когда два порога надёжнее одного?</h1>
<p>CycleBoost проверяет устойчивость парного условия перед его включением в дерево. Сравниваем качество прогноза и свойства объяснений с CatBoost, LightGBM и XGBoost на двоичных задачах из TabArena.</p>
</div></header>
<main class="wrap">
<noscript>Включите JavaScript для просмотра локальных таблиц. Подключение к сети не требуется.</noscript>
<section class="paper" id="primary">
<div class="row"><h2>Четыре обязательные проверки</h2><span class="tag">Основной итог</span></div>
<div id="summary"></div>
<p class="panelNote" id="panelNote">Δ = CycleBoost − библиотека. Для Log Loss и доли полей лучше меньше, для устойчивости с фиксацией лучше больше. Сначала берём среднее трёх внешних разрезов, затем даём каждому источнику один голос. В / Н / П — победы, ничьи и поражения по Log Loss. Нажмите на имя соперника для подробного сравнения.</p>
<div id="families"></div>
<details><summary>Как засчитывается результат</summary>
<p>В каждом из двенадцати сравнений требуются отрицательная средняя Δ Log Loss и победы более чем на половине всех источников. Для 18 задач это минимум 10 побед. Двусторонний точный знаковый тест исключает ничьи. Для положительного вывода нужны все p ≤ 0,05 после поправки Холма внутри каждой тройки. Общая поправка на двенадцать приведена дополнительно.</p>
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
<div class="row"><h2>Проверка внутри узла</h2><span class="tag">Учебный пример</span></div>
<div class="demo"><div>
<h3>Одинаковые суммы, разные решения</h3>
<p>Два бинарных признака A и B делят 160 наблюдений поровну на четыре клетки. Числа показывают, сколько единиц среди 40 меток в каждой клетке. Вдоль одной диагонали прибавим по единице, вдоль другой вычтем. Итоги по A и B останутся прежними.</p>
<div id="formula">Передвиньте ползунок. Вы создадите другой набор обучающих меток с теми же итогами по каждому порогу. Оценка лучшей одиночной оси постоянна. У парного условия может измениться и выигрыш, и само правило.</div>
<p>Алгоритм сначала выбирает лучший из четырёх углов и XOR. Угол отделяет одну клетку от остальных. XOR отделяет случаи A ≠ B. Если выигрыш пары выше осевого после штрафа, CycleBoost дополнительно проверяет, останется ли преимущество при неблагоприятных обменах.</p>
<details><summary>Как посчитан пример</summary>
<p>В корне первого дерева вероятность равна 1/2. Кривизна клетки h = 40 × (1/4 + 0,05 / √160). Пусть z — число единиц с выделенной стороны минус половина её размера. Выигрыш равен z² / D. Для оси и XOR знаменатель D = 6 + h, для угла D = 6 + 3h/4. Из выигрыша пары вычитаем 2 ln 5.</p>
<p>Бюджет обменов — округлённый вверх √(h/4), здесь два. Каждый обмен меняет z угла на единицу, XOR на две. Во всех положениях ползунка хватает доступных меток, чтобы дважды сдвинуть z к нулю. Поэтому в защищённой оценке заменяем |z| на |z| − 2 для угла или |z| − 4 для XOR.</p>
<p>В настоящем дереве обмены распределяются между родительскими узлами при едином бюджете уровня. Защита относится к локальному квадратичному критерию при фиксированных порогах и производных. Она не устанавливает границу ошибки на тесте.</p>
</details></div>
<div class="sim"><div class="row"><h3>Число единиц в клетках</h3><button id="resetShift">Сбросить</button></div>
<div id="sums"></div>
<label for="shift">Сдвиг по главной диагонали · <b id="shiftValue"></b></label>
<input id="shift" type="range" min="-4" max="4" value="0" step="1">
<div class="row small"><span>−4</span><span>0</span><span>+4</span></div>
<div id="example" aria-live="polite"></div></div></div>
<div class="rows"><div class="row"><h3>Что даёт каждая часть метода</h3><span class="tag">Контроли · first</span></div>
<p class="small">Δ Log Loss = CycleBoost − контроль при одной настройке каждого. Это описательные сопоставления. Нажмите на контроль, чтобы увидеть разницу по задачам.</p>
<div class="scroll" id="controlTable"></div></div>
</section>
<section class="paper" id="costs">
<div class="row"><h2>Сколько попыток вошло в лимит</h2><span class="tag">Общий лимит CPU</span></div>
<p class="small">У всех методов один потолок на каждом разрезе. Средний вес каждой настройки в mean учитывает и те разрезы, где она не вошла в лимит и получила ноль. Порядок настроек задан отдельно для каждого метода.</p>
<div id="profiles"></div>
<details><summary>Усреднение логитов против выбора победителя</summary>
<p>Здесь сравниваем два способа объединить одни и те же попытки каждого метода. Отрицательная разность в пользу среднего логита. Режимы с тремя и шестью попытками не ограничены по времени.</p>
<div id="selection"></div></details>
</section>
<section class="paper" id="explore">
<div class="row"><h2>Сравнить любую пару</h2><div class="quick">
<button id="first">Одна</button><button id="mean">Оба mean</button><button id="direct">mean − best</button><button id="avgfull">Все шесть</button><button id="geometry">Без защиты</button><button id="axes">Одна ось</button>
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
<p class="small">Общая линейная шкала для видимых строк. Выберите строку, чтобы увидеть исходные оценки и выбор конфигураций. Цвет отражает направление разности. Значимость для отдельных строк не оценивали.</p></article>
<article class="paper detail" id="detail" aria-live="polite"></article>
</section>

<section class="paper" id="limits"><h2>Методика и ограничения</h2>
<ul>
<li>Взяты все 18 задач TabArena-v0.1 с двумя классами, 2 000–50 000 строк и 4–100 исходными полями. Как минимум 13 первичных источников знакомы по более ранним опытам. Первый тест shipping уже использован в серии 169. Здесь своя процедура подготовки и подбора. С официальным рейтингом TabArena результаты напрямую несопоставимы.</li>
<li>Использованы три внешних разреза первого повтора OpenML с разными тестами и пересекающимся обучением. Из обучения исключены профили, совпадающие с тестовыми входами. При очистке ответы теста не используются. Кодирование определяется на внутреннем обучении. Зависимости по объектам и времени могут сохраняться. Оценки по персональным данным имеют только исследовательское назначение.</li>
<li>До шести настроек на каждый бустинг. В каждой до 1 536 шагов и остановка после 50 шагов без строгого улучшения. Берём первый минимум по валидации, без объединения обучения с валидацией. Библиотеки получают те же числовые матрицы. Встроенная обработка категорий здесь не сравнивается.</li>
<li>Общий лимит поиска на разрезе равен максимальной стоимости первых двух попыток среди четырёх основных методов. Для каждого берём самый длинный начальный отрезок сетки, укладывающийся в лимит. Расход — максимум двух накопленных времён CPU на одном потоке. Разные методы могут выполнить разное число попыток.</li>
<li>Лимит применяется ретроспективно. Построены все шесть траекторий каждого основного метода. Затраты на тест, вклады, хеширование, усреднение и подготовку данных в бюджет подбора не входят. Для смеси число деревьев суммируется по всем моделям с ненулевым весом.</li>
<li>Объяснения измерены на 32 объектах теста каждого разреза с четырьмя основными опорами и четырьмя резервными. Считаем тройку устойчивой, если при любом допустимом переносе до 10 % массы сохраняются состав и знаки трёх ведущих полей с отрывом более 10⁻¹⁰. Порядок внутри тройки может меняться. Вес каждой опоры ограничен четвертью. При фиксации среднего опорного логита набор допустимых переносов зависит от модели. Эти показатели не измеряют понятность человеку.</li>
<li>Ничья при |Δ| ≤ 10⁻¹². Знаковый тест предполагает независимые равновероятные знаки под нулём и не проверяет размер средней разности. Источники не отобраны случайно, могут иметь общие условия наблюдения и разные определения целевого события. При смене метрики или разреза обновляется только описательный разбор.</li>
</ul></section>
<div class="row small"><span>BoostPaths · 252 · Локальные агрегаты без исходных записей</span><a href="#primary">К главному итогу ↑</a></div>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {panel,methods,core,policies,rules,families,overall,gates,toy,eps}=JSON.parse($('payload').textContent);
const tasks=Object.keys(panel).sort(), all=[0,1,2], n=tasks.length;
const labels={cycle:'CycleBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',
 axis:'axis',common:'common',veto:'veto',one:'one',clip:'clip',double:'double'};
const names={first:'Одна',mean:'Лимит · среднее',best:'Лимит · выбор',
 three:'Три · выбор',full:'Шесть · выбор',avgthree:'Три · среднее',avgfull:'Шесть · среднее'};
const policyText={
 first:'первый вариант с выбором длины по валидации',
 mean:'средний логит всех попыток в общем лимите CPU',
 best:'минимум валидационной потери в общем лимите CPU',
 three:'минимум валидационной потери по трём настройкам',full:'минимум валидационной потери по шести настройкам',
 avgthree:'средний логит трёх моделей',avgfull:'средний логит шести моделей'
};
const controls={
 common:'общая ось, углы и XOR без защиты от обменов',
 axis:'только общий порог по одному столбцу',
 veto:'проверка устойчивости пары с исходными величинами скачков',
 one:'защита с бюджетом в один обмен на уровень',
 clip:'защищённые величины скачков без отклонения уже предложенной пары',
 double:'удвоенный штраф за парное условие без защиты от обменов'
};
const descriptions={
 amazon:'Одобрение запроса на доступ',bankmarketing:'Открытие срочного вклада',
 bankchurn:'Уход клиента банка',churn:'Уход абонента',coil:'Страховой полис на дом на колёсах',
 credit:'Пропуск платежа в следующем месяце',shipping:'Опоздание доставки',
 hazelnut:'Загрязнение фундука',heloc:'Отрицательный исход по кредитной линии',
 jobchange:'Поиск новой работы',coupon:'Принятие купона',campaign:'Отклик на предложение',
 shoppers:'Покупка в интернет-магазине',polish:'Банкротство компании в Польше',
 seismic:'Сейсмическое событие высокой энергии',taiwan:'Банкротство компании на Тайване',
 naticus:'Метка вредоносного ПО',jm1:'Дефекты в коде'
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
const familyIds=['first','mean','direct','avgfull'];
const titles={first:'Одна настройка',mean:'Смеси в лимите CPU',direct:'Смесь против выбора',avgfull:'Все шесть настроек'};
const subtitles={
 first:'CycleBoost и каждая библиотека используют свою первую настройку. Длина выбрана по валидации.',
 mean:'Обе стороны усредняют логиты всех моделей, вошедших в общий лимит CPU.',
 direct:'CycleBoost усредняет логиты. Библиотека выбирает одну лучшую попытку по валидации в том же лимите.',
 avgfull:'Обе стороны усредняют логиты шести моделей с равными весами. Ограничения по времени нет.'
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
 function explanationDelta(r,key,sign){
   const d=overall[r.left].cycle[key]-overall[r.right][r.model][key];
   return `<td class="${cls(sign*d)}">${sig(d)}</td>`;
 }
 $('stamp').textContent=`Проверка 252   ·   Задач — ${n}   ·   Разрезов на задачу — 3`;
 const allPassed=familyIds.every(id=>Object.values(gates[id]).every(Boolean));
 const cards=familyIds.map(id=>{
   const pass=Object.values(gates[id]).every(Boolean);
   const count=families[id].filter(r=>r.delta<0 && r.wins>n/2 && r.holm<=.05).length;
   return `<div class="${pass?'pass':'fail'}"><a href="#group-${id}"><h3>${titles[id]} ↓</h3>
   <b class="${pass?'good':'bad'}">${pass?'Выполнено':'Не выполнено'}</b>
   <small>Качество с поправкой · ${count} из 3</small></a></div>`;
 }).join('');
 $('summary').innerHTML=`<div class="summary">${cards}</div><p class="hero-text">${allPassed?
   'На этой панели все двенадцать сравнений удовлетворяют требованиям качества и объяснений.':
   'Совместное преимущество по качеству и свойствам объяснений на этой панели не подтверждено.'}</p>`;
 $('families').innerHTML=familyIds.map((id,i)=>{
   const rows=families[id].map(r=>`<tr>
    <td><a class="run" href="#explore" data-family="${id}" data-model="${r.model}">${labels[r.model]} ↘</a></td>
    <td class="${cls(r.delta)}"><b>${sig(r.delta)}</b></td><td class="hide">${sig(r.median)}</td>
    <td class="hide"><div class="band"><div class="win" style="width:${100*r.wins/n}%"></div><div style="width:${100*r.ties/n}%"></div><div class="lose" style="width:${100*r.losses/n}%"></div></div></td>
    <td><span class="good">${r.wins}</span> / ${r.ties} / <span class="bad">${r.losses}</span></td>
    <td class="hide">${pval(r.p)}</td><td>${pval(r.holm)}</td><td>${pval(r.holm12)}</td>
    ${explanationDelta(r,'frac',1)}${explanationDelta(r,'fixed10',-1)}</tr>`).join('');
   return `<div class="rows" id="group-${id}"><div class="row"><h3>${i+1}. ${titles[id]}</h3><span class="tag">${id}</span></div>
    <p class="small">${subtitles[id]}</p>
    <div class="scroll"><table class="stat"><thead><tr><th>Соперник</th><th>Δ Log Loss ↓</th><th class="hide">Медиана</th>
    <th class="hide">Доли исходов</th><th>В / Н / П</th><th class="hide">p</th><th>Холм 3</th><th>Холм 12</th>
    <th>Δ полей ↓</th><th>Δ фиксации ↑</th></tr></thead>
    <tbody>${rows}</tbody></table></div>${flags(id)}</div>`;
 }).join('');
 const rows=core.flatMap(m=>['first','mean','best','avgfull'].map(r=>[r,m]));
 function report(keys,head){
   const cells=rows.map(([r,m])=>`<tr><td>${labels[m]} · ${r}</td>${keys.map(k=>
     `<td>${num(overall[r][m][k],k==='trees'?2:5)}</td>`).join('')}</tr>`).join('');
   return `<div class="scroll"><table class="fields"><thead><tr><th>Метод · правило</th>${head.map(k=>`<th>${k}</th>`).join('')}</tr></thead>
    <tbody>${cells}</tbody></table></div>`;
 }
 $('quality').innerHTML=report(['loss','auc','brier','cpu','trees'],['Log Loss ↓','AUC ↑','Brier ↓','CPU, с ↓','Деревья']);
 $('contrast').innerHTML=report(['frac','fixed10','free10'],['Поля для 90 % ↓','Фиксация ↑','Свободно ↑']);
}
function controlsPanel(){
 const body=methods.filter(m=>!core.includes(m)).map(m=>{
    const d=tasks.map(t=>mean(panel[t].models.cycle.map(v=>v.pools.first.loss))-
                     mean(panel[t].models[m].map(v=>v.pools.first.loss)));
    const wins=d.filter(x=>x< -eps).length,losses=d.filter(x=>x>eps).length;
    return `<tr><td><a class="run" href="#explore" data-model="${m}">${m} ↘</a></td><td>${controls[m]}</td>
      <td class="${cls(mean(d))}">${sig(mean(d))}</td><td>${wins} / ${n-wins-losses} / ${losses}</td></tr>`;
 }).join('');
 $('controlTable').innerHTML=`<table><thead><tr><th>Метод</th><th>Отличие</th><th>Средняя Δ</th><th>В / Н / П</th></tr></thead><tbody>${body}</tbody></table>`;
}
function weightsPanel(){
 $('profiles').innerHTML='<div class="scroll"><table class="fields"><thead><tr><th>Метод</th><th>Средний вес</th><th>Попыток</th><th>Все шесть</th></tr></thead><tbody>'+
  core.map(m=>{
    const ww=tasks.flatMap(t=>panel[t].models[m].map(run=>run.pools.mean.weights));
    const avg=Array.from({length:6},(_,k)=>mean(ww.map(w=>w[k]||0)));
    const full=ww.filter(w=>w.length===6).length;
    return `<tr><td>${labels[m]}</td><td>${mixbar(avg,false)}</td><td>${num(mean(ww.map(w=>w.length)),2)}</td><td>${pct(full/ww.length)}</td></tr>
      <tr><td colspan="4">${legend(avg)}</td></tr>`;
  }).join('')+'</tbody></table></div>';
 $('selection').innerHTML='<div class="scroll"><table><thead><tr><th>Метод</th><th>Лимит CPU</th><th>Три</th><th>Шесть</th></tr></thead><tbody>'+
   core.map(m=>`<tr><td>${labels[m]}</td>${[['mean','best'],['avgthree','three'],['avgfull','full']].map(([a,b])=>{
     const x=overall[a][m].loss-overall[b][m].loss;
     return `<td class="${cls(x)}">${sig(x)}</td>`;
   }).join('')}</tr>`).join('')+'</tbody></table></div>';
}
function showExample(){
 const shift=Number($('shift').value),v=toy[shift+4];
 $('shiftValue').textContent=sig(shift);
 function cell(i){
   const diag=i===0||i===3;
   return `<span class="cell ${diag?'diag':''}">${v.counts[i]} <small>(${sig(diag?shift:-shift)})</small></span>`;
 }
 const [a,b,c,d]=v.counts;
 $('sums').innerHTML=`<span></span><span>B = 0</span><span>B = 1</span><span>Сумма</span>
 <span>A = 0</span>${cell(0)}${cell(1)}<span class="sum">${a+b}</span>
 <span>A = 1</span>${cell(2)}${cell(3)}<span class="sum">${c+d}</span>
 <span>Сумма</span><span class="sum">${a+c}</span><span class="sum">${b+d}</span><span class="sum">${a+b+c+d}</span>`;
 const pass=v.raw>v.axis+1e-10, robust=v.protected>v.axis+1e-10;
 const mask=['Угол 00','Угол 01','Угол 10','Угол 11','XOR'][v.mask];
 const minimum=Math.min(0,v.protected),scale=100/(Math.max(v.axis,v.raw)-minimum);
 const bars=[['Ось A',v.axis,'#495f83'],['Пара',v.raw,'#946023'],['С защитой',v.protected,'#007669']];
 const explain=!pass?'Пара уступает оси уже до проверки. Защищённая оценка показана для справки.':
    robust?'Преимущество пары сохраняется. Величина скачка учитывает возможные обмены.':
    'Без защиты победила бы пара. После двух обменов её преимущество исчезает.';
 $('example').innerHTML=`<p>Лучшая пара · <b>${mask}</b></p>
 ${bars.map(([label,score,color])=>`<div class="level">${label}<span><i style="background:${score<0?'#a33220':color};margin-left:${(Math.min(0,score)-minimum)*scale}%;width:${Math.abs(score)*scale}%"></i></span><b>${num(score,3)}</b></div>`).join('')}
 <p class="small">Выигрыш в квадратичном критерии. Штраф ${num(v.fee,3)} за пару уже вычтен. Бюджет проверки · ${v.budget} обмена.</p>
 <div id="decision">CycleBoost выбирает ${robust?(v.mask===4?'XOR':mask.toLowerCase()):'ось A'}</div>
 <p>${explain}</p>`;
}
$('shift').oninput=showExample;
$('resetShift').onclick=()=>{$('shift').value='0';showExample()};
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
 const sets=item.n.map((s,i)=>`<tr><td>${i}</td><td>${item.widths[i]}</td>${s.map(v=>`<td>${v.toLocaleString('ru-RU')}</td>`).join('')}</tr>`).join('');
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
     return `<div class="mix"><div class="row"><small>Разрез ${reps[j]} · ${w.filter(v=>v>0).length>1?'равные веса':'модель № '+pool.slot}</small><small>Лидер всей сетки № ${entry.best+1}</small></div>
     ${mixbar(w)}${legend(w)}</div>`;
   }).join('');
   return `<div class="coef"><b>${labels[m]} · ${r}</b>${parts}</div>`;
 }
 const choices=`<h3>Веса конфигураций</h3>
 <p class="small">Цвет кодирует порядковый номер настройки внутри своего метода. Лидер всей сетки — победитель по валидации до применения лимита. Ноль означает, что вариант не вошёл в итоговую модель.</p>
 ${contributions(method,left)}${contributions(rival,right)}`;
 const allRules=rules.map(r=>`<tr><td>${names[r]}</td>${core.map(m=>`<td>${fmt(value(task,m,r))}</td>`).join('')}</tr>`).join('');
 $('detail').innerHTML=`<div class="row"><span class="tag">${task}</span><a class="back small" href="#sources">К списку ↑</a></div>
 <h2>${descriptions[task]||task}</h2><p class="small">Исходных полей — ${item.fields}, столбцов по разрезам — ${item.widths.join(' / ')}.</p>
 <h3>${metricLabel} · <span class="${cls(sign*selected.d)}">Δ ${sig(selected.d)}</span></h3>
 <p class="small">${labels[method]} (${names[left]}) − ${name} (${names[right]})</p>
 <div class="scroll"><table><thead><tr><th>Выборка</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead>
 <tbody>${splits}${avg}</tbody></table></div>
 <h3>Все показатели</h3><p class="small">${$('rep').selectedOptions[0].textContent} · Стрелка указывает желаемое направление.</p>
 <div class="scroll"><table><thead><tr><th>Метрика</th><th>${labels[method]}</th><th>${name}</th><th>Δ</th></tr></thead><tbody>${metrics}</tbody></table></div>
 ${choices}
 <details><summary>Размеры выборок</summary>
 <div class="scroll"><table><thead><tr><th>№</th><th>Столбцы</th><th>Обучение</th><th>Валидация</th><th>Тест</th></tr></thead><tbody>${sets}</tbody></table></div></details>
 <details><summary>Все правила четырёх методов для ${task}</summary><p class="small">${metricLabel} · ${$('rep').selectedOptions[0].textContent}</p><div class="scroll">
 <table><thead><tr><th>Правило</th>${core.map(m=>`<th>${labels[m]}</th>`).join('')}</tr></thead><tbody>${allRules}</tbody></table></div></details>`;
}
const presets={
 first:['cycle','first',null,'first'],mean:['cycle','mean',null,'mean'],direct:['cycle','mean',null,'best'],
 avgfull:['cycle','avgfull',null,'avgfull'],geometry:['cycle','first','common','first'],axes:['cycle','first','axis','first']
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
$('controlTable').onclick=e=>{
 const a=e.target.closest('a[data-model]');
 if(!a)return;
 $('rep').value='all';$('metric').value='loss';
 preset('first',a.dataset.model);
};
headline();controlsPanel();weightsPanel();showExample();preset('first');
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
