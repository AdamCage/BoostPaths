"""Generate and validate the self-contained 131/132 companion (Python + Node.js)."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from math import isclose, sqrt
from statistics import mean, median, stdev
import subprocess


ROOT = Path(__file__).resolve().parents[2] / "results"
DEST = ROOT / "131" / "Benchmark.html"
LIBS = ("catboost", "lightgbm", "xgboost")
METHODS = (*LIBS, "paired")
SEEDS = (131011, 131012, 131013)


# Public outcome labels, taken from research/holdout131/sources.md.
TARGETS = {
    "crancheck": "Проверка пакета CRAN заняла больше 120 секунд",
    "ricecover": "Покупка сельскохозяйственной страховки",
    "househeat": "Центральное газовое отопление",
    "azcare": "Операция CABG",
    "londontest": "Нормированный балл на экзамене ≥ 0",
    "serialcomma": "Участник знаком с оксфордской запятой",
    "forbesloss": "Убыток компании",
    "beangrade": "Дефект кофе категории II",
    "chicagostay": "Сдаётся всё жильё целиком",
    "perthrain": "Дождь на следующий день",
    "dutchgrade": "Ученик повторял класс",
    "rosascorn": "Урожайность кукурузы ≥ 80 ц/га",
    "ncaa": "Команда одержала победу хотя бы в одном матче турнира",
    "tortoise": "Самка черепахи",
    "shiprain": "Дождь или снег",
    "townlevel": "Доля с уровнем образования 3 превышает 50%",
    "latefiling": "Поздняя подача отчётности в 2022 году",
    "withdrawn": "Регистрация отозвана",
    "sfi": "Размер гранта ≥ 100 000",
    "stitching": "Выполнен план производства",
}

NOTES = {
    "crancheck": "Один пакет на строку. У разных пакетов могут совпадать авторы и код.",
    "ricecover": "Все хозяйства одной деревни остаются вместе. Время измерения отношения к риску неизвестно.",
    "househeat": "Домохозяйства Калифорнии. Учитываются издержки пяти систем отопления.",
    "azcare": "Всего 135 разных профилей на 3 589 вмешательств. Больницы могут повторяться в обеих частях.",
    "londontest": "Разделение по школам. Нормированный балл уже содержится в источнике.",
    "serialcomma": "Один ответ на участника. Использованы четыре демографических поля.",
    "forbesloss": "Рейтинг Forbes 2000 за 2004 год. Отбор компаний сам зависит от прибыли.",
    "beangrade": "Группировка по имени владельца. Одно хозяйство может иметь нескольких владельцев.",
    "chicagostay": "Разделение по районам Чикаго. Объявления одного хозяина могут повторяться.",
    "perthrain": "Разделение по 13 годам наблюдений без требования хронологического порядка.",
    "dutchgrade": "Разделение по школам. Повторный год мог предшествовать измерению признаков.",
    "rosascorn": "Участки одного поля в Аргентине. Ячейки сетки разделены, близкие точки возможны.",
    "ncaa": "Разделение по 24 турнирам женской лиги. Команды могут повторяться в другие годы.",
    "tortoise": "Одна запись на животное. Все наблюдения из одной популяции.",
    "shiprain": "Разделение по 17 годам. Суда и маршруты могут повторяться.",
    "townlevel": "Англия, когорта 2012/13. Населённые пункты разбиты по зонам трудовых поездок.",
    "latefiling": "Отчёты работодателей за 2018 и 2022 годы. Группировка по почтовому индексу 2018 года.",
    "withdrawn": "Разделение по действующему веществу. Разные сроки наблюдения за препаратами.",
    "sfi": "Гранты Science Foundation Ireland. Группировка по части номера заявки.",
    "stitching": "Разделение по 11 целым неделям. Бригады могут повторяться в разные недели.",
}


def _archive(series, files):
    folder = ROOT / series
    checks = json.loads((folder / "checksums.json").read_bytes())
    expected = {"protocol.json", "runs.jsonl.gz", *(name + ".csv" for name in files)}
    if series == "132":
        expected.add("131")
    if set(checks) != expected:
        raise ValueError(f"Unexpected {series} registry")
    for name, digest in checks.items():
        path = ROOT / "131/checksums.json" if name == "131" else folder / name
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


def _splits(tasks):
    """Keep only losses, sample sizes and third-path weights, with no row data."""
    split = {}
    with gzip.open(ROOT / "131" / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        for r in map(json.loads, file):
            key = r["task"], r["model"], r["seed"]
            if key in split:
                raise ValueError("Repeated 131 fit")
            split[key] = r
    for task, records in tasks.items():
        for method, row in records.items():
            points = [split.pop((task, method, seed)) for seed in SEEDS]
            row["losses"] = [p["logloss"] for p in points]
            if abs(mean(row["losses"]) - row["logloss"]) > 1e-10:
                raise ValueError("Wrong mean of three 131 losses")
            if method in ("adaptive", "paired"):
                row["third"] = [p["weights"][2] for p in points]
            if method == "adaptive":
                row["sizes"] = [p["n_train"] for p in points]
    if split:
        raise ValueError("Unexpected 131 fits")


def _data():
    panel = _archive("131", ["means", "tasks", "effects", "strata", "native"])
    audit = _archive("132", ["effects", "summary", "tasks", "coalitions"])
    tasks = _index(panel["tasks"])
    explanations = _index(audit["tasks"])
    if not tasks.keys() == TARGETS.keys() == NOTES.keys() == explanations.keys():
        raise ValueError("Misaligned panels")
    _splits(tasks)
    names = {"adaptive", *METHODS}
    for task, records in tasks.items():
        wanted = names | ({"catboost_native"} if records["adaptive"]["categorical"] else set())
        if set(records) != wanted or set(explanations[task]) != names:
            raise ValueError("Missing or unexpected method")
        if any(v["splits"] != 3 for v in records.values()):
            raise ValueError("Incomplete repeats")
    if {r["model"] for r in panel["means"]} != names or len(panel["means"]) != 5:
        raise ValueError("Missing or repeated aggregate method")
    for row in panel["means"]:
        for key in ("logloss", "brier", "auc", "rank", "cpu", "predict"):
            observed = mean(record[row["model"]][key] for record in tasks.values())
            if not isclose(observed, row[key], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(f"Inconsistent 131 mean for {key}")
    comps = []
    for row in panel["effects"] + panel["native"] + panel["strata"]:
        group = row.get("group", "all")
        pairs = {}
        for task, records in tasks.items():
            adaptive = records["adaptive"]
            if ((group == "small" and adaptive["n_train"] > 2000)
                    or (group == "large" and adaptive["n_train"] <= 2000)
                    or (group == "categorical" and not adaptive["categorical"])):
                continue
            ref = row["reference"]
            if ref == "catboost_native_if_categorical":
                ref = "catboost_native" if adaptive["categorical"] else "catboost"
            pairs[task] = [records[row["model"]], records[ref]]
        deltas = [a["logloss"] - b["logloss"] for a, b in pairs.values()]
        loo = [(sum(deltas) - d) / (len(deltas)-1) for d in deltas]
        n = len(deltas)
        primary = row.get("family") == "libraries"
        # Student t quantiles with n-1 df for the fixed coverage of this panel.
        q95 = {7: 2.4469118511449692, 13: 2.1788128296634177,
               19: 2.10092204024096, 20: 2.093024054408263}
        t = 2.6251059132196883 if primary else q95[n]
        margin = t * stdev(deltas) / sqrt(n)
        if (not isclose(row["level"], 1 - .05/(3 if primary else 1))
                or abs(mean(deltas) + margin - row["high"]) > 1e-10
                or abs(mean(deltas) - margin - row["low"]) > 1e-10):
            raise ValueError("Inconsistent 131 interval")
        if "family" in row:
            if (n != 20 or primary != (row["reference"] in LIBS)
                    or row["upper_negative"] != (row["high"] < 0)
                    or row["loo_negative"] != (max(loo) < 0)
                    or row["confirmed"] != (row["upper_negative"] and row["loo_negative"])):
                raise ValueError("Inconsistent 131 decision")
        if (abs(median(deltas)-row["median"]) > 1e-10 or n != row["tasks"]
                or abs(mean(deltas)-row["delta"]) > 1e-10
                or abs(max(loo)-row["loo_high"]) > 1e-10 or abs(min(loo)-row["loo_low"]) > 1e-10
                or sum(v > 1e-12 for v in deltas) != row["losses"]
                or sum(v < -1e-12 for v in deltas) != row["wins"]):
            raise ValueError("Inconsistent 131 contrasts")
        comps.append(dict(summary=row, tasks={k: v[1]["model"] for k, v in pairs.items()}))
    if len(comps) != 15 or len(audit["effects"]) != 12:
        raise ValueError("Unexpected coverage")
    for records in explanations.values():
        if any(not v["eligible"] or v["n"] != 32 for v in records.values()):
            raise ValueError("Incomplete explanation coverage")
    for row in audit["summary"]:
        for key in ("top3", "fraction90", "mask_win"):
            observed = mean(record[row["model"]][key] for record in explanations.values())
            if not isclose(observed, row[key], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(f"Inconsistent 132 mean for {key}")
    for row in audit["effects"]:
        ref, metric = row["competitor"], row["metric"]
        sign = 1 if metric == "fraction90" else -1
        gaps = [sign*(v["adaptive"][metric]-v[ref][metric]) for v in explanations.values()]
        critical = 2.812727634431189 if ref in LIBS else 2.2943915299733666
        upper = mean(gaps) + critical * stdev(gaps) / sqrt(len(gaps))
        if (row["model"] != "adaptive" or row["tasks"] != len(gaps)
                or abs(mean(gaps)-row["harm"]) > 1e-10 or abs(upper-row["upper"]) > 1e-10
                or (upper < .03) != row["pass_3pp"]):
            raise ValueError("Inconsistent 132 contrasts")
    for rows, key in ((panel["effects"], "confirmed"), (audit["effects"], "pass_3pp")):
        for record in rows:
            passed = all(r[key] for r in rows if r["family"] == record["family"])
            if record["family_pass"] != passed:
                raise ValueError("Inconsistent family decision")
    verified = [r["error"] for r in audit["coalitions"] if r["checked"]]
    if len(audit["coalitions"]) != len(tasks)*8 or not verified or max(verified) > 1e-8:
        raise ValueError("Coalition check failed")
    return dict(tasks=tasks, comps=comps, means=panel["means"], audit=explanations,
                effects=audit["effects"], summary=audit["summary"], targets=TARGETS,
                checked=len(verified), max_error=max(verified), notes=NOTES, seeds=SEEDS)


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
    print("131/132 OK: archives, 15 contrasts, 20 tasks, 12 explanation checks, Node.js controls")


STUB = r"""
const assert=require("node:assert/strict"),elements={};
const document={getElementById:k=>elements[k]??={value:'0',innerHTML:'',textContent:'',scrollIntoView(){}}};
"""

CHECK = r"""
const clean=()=>{for(const el of Object.values(elements))assert(!/NaN|undefined|Infinity/.test(el.innerHTML))};
assert.equal(new Set(byIndex).size,15);
assert.equal(($('forest').innerHTML.match(/<tr>/g)||[]).length,4);
assert.equal(($('native').innerHTML.match(/<tr>/g)||[]).length,3);
assert.equal(($('limits').innerHTML.match(/<tr>/g)||[]).length,4);
for(let i=0;i<D.comps.length;i++){
 for(const mode of ['delta','name','size','influence']){
  $('order').value=mode;jump(i);
  assert.equal(($('rows').innerHTML.match(/data-task=/g)||[]).length,D.comps[i].summary.tasks);
  for(const name of Object.keys(D.comps[i].tasks)){
   pick(name);
   assert($('focus').innerHTML.includes(D.targets[name]));
   assert($('focus').innerHTML.includes(D.notes[name]));
   assert.equal($('where').value,name);
   assert.equal(($('focus').innerHTML.match(/data-seed=/g)||[]).length,3);
   assert($('focus').innerHTML.includes(sig(data.find(d=>d.name===name).loo,6)));
   clean();
  }
 }
}
for(const m of Object.keys(metrics))for(const r of refs){
 selectMetric(r,m);
 assert.equal(($('breakdown').innerHTML.match(/data-task=/g)||[]).length,20);
 assert($('explain').innerHTML.includes(sig(exp(r,m).upper*100,2)));
 clean();
}
"""


HTML = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AdaptiveTableBoost · 20 задач · BoostPaths 131 и 132</title>
<style>
:root{--ink:#172e3c;--dim:#516673;--line:#dce4e6;--teal:#086f62;--green:#def3eb;--red:#a23922;--sand:#f9eae1;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:var(--ink);font:15px/1.48 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,nav{max-width:1180px;padding:0 24px;margin:auto}
header{background:#182845;color:white}
nav,.flex,footer,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav{min-height:45px;font-size:13px;gap:20px}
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
.banner{display:grid;grid-template-columns:repeat(4,1fr);background:#20365a;padding:14px 0;color:#d4e5e9;font-size:14px;border-radius:12px}
.banner div{padding:0 20px}
.banner div+div{border-left:1px solid #446477}
.banner b{display:block;color:white;font:600 24px/1.4 var(--mono)}
.banner div:first-child b{color:#93eed6}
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
 nav{gap:8px;font-size:12px;padding-top:8px;padding-bottom:8px}
 nav strong{width:100%;margin-right:0}
 .stats strong{overflow-wrap:anywhere}
 .hero p{font-size:15px}
 section{padding:14px}
 .stats,.banner{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:12px}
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

.banner div{min-width:0}
.stats div{min-width:0}
.banner b{white-space:nowrap}
.subhead{font-size:13px;font-weight:600;letter-spacing:.04em;color:#3e5385;margin-bottom:7px}
.headline strong{color:#193457}
.badge{white-space:nowrap}
.bar em.bad{background:var(--red)}
#forest tr:last-child td{border-top:2px solid #aac0c7}
#strata td:not(:first-child) button{font:14px var(--mono)}
#strata td:not(:first-child) button.bad{color:var(--red)}
#strata td:not(:first-child) button.ok{color:var(--teal)}
#limits td:not(:first-child) button{min-height:0;border:none;padding:0;background:transparent}
#limits td:not(:first-child) button:hover{outline:2px solid #879da8}
.outcome{font-size:14px;font-weight:600;margin:2px 0 7px}
#focus .outcome~.small{line-height:1.36}
#focus .small+.small{margin-top:5px}
aside .wrap{margin:0}
@media(max-width:700px){aside .wrap td:first-child,aside .wrap th:first-child{background:#f1f5f6}}
@media(min-width:931px){.hero p{max-width:1080px}}
@media(max-width:450px){
 .banner b{font-size:18px}
 .stats strong{font-size:14px}
 .banner div{padding:0 10px}
 .stats div{padding:7px 5px}
 .banner,.stats div{font-size:12px}
}
</style></head>
<body><header><nav><strong>BOOSTPATHS</strong><a href="#main">131 · Качество</a><a href="#tasks">Задачи</a><a href="#audit">132 · Объяснения</a></nav></header>
<main><div class="hero"><div class="subhead">ВНЕШНЯЯ ПРОВЕРКА &nbsp; / &nbsp; 58 512 строк · 20 источников · 3 разбиения</div><h1>AdaptiveTableBoost на 20 реальных задачах</h1>
<p class="headline" id="verdict"></p></div>
<div class="banner" id="top"></div>
<section id="main">
<div class="flex"><div><div class="tag">131 · Общая числовая матрица</div><h2>Разность Log Loss и её неопределённость</h2></div><a class="small" href="#tasks">По отдельным задачам ↓</a></div>
<p class="lead">Из потери AdaptiveTableBoost вычитаем потерю соперника. Точка показывает среднее по задачам, отрезок — парный интервал Стьюдента. Нулевая линия посередине.</p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Победы / поражения</th><th class="plot">← лучше AdaptiveTableBoost · хуже →</th><th>Среднее Δ</th><th>Интервал</th><th>Уровень</th><th>Оба условия</th></tr></thead><tbody id="forest"></tbody></table></div>
<p class="small info">Первичная проверка требует двух условий для каждой из трёх библиотек. Верхняя граница интервала с поправкой Бонферрони должна быть ниже нуля. После исключения любой одной задачи среднее Δ тоже должно остаться ниже нуля. Для PairedTableBoost те же условия проверяются отдельно при 95%.</p>
<div class="note" id="stability"></div>
<details><summary>Насколько велика разница</summary>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Снижение потери</th><th>Медиана Δ</th><th>Усечённое среднее Δ</th><th>Худшее среднее Δ без одной задачи</th><th>Верхняя граница при пороге 1%</th></tr></thead><tbody id="scale"></tbody></table></div>
<p class="small info">Снижение равно единице минус отношение средних потерь AdaptiveTableBoost и соперника. Для усечённого среднего убраны четыре наименьшие и четыре наибольшие разности. В последнем столбце из потери AdaptiveTableBoost вычитается 99% потери соперника. Чтобы подтвердить снижение больше 1%, верхняя граница для этой разности должна быть ниже нуля. Это дополнительная оценка масштаба.</p>
</details>
<details open><summary>Время и вторичные показатели</summary>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Log Loss ↓</th><th>Brier ↓</th><th>AUC ↑</th><th>Ранг ↓</th><th>CPU, с ↓</th><th>Прогноз, мс ↓</th></tr></thead><tbody id="means"></tbody></table></div>
<p class="small info">Строки отсортированы по средней Log Loss. Сначала усреднены три внешних разбиения каждой задачи, затем 20 задач с одинаковым весом. Ранг рассчитан внутри каждой задачи. У каждого метода шесть траекторий с внутренним подбором. Время CPU на подгонку не уравнивали. Для тестового прогноза указано прошедшее время на весь тест. Подготовка данных и прогрев исключены.</p></details>
<details><summary>Чем различаются две собственные модели</summary>
<p class="lead">В третьей траектории AdaptiveTableBoost выбирает разбиения внутри таблиц решений. Для оценки весов он может использовать прогнозы на внутренней проверке с противоположными изменениями весов строк. В третьей траектории PairedTableBoost действует парный поиск предикатов. Сравнение полных моделей не позволяет выделить вклад одного изменения.</p>
<p class="small" id="weightNote"></p>
</details>
</section>
<section>
<div class="tag">131 · Дополнительный контроль</div>
<h2>CatBoost с исходными категориями</h2>
<p class="lead">На 19 задачах CatBoost обучали дополнительно на исходных полях. В сравнении по всей панели для единственной числовой задачи crancheck взят обычный CatBoost. Правило зафиксировано до обучения.</p>
<div class="wrap"><table><thead><tr><th>Сравнение с нативным CatBoost</th><th>Задач</th><th>Победы / поражения</th><th>Δ Log Loss</th><th>Интервал 95%</th></tr></thead><tbody id="native"></tbody></table></div>
<p class="small info">В этих строках из потери указанного метода вычитается потеря CatBoost с нативными категориями там, где они есть. Все три интервала описательные, без поправки на множественные сравнения.</p>
<p class="small" id="nativeTime"></p>
<details open><summary>Размер внешнего обучения и среднее Δ Log Loss</summary>
<div class="wrap"><table><thead><tr><th>Группа</th><th>Задач</th><th>CatBoost</th><th>LightGBM</th><th>XGBoost</th><th>PairedTableBoost</th></tr></thead><tbody id="strata"></tbody></table></div>
<p class="small info">Группу задаёт среднее число обучающих строк за три разбиения. Выберите разность, чтобы увидеть задачи группы и описательный 95% интервал. Эти срезы не меняют первичную проверку.</p></details>
</section>
<section id="tasks">
<div class="flex"><div><div class="tag">131 · Вклад отдельных источников</div><h2>Где меняется результат</h2></div>
<a class="small" href="#main">К первичным сравнениям ↑</a></div>
<div class="line" style="margin-top:12px">
<label>Сравнение<select id="comp" onchange="chooseContrast(Number(this.value))"></select></label>
<label>Сортировка<select id="order" onchange="sortTasks()"><option value="delta">От выигрыша к проигрышу</option><option value="influence">По влиянию на среднее</option><option value="name">По названию</option><option value="size">По размеру обучения</option></select></label>
<label>Задача<select id="where" onchange="pick(this.value)"></select></label></div>
<div class="stats" id="stats"></div>
<p class="lead" id="contrast"></p>
<div class="grid">
<div class="scroller"><table><thead><tr><th>Задача</th><th class="hide">Обучение</th><th class="plot">← меньше Δ · больше Δ →</th><th>Δ</th></tr></thead><tbody id="rows"></tbody></table></div>
<aside id="focus" aria-live="polite"></aside>
</div>
<p class="small info">Выберите название задачи для оценки влияния. Отрицательное Δ означает меньшую потерю у первого метода. В столбце обучения показано среднее число строк внешней обучающей части, округлённое до целого. Исключение меняет только описательное среднее. Интервалы и критерии сохраняют исходный набор задач.</p>
</section>
<section class="audit" id="audit">
<div class="tag">132 · Повторное обучение на одном внешнем разбиении</div>
<h2>Насколько компактны и устойчивы объяснения</h2>
<p class="lead" id="auditVerdict"></p>
<div class="wrap"><table><thead><tr><th>Соперник</th><th>Компактность</th><th>Устойчивость</th><th>Маскирование</th><th>Выполнено</th></tr></thead><tbody id="limits"></tbody></table></div>
<div class="note">В ячейках — <b>верхняя граница возможного ухудшения</b> в процентных пунктах. Условие выполнено только при границе строго ниже +3 п. п. Поправка Бонферрони применяется отдельно к девяти сравнениям с библиотеками и к трём внутренним при семейном уровне 95%. Нужны все условия внутри соответствующей семьи. Непрохождение проверки оставляет вопрос открытым. Выберите ячейку, чтобы перейти к подробностям.</div>
<div class="line" style="margin-top:16px">
<label>Показатель<select id="metric" onchange="explain()"><option value="top3">Устойчивость ведущей тройки</option><option value="fraction90">Компактность объяснения</option><option value="mask_win">Маскирование</option></select></label>
<label>Соперник<select id="ref" onchange="explain()"></select></label></div>
<div id="explain" aria-live="polite"></div>
<details><summary>Разности по 20 задачам в процентных пунктах</summary>
<div class="wrap"><table><thead><tr><th>Задача</th><th>AdaptiveTableBoost</th><th>Соперник</th><th class="plot">← лучше · хуже →</th><th>Ухудшение</th></tr></thead><tbody id="breakdown"></tbody></table></div></details>
<details><summary>Какие объяснения и строки проверены</summary>
<p class="lead">Один внешний разрез 131011 и два семени внутреннего подбора и обучения, 131011 и 131014. Используем первые 32 тестовые строки. Все 20 задач имеют минимум четыре исходных поля. Такая проверка не измеряет устойчивость при смене внешнего разбиения.</p>
<p class="small">Все пять моделей объясняются одной процедурой перестановок. Одно поле включает все его индикаторы. Использованы четыре общие опоры и 32 пути добавления полей. Для обеих собственных моделей встроенное разложение логита проверено отдельно. Совпадение суммы вкладов с логитом не гарантирует устойчивости ранжирования. Маскирование может порождать маловероятные сочетания полей и не даёт причинной интерпретации.</p></details>
<details><summary>Проверка встроенного разложения логита</summary>
<p class="lead" id="exact"></p>
<div class="wrap"><table><thead><tr><th>Метод</th><th>Устойчивость, перестановки</th><th>Устойчивость, встроенная</th><th>Перестановки, L1</th><th>Сумма по столбцам, L1</th></tr></thead><tbody id="exactRows"></tbody></table></div>
<p class="small info">Оценка L1 — сумма абсолютных расхождений с прямыми групповыми вкладами, делённая на сумму модулей этих вкладов. Суммирование вкладов отдельных индикаторов может отличаться от расчёта целым полем. Эти результаты не участвуют в проверке порога 3 п. п.</p>
</details>
</section>
<section><h3>Границы вывода</h3>
<p class="lead">Панель собрана вручную из открытых источников. Часть бинарных меток получена порогами. Результат ограничен выбранными задачами, метками и процедурами подбора. Интервалы предполагают независимость источников. Во внешнем разрезе связанные объекты сохраняются вместе по правилам каждой таблицы, во внутреннем группируются только одинаковые числовые профили. Фиксация протоколов локальная.</p>
<p class="small">В 131 использованы семена 131011–131013. На 20 задачах проведено 300 основных подгонок и 57 дополнительных с нативными категориями. Каждая подгонка включает подбор и повторное обучение. Оценки по размерам обучения и нативным категориям не входят в первичную проверку.</p></section>
<footer><a href="../118/Benchmark.html">118–119 · Предыдущая панель</a>
<a href="../../research/holdout131/plan.md">План 131</a><a href="../../research/holdout131/sources.md">Источники</a>
<a href="tasks.csv">Задачи 131</a><a href="effects.csv">Интервалы 131</a><a href="native.csv">Категории</a>
<a href="../../research/audit132/plan.md">План 132</a><a href="../132/effects.csv">Границы 132</a></footer>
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
const pair=v=>v.wins+' / '+v.losses+(v.ties?' · '+v.ties+' нич.':'');
const ci=v=>'['+sig(v.low,6)+'…'+sig(v.high,6)+']';
const model={adaptive:'AdaptiveTableBoost',paired:'PairedTableBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',catboost_native:'CatBoost, категории',catboost_native_if_categorical:'CatBoost, смешанный режим'};
const refs=['catboost','lightgbm','xgboost','paired'];
const metrics={
 fraction90:'Минимальная доля исходных полей, покрывающих 90% суммы абсолютных вкладов. Чем меньше, тем компактнее объяснение.',
 top3:'Число совпавших полей среди трёх ведущих при повторном обучении, делённое на три. Чем выше, тем стабильнее тройка.',
 mask_win:'Доля побед ведущей тройки над случайной по модулю изменения логита после замены значений. По 16 случайных троек на каждую из четырёх резервных строк. Ничья даёт половину балла.'
};
const stat=(key,v)=>'<div>'+key+'<strong>'+v+'</strong></div>';
const primary=refs.map(k=>D.comps.findIndex(c=>c.summary.reference===k&&c.summary.family));
const indexes=D.comps.map((_,i)=>i);
const native=indexes.filter(i=>['categorical','all'].includes(D.comps[i].summary.group));
const strata=group=>refs.map(k=>D.comps.findIndex(c=>c.summary.reference===k&&c.summary.group===group));
const byIndex=[...primary,...native,...strata('small'),...strata('large')];
const names=v=>{
 const g={small:'≤ 2 000 строк',large:'> 2 000 строк',categorical:'19 задач с категориями',all:'Все 20 задач'};
 if(v.group==='categorical')return g[v.group]+' · '+model[v.model]+' − нативный CatBoost';
 if(v.group==='all')return '20 задач · AdaptiveTableBoost − CatBoost с категориями, где они есть';
 return (v.group?g[v.group]:'20 задач')+' · '+model[v.reference];
};
const exp=(k,m)=>D.effects.find(r=>r.competitor===k&&r.metric===m);
const avg=(k,m)=>D.summary.find(r=>r.model===k)[m];
let selected,data;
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
 const adaptive=D.means.find(r=>r.model==='adaptive');
 const entries=primary.map(i=>D.comps[i].summary);
 const main=entries.filter(r=>r.family==='libraries');
 const paired=entries.find(r=>r.reference==='paired');
 const overall=main.every(r=>r.confirmed);
 const third=k=>Object.values(D.tasks).flatMap(r=>r[k].third);
 const average=v=>v.reduce((a,b)=>a+b,0)/v.length;
 show('weightNote','Средний вес третьей траектории в 60 подгонках у AdaptiveTableBoost равен '+pct(average(third('adaptive')))+', у PairedTableBoost — '+pct(average(third('paired')))+'. Это доля веса при объединении логитов. Она не показывает, насколько изменилась бы потеря без этой траектории.');
 const lower=main.filter(r=>r.delta<0).length;
 const nativeChecks=native.map(i=>D.comps[i].summary).filter(r=>r.model==='adaptive');
 const uncertainNative=nativeChecks.every(r=>r.low<=0&&r.high>=0);
 const caveat=paired.low<=0&&paired.high>=0&&uncertainNative?' Интервалы в сравнении с PairedTableBoost и в обоих дополнительных сравнениях с нативным CatBoost включают ноль.':'';
 show('verdict','На общей числовой матрице <strong>преимущество AdaptiveTableBoost по средней Log Loss над тремя библиотеками '+(overall?'подтверждено':'не подтверждено')+'</strong> на этой панели.'+caveat);
 const failures=main.filter(r=>!r.confirmed).map(r=>model[r.reference]+' ('+[!r.upper_negative?'верхняя граница ≥ 0':'',!r.loo_negative?'среднее без одной задачи ≥ 0':''].filter(Boolean).join(', ')+')');
 const testNote=failures.length?'Преимущество не подтверждено в сравнениях с '+failures.join(', ')+'. ':'Оба условия выполнены для всех библиотек. ';
 const reduction=main.map(r=>r.reduction);
 const size=lower===3?'Снижение по отношению средних составляет от '+pct(Math.min(...reduction))+' до '+pct(Math.max(...reduction))+'. ':'';
 const threshold=main.every(r=>r.upper_1pct>=0)?'Снижение более чем на 1% не подтверждено ни в одной паре. ':'';
 show('stability',testNote+size+threshold+'В отдельном сравнении с <b>PairedTableBoost</b> '+(paired.confirmed?'выполнены оба условия':'преимущество не подтверждено')+'.');
 show('scale',entries.map(r=>'<tr><td>'+model[r.reference]+'</td><td>'+pct(r.reduction)+'</td>'+['median','trimmed20','loo_high','upper_1pct'].map(k=>'<td class="n">'+sig(r[k],6)+'</td>').join('')+'</tr>').join(''));
 const peak=Math.max(1e-14,...entries.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1.07;
 const pos=d=>50+50*d/peak;
 show('top','<div>Средняя Log Loss<b>'+fmt(adaptive.logloss,6)+'</b></div><div>Средний ранг из 5<b>'+fmt(adaptive.rank,2)+'</b></div><div>Преимущество в 131<b>'+entries.filter(r=>r.family==='libraries'&&r.confirmed).length+' из 3</b></div><div>Условия 132 с библиотеками<b>'+D.effects.filter(r=>r.family==='libraries'&&r.pass_3pp).length+' из 9</b></div>');
 show('forest',entries.map((r,j)=>'<tr><td>'+link(primary[j],model[r.reference])+'</td><td>'+pair(r)+'</td><td class="plot"><div class="bar"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><em class="'+cls(r.delta)+'" style="left:'+pos(r.delta)+'%"></em></div></td><td class="n">'+sig(r.delta,6)+'</td><td class="n">'+ci(r)+'</td><td>'+pct(r.level,r.family==='libraries'?2:0)+'</td><td>'+badge(r.confirmed?'Да':'Нет',r.confirmed)+'</td></tr>').join(''));
 show('native',native.map(i=>{
  const r=D.comps[i].summary;
  return '<tr><td>'+link(i,model[r.model]+(r.group==='all'?' · вся панель':' · категории'))+'</td><td>'+r.tasks+'</td><td>'+pair(r)+'</td><td class="n">'+sig(r.delta,6)+'</td><td class="n">'+ci(r)+'</td></tr>';
 }).join(''));
 show('strata',['small','large'].map(g=>{
  const ids=strata(g);
  return '<tr><td>'+(g==='small'?'До 2 000 строк':'Более 2 000 строк')+'</td><td>'+D.comps[ids[0]].summary.tasks+'</td>'+
  ids.map(i=>{const d=D.comps[i].summary.delta;return '<td><button class="pick '+cls(d)+'" onclick="jump('+i+')">'+sig(d,6)+'</button></td>'}).join('')+'</tr>';
 }).join(''));
 const cat=Object.values(D.tasks).filter(v=>v.catboost_native);
 const cost=k=>fmt(cat.reduce((s,v)=>s+v[k].cpu,0)/cat.length,2)+' с';
 show('nativeTime','Среднее время CPU за подгонку на 19 задачах с категориями у AdaptiveTableBoost — '+cost('adaptive')+', у обычного CatBoost — '+cost('catboost')+', у нативного — '+cost('catboost_native')+'.');
 show('means',D.means.slice().sort((a,b)=>a.logloss-b.logloss).map(r=>'<tr'+(r.model==='adaptive'?' class="selected"':'')+'><td><strong>'+model[r.model]+'</strong></td>'+num(r.logloss)+num(r.brier)+num(r.auc)+num(r.rank,2)+num(r.cpu,3)+num(r.predict*1000,2)+'</tr>').join(''));
 show('comp',byIndex.map(i=>'<option value="'+i+'">'+names(D.comps[i].summary)+'</option>').join(''));
 const hits=family=>D.effects.filter(r=>r.family===family&&r.pass_3pp).length;
 const auditPass=hits('libraries')===9;
 const headline=auditPass?'Неухудшение относительно трёх библиотек подтверждено по выбранным показателям.':'Неухудшение относительно трёх библиотек не подтверждено.';
 show('auditVerdict','<b>'+headline+'</b> Выполнено '+hits('libraries')+' из 9 условий для библиотек и '+hits('internal')+' из 3 для PairedTableBoost. Оцениваются свойства объяснений логита. Понятность для человека не проверялась.');
 show('exact','Две собственные модели проверены отдельно. На первой строке и первой опоре перебрали все коалиции при числе изменившихся полей или столбцов до 10. Проверено '+D.checked+' из 160 случаев. Наибольшее абсолютное расхождение с перебором '+D.max_error.toExponential(2).replace('.',',')+' при допуске 10⁻⁸.');
 show('exactRows',['adaptive','paired'].map(k=>'<tr><td>'+model[k]+'</td>'+['top3','exact_top3','permutation_l1','column_l1'].map(m=>'<td>'+pct(avg(k,m))+'</td>').join('')+'</tr>').join(''));
 show('limits',refs.map(k=>{
  const rows=Object.keys(metrics).map(m=>exp(k,m));
  return '<tr><td>'+model[k]+'</td>'+rows.map(v=>'<td><button onclick="selectMetric(\''+k+'\',\''+v.metric+'\')">'+badge(sig(100*v.upper,2)+' п. п.',v.pass_3pp)+'</button></td>').join('')+'<td><b>'+rows.filter(v=>v.pass_3pp).length+' / 3</b></td></tr>';
 }).join(''));
 show('ref',refs.map(k=>'<option value="'+k+'">'+model[k]+'</option>').join(''));
 $('metric').value='top3';$('ref').value='xgboost';$('order').value='delta';
 chooseContrast(primary[0]);explain();
}
function selectMetric(k,m){
 $('ref').value=k;$('metric').value=m;explain();
 $('explain').scrollIntoView({block:'nearest'});
}
function chooseContrast(i){
 $('comp').value=String(i);
 const c=D.comps[i],r=c.summary;
 data=Object.entries(c.tasks).map(([name,key])=>{
  const a=D.tasks[name][r.model],b=D.tasks[name][key],d=a.logloss-b.logloss;
  return {name,a,b,d,impact:Math.abs(r.delta-d)/(r.tasks-1),loo:(r.tasks*r.delta-d)/(r.tasks-1)};
 });
 const level=pct(r.level,r.family==='libraries'?2:0);
 show('stats',stat('Среднее Δ',sig(r.delta,6))+stat('Медиана Δ',sig(r.median,6))+stat('Победы / поражения',pair(r))+stat('Задачи',r.tasks));
 show('contrast',model[r.model]+' − '+model[r.reference]+'. '+(r.family==='libraries'?'Первичный':r.family==='internal'?'Внутренний':'Описательный')+' интервал '+level+' <b>'+ci(r)+'</b>. При исключении одной задачи среднее меняется от '+sig(r.loo_low,6)+' до '+sig(r.loo_high,6)+'. Число задач с ростом потери более чем на 0,01 — '+r.harm_01+' из '+r.tasks+'.');
 show('where',Object.keys(c.tasks).sort().map(t=>'<option value="'+t+'">'+t+'</option>').join(''));
 if(!c.tasks[selected])selected=data.reduce((a,b)=>a.impact>b.impact?a:b).name;
 sortTasks();
}
function sortTasks(){
 const sorts={delta:(a,b)=>a.d-b.d,name:(a,b)=>a.name.localeCompare(b.name),size:(a,b)=>b.a.n_train-a.a.n_train,influence:(a,b)=>b.impact-a.impact};
 data.sort(sorts[$('order').value]);pick(selected);
}
function pick(name){
 selected=name;$('where').value=name;
 const peak=Math.max(1e-14,...data.map(r=>Math.abs(r.d)));
 show('rows',data.map(r=>'<tr data-task="'+r.name+'"'+(r.name===name?' class="selected"':'')+'><td><button class="pick" aria-pressed="'+(r.name===name)+'" onclick="pick(\''+r.name+'\')">'+r.name+'</button></td><td class="hide">'+Math.round(r.a.n_train)+'</td><td class="plot">'+bar(r.d,peak)+'</td><td class="n '+cls(r.d)+'">'+sig(r.d,6)+'</td></tr>').join(''));
 const r=data.find(v=>v.name===name),a=r.a,b=r.b;
 const line=(k,title,d=6)=>'<tr><td>'+title+'</td>'+num(a[k],d)+num(b[k],d)+'</tr>';
 const methods=['adaptive','paired','catboost','lightgbm','xgboost','catboost_native'];
 const full=methods.map(k=>D.tasks[name][k]).filter(Boolean).sort((a,b)=>a.logloss-b.logloss);
 const splits=D.seeds.map((s,i)=>{
  const d=a.losses[i]-b.losses[i];
  return '<tr data-seed="'+s+'"><td>'+s+'</td><td>'+D.tasks[name].adaptive.sizes[i]+'</td><td class="n '+cls(d)+'">'+sig(d,6)+'</td><td>'+pct(D.tasks[name].adaptive.third[i],1)+'</td><td>'+pct(D.tasks[name].paired.third[i],1)+'</td></tr>';
 }).join('');
 show('focus','<div class="tag">Выбранная задача</div><h3>'+name+'</h3>'+
 '<div class="outcome">'+D.targets[name]+'</div><div class="small">'+a.groups+' исх. полей · '+a.categorical+' категориальных · '+Math.round(a.n_test)+' тестовых строк в среднем</div>'+
 '<div class="small">'+D.notes[name]+'</div>'+
 '<p>'+model[a.model]+' (A) и '+model[b.model]+' (B)</p>'+
 '<table><thead><tr><th>Метрика</th><th>A</th><th>B</th></tr></thead><tbody>'+line('logloss','Log Loss')+line('brier','Brier')+line('auc','AUC')+line('cpu','CPU, с',3)+'</tbody></table>'+
 '<p>Разность на задаче <strong class="'+cls(r.d)+'">'+sig(r.d,6)+'</strong>. Без неё среднее Δ равно <strong>'+sig(r.loo,6)+'</strong>.</p>'+
 '<details><summary>Три разбиения и вес третьей траектории</summary><div class="wrap"><table><thead><tr><th>Семя</th><th>Обуч.</th><th>Δ A − B</th><th>Adaptive</th><th>Paired</th></tr></thead><tbody>'+splits+'</tbody></table></div>'+
 '<p class="small">Δ Log Loss относится к выбранной паре. Два последних столбца всегда показывают вес третьей траектории у AdaptiveTableBoost и PairedTableBoost. Разбиения одной задачи зависимы.</p></details>'+
 '<details><summary>Все методы на этой задаче</summary><table>'+full.map(m=>'<tr><td>'+model[m.model]+'</td>'+num(m.logloss)+'</tr>').join('')+'</table></details>');
}
function explain(){
 const m=$('metric').value,k=$('ref').value,r=exp(k,m);
 const list=Object.entries(D.audit).map(([name,record])=>{
  const a=record.adaptive[m],b=record[k][m];
  return {name,a,b,d:(m==='fraction90'?1:-1)*(a-b)};
 }).sort((a,b)=>a.d-b.d);
 const peak=Math.max(1e-14,...list.map(v=>Math.abs(v.d)));
 show('explain','<div class="stats">'+stat('AdaptiveTableBoost',pct(avg('adaptive',m)))+stat(model[k],pct(avg(k,m)))+stat('Среднее ухудшение',sig(r.harm*100,2)+' п. п.')+stat('Верхняя граница',sig(r.upper*100,2)+' п. п.')+'</div>'+
 '<p class="lead">'+metrics[m]+'</p><p>'+badge(r.pass_3pp?'Условие выполнено':'Условие не выполнено',r.pass_3pp)+' Лучше на '+r.better+' задачах, хуже на '+r.worse+'. Наибольшее ухудшение у <b>'+r.worst+'</b> ('+sig(r.worst_harm*100,2)+' п. п.).</p>'+
 '<p class="small info">Положительное ухудшение означает менее благоприятный результат AdaptiveTableBoost. Для устойчивости и маскирования из оценки соперника вычитается оценка AdaptiveTableBoost, для компактности порядок обратный.</p>');
 show('breakdown',list.map(r=>'<tr data-task="'+r.name+'"><td>'+r.name+'</td><td>'+pct(r.a)+'</td><td>'+pct(r.b)+'</td><td class="plot">'+bar(r.d,peak)+'</td><td class="n '+cls(r.d)+'">'+sig(100*r.d,2)+'</td></tr>').join(''));
}
overview();
</script></body></html>"""


if __name__ == "__main__":
    main()
