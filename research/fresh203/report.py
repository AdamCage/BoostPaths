"""Rebuild or verify the standalone report for 203. No fitting or network calls."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.cpu202 import check
from research.joint115.verify import RESULTS, archive, require


OUTPUT = RESULTS / "203/External.html"
SOURCES = {
    "fares": ("Пассажиры в США", "Среднесуточный пассажиропоток в 2024 году вырос год к году", "пары городских рынков",
                 "https://datahub.transportation.gov/Aviation/Consumer-Airfare-Report-Table-1a-All-U-S-Airport-P/tfrh-tu9e"),
    "works": ("Авансы в Колумбии", "В договоре на работы разрешён аванс", "заказчики",
                 "https://www.datos.gov.co/d/jbjy-vk9h"),
    "towns": ("Фонды муниципалитетов", "Баланс фонда в муниципалитете Коннектикута вырос в следующем финансовом году", "муниципалитеты",
                 "https://data.ct.gov/d/ej6f-y2wf"),
    "airload": ("Авиагрузы Колумбии", "В месячной отчётности перевозчика есть груз или почта на борту", "пары аэропортов",
                 "https://www.datos.gov.co/d/djjf-g4q4"),
    "permits": ("Раздел участков", "В следующем месяце в Колумбии служба зарегистрировала хотя бы один акт о разделе участка", "муниципалитеты",
                 "https://www.datos.gov.co/d/psyr-i7bp"),
    "pvbuy": ("Солнечные установки", "Покупка нежилой солнечной установки в Нью-Йорке среди завершённых проектов", "округа",
                 "https://data.ny.gov/d/3x8r-34rs"),
    "seatrade": ("Экспорт из портов", "Экспорт оператора в портовой зоне Колумбии вырос за тот же месяц через год", "операторы",
                 "https://www.datos.gov.co/d/m2h2-5ry7"),
    "idajobs": ("Рабочие места", "В проекте штата Нью-Йорк занятость выше уровня до поддержки", "агентства",
                 "https://data.ny.gov/d/9rtk-3fkw"),
    "heliodisk": ("Солнечные пятна", "Через семь суток северный индекс пятен выше южного", "периоды с 2016 по 2024 год",
                 "https://www.sidc.be/index.php/SILSO/infosndhem"),
    "daylength": ("Вращение Земли", "Через 28 дней отклонение длительности суток положительно", "периоды с 1995 по 2024 год",
                 "https://datacenter.iers.org/versionMetadata.php?filename=latestVersionMeta%2F234_EOP_C04_20.62-NOW234.txt"),
    "tidalres": ("Прилив в Сан-Франциско", "Через шесть часов уровень воды выше астрономического прогноза. В валидации 14 отрицательных примеров", "периоды 2023 года",
                 "https://www.tidesandcurrents.noaa.gov/stationhome.html?id=9414290"),
    "snowgain": ("Вода в снеге", "Водный эквивалент снега в Колорадо растёт с завтрашнего дня на послезавтрашний", "периоды с 2005 по 2024 год",
                 "https://wcc.sc.egov.usda.gov/nwcc/site?sitenum=663"),
    "turbidity": ("Мутность воды", "На следующий день медиана мутности воды в реке Уилламетт больше текущей", "периоды с 2009 по 2024 год",
                 "https://waterdata.usgs.gov/usa/nwis/uv?site_no=14211720"),
    "nosun": ("Солнечный свет в Вене", "Через двое суток зарегистрировано ноль часов солнечного сияния", "периоды с 2000 по 2024 год",
                 "https://data.hub.geosphere.at/de/dataset/klima-v2-1d"),
    "fifth": ("Бейсбол", "После пяти полных иннингов определяем будущую победу хозяев", "даты матчей 2016–2019",
                 "https://www.retrosheet.org/gamelogs/index.html"),
    "defend": ("Крикет", "В Индийской премьер-лиге побеждает команда, отбивавшая первой", "даты матчей 2008–2025",
                 "https://cricsheet.org/downloads/"),
    "airlinks": ("Авиарейсы Британии", "Связка пункта назначения, аэропорта, перевозчика и вида обслуживания из 2023 года сохранилась в отчёте 2024 года", "страна и пункт назначения",
                 "https://www.caa.co.uk/data-and-analysis/uk-aviation-market/flight-punctuality/uk-flight-punctuality-statistics/2023/"),
    "railchange": ("Пересадки на станциях", "Расчётное число пересадок на британской железнодорожной станции положительно", "главный корреспондирующий пункт",
                 "https://dataportal.orr.gov.uk/statistics/usage/estimates-of-station-usage/table-1410-passenger-entries-and-exits-and-interchanges-by-station-1/"),
    "melcycle": ("Здания Мельбурна", "В здании указано место для велосипедов", "кварталы и базовые объекты",
                 "https://data.melbourne.vic.gov.au/explore/dataset/buildings-with-name-age-size-accessibility-and-bicycle-facilities/information/"),
    "terrace": ("Террасы Мадрида", "Открытая терраса получила сезонное разрешение", "кварталы, помещения и адресные узлы",
                 "https://datos.madrid.es/dataset/209548-0-censo-locales-historico/downloads"),
    "screenkeep": ("Кинотеатры Франции", "Номер разрешения из реестра 2019 года сохранился в 2025 году", "коммуны",
                 "https://www.data.gouv.fr/datasets/liste-des-etablissements-cinematographiques-actifs-1"),
    "minterms": ("Закупки Парижа", "Указанная минимальная сумма договора без налога положительна", "организации",
                 "https://opendata.paris.fr/explore/assets/liste-des-marches-de-la-collectivite-parisienne/"),
    "civicdone": ("Городские проекты", "Операция по проекту бюджета Парижа получила отметку о завершении", "проекты",
                 "https://opendata.paris.fr/explore/assets/budget-participatif_operations-projets-gagnants-realisations/"),
    "streetsite": ("Работы в Париже", "Заявленная площадка затрагивает проезжую часть", "стройки и заявки",
                 "https://opendata.paris.fr/explore/assets/historique-chantiers-a-paris-en-2024/"),
    "rackroof": ("Крытые велопарковки", "На велопарковке Иль-де-Франс указано укрытие", "коммуны",
                 "https://data.iledefrance-mobilites.fr/explore/dataset/stationnement-velo-en-ile-de-france/information/"),
}


def _sign(w, l):
    n = w + l
    return min(1., 2*sum(comb(n, k) for k in range(min(w, l)+1))/2**n)


def _path(row, name):
    """Count search time and the refits of the current validation winners."""
    trials = row["search"][name]["trials"]
    clock = row["cpu"]["ledger"][name]["clock"]
    live, path, total = [], [], 0
    for i, (candidate, tm) in enumerate(zip(trials, clock, strict=True)):
        total += tm["search_ns"]
        live.append(i)
        live.sort(key=lambda j: (trials[j]["loss"], j))
        live = live[:6]
        path.append((total+sum(clock[j]["refit_ns"] for j in live))/1e9)
    return path


def payload():
    cfg, points, detail = check.audit(203)
    panels = cfg["panels"]
    require(set(panels["all"]) == set(SOURCES), "Missing task")
    budgets = {(r["task"], r["seed"], r["model"]): dict(r) for r in detail}
    for r in archive(203, 2*len(SOURCES)):
        for m in check.LIBS:
            entry = budgets[r["task"], r["seed"], m]
            entry["path"] = _path(r, m)
            require(entry["path"][-1] == entry["counted"], "CPU ledger")
    views = {}
    for phase in check.PHASES:
        values = {(r["task"], r["model"]): r for r in points if r["phase"] == phase}
        data, means, effects = {}, {}, []
        for t, info in cfg["data"].items():
            block = next(b for b in panels if b != "all" and t in panels[b])
            data[t] = dict(label=SOURCES[t], block=block, train=info["n_train"], test=info["n_test"],
                           valid=info["n_valid"], groups=info["groups"], columns=info["features"],
                           positives=info["test_positives"], models={m: values[t, m] for m in check.MODELS},
                           kept=[cfg["train"][t][str(s)]["retained"] for s in check.SEEDS])
        for p, tasks in panels.items():
            means[p] = {m: check.pooled([values[t, m] for t in tasks], model=m, phase=phase)
                        for m in check.MODELS}
            for e in check.contrast(values, tasks, [("aligned", m) for m in check.LIBS], p):
                m, k = e["rival"], e["metric"]
                direction = -1 if k in ("top3", "mask_win") else 1
                e["median"] = median(direction*(values[t, "aligned"][k]-values[t, m][k]) for t in tasks)
                e["sign"] = _sign(e["wins"], e["losses"])
                effects.append(e)
        views[phase] = dict(tasks=data, means=means, effects=effects, panels=panels)
    headline = [r for r in views["tuned"]["effects"] if r["panel"] == "all" and r["metric"] == "logloss"]
    require(len(headline) == 3 and all(r["delta"] < 0 < r["high"] for r in headline),
            "Recheck the headline against the full tuned intervals")
    require(all(b["met"] for b in budgets.values()), "Recheck the budget claim")
    return dict(views=views, budget=list(budgets.values()))


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Внешняя проверка на 25 источниках · BoostPaths</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e35;--muted:#4b6469;--line:#d5dfdb;--green:#006664;--red:#a4351d;--gold:#ffdf92;--pale:#e8f4f4}
body{margin:0;color:var(--ink);background:#f1f5f8;font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#172d46;color:white;border-top:5px solid #6dd4d8}
main,.wrap{max-width:1180px;margin:auto;padding:28px clamp(14px,4vw,48px)}
.wrap{padding-top:32px;padding-bottom:38px}
p,h1,h2,h3{margin:0}
h1{text-wrap:balance;font-size:clamp(29px,4vw,48px);letter-spacing:-.04em;line-height:1.12;max-width:810px;margin:14px 0}
h2{font-size:clamp(20px,3vw,26px);line-height:1.3;letter-spacing:-.025em;margin-bottom:8px}
h3{font-size:18px;margin:18px 0 7px}
.kicker,label,.eyebrow{font-size:12px;letter-spacing:.115em;text-transform:uppercase;font-weight:750}
.kicker{color:#a7e8d4;display:flex;gap:12px;align-items:center}
.intro{max-width:820px;color:#dfedea;font-size:17px;text-wrap:pretty}
.key{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:24px}
.key div{border-top:1px solid #557278;padding-top:10px;font-size:14px;color:#dfedea}
.key b{display:block;color:var(--gold);font-size:27px;font-weight:650}
.controls,section{background:white;border:1px solid var(--line);border-radius:16px;padding:clamp(14px,2.4vw,26px);margin-bottom:18px}
.controls{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;background:var(--pale)}
select{display:block;width:100%;margin-top:5px;padding:10px 6px;border:1px solid #91ada6;background:white;color:var(--ink);border-radius:7px;font:550 16px system-ui}
label{color:var(--muted);min-width:0}
summary,button,select{cursor:pointer}
:focus-visible{outline:3px solid #aa5700;outline-offset:3px}
small,.hint,caption,.note{color:var(--muted);font-size:14px}
.note{border-left:3px solid #388577;background:var(--pale);padding:11px 14px;margin:15px 0 0}
#overview{font-size:17px;font-weight:600;margin:10px 0}
.forest,.task,.axis{display:grid;grid-template-columns:minmax(135px,1.05fr) minmax(160px,2fr) minmax(190px,1.2fr);gap:14px;align-items:center}
.forest{background:white;border:1px solid transparent;border-top-color:var(--line);width:100%;padding:11px 9px;color:inherit;text-align:left;font:inherit;font-variant-numeric:tabular-nums}
.forest[aria-pressed=true]{background:var(--pale);border:1px solid #529d90;border-radius:8px}
.forest:hover,summary:hover{background:#f0f7f5}
.nums{text-align:right;font-size:14px}
.nums small{display:block;font-size:13px}
.plot{position:relative;height:32px;display:block;background:linear-gradient(to right,#f0f7f5 50%,#faf4ef 50%)}
.plot:before,.limit{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #566e73}
.limit{border-left:2px dashed #956107}
.line,.band{position:absolute;height:4px;top:14px;background:currentColor}
.band{height:12px;top:10px;border-radius:3px}
.line:after,.line:before{content:"";position:absolute;height:14px;top:-5px;border-right:2px solid currentColor}
.line:after{right:0}
.line.one:before{display:none}
.dot{position:absolute;height:13px;width:13px;top:9px;transform:translateX(-50%);background:currentColor;border-radius:50%;box-shadow:0 0 0 2px white}
.good{color:var(--green)}.bad{color:var(--red)}
.axis{font-size:13px;color:var(--muted);padding:6px 9px}
.axis span:nth-child(2){display:flex;justify-content:space-between}
details{border-top:1px solid var(--line)}
summary{padding:11px 4px;font-weight:620}
.task{list-style:none;padding:11px 9px;font-size:15px}
.task::-webkit-details-marker{display:none}
.task strong:before{content:"＋";color:var(--green);margin-right:6px}
details[open]>.task strong:before{content:"−"}
.inside{padding:12px clamp(8px,2vw,24px) 20px;background:#f6faf8}
.inside p+p,details p+p{margin-top:7px}
.scroll{overflow:auto;margin:10px 0 7px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;text-align:right}
caption{text-align:left;padding-bottom:6px;white-space:normal}
.field{display:none}
td,th{padding:9px 10px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#fff}
tbody tr:first-child,tbody tr:first-child th{background:#e2f1ed}
thead{color:var(--muted)}
td.pick,th.pick{box-shadow:inset 0 -2px #53897c}
footer{padding:0 0 20px;color:var(--muted);font-size:14px}
@media(max-width:930px){
.controls{grid-template-columns:1fr 1.25fr 1fr}
select{font-size:15px}
}
@media screen and (max-width:800px){
.scroll{overflow:visible}
table,tbody,caption{display:block;width:100%}
thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
tbody{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,274px),1fr));gap:10px}
tbody tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border:1px solid var(--line);border-radius:8px;overflow:hidden;background:white}
tbody th:first-child{position:static;grid-column:1/-1;background:var(--pale)}
tbody td,tbody th{padding:5px 8px;white-space:normal;text-align:left;border:none}
tbody td{overflow-wrap:anywhere;font-weight:600}
.field{display:block;font-size:13px;font-weight:400;color:var(--muted)}
}
@media(max-width:750px){
.controls{grid-template-columns:1fr;gap:10px}
.forest,.task,.axis{grid-template-columns:1fr auto;gap:4px 8px}
.plot,.axis span:nth-child(2){grid-column:1/-1;grid-row:2}
.axis span:nth-child(3){text-align:right}
.nums{font-size:13px}.nums small{font-size:12px}
.key{gap:12px}.key b{font-size:22px}.key div{font-size:13px}
.forest,.task{padding:10px 4px}.task strong{overflow-wrap:anywhere}
.forest .nums{max-width:172px}
}
@media(max-width:460px){
.kicker{font-size:11px;letter-spacing:.065em;gap:8px}
.kicker svg{flex-shrink:0}
.key{grid-template-columns:1fr}
.key div{display:flex;align-items:center;gap:12px;padding-top:5px}
.key b{min-width:66px}
.forest,.task{grid-template-columns:1fr}
.forest .nums,.task .nums{text-align:left;max-width:none}
.nums small{display:inline;padding-left:9px}
}
@media print{body{background:white}header{background:white;color:var(--ink)}.key b,.key div,.intro,.kicker{color:var(--ink)}.plot{print-color-adjust:exact}section{break-inside:auto}.forest,.task,table{break-inside:avoid}.scroll{overflow:visible}table{font-size:10px}td,th{padding:4px}}
.task strong small{display:block;color:var(--muted);font:400 12px/1.5 system-ui}
.dim{background:transparent;color:inherit;font:inherit;font-size:14px;display:grid;grid-template-columns:1fr 2fr 130px;gap:12px;padding:8px 4px;align-items:center;text-align:left;width:100%;border:0;border-bottom:1px solid var(--line);cursor:pointer}
.dim:hover{background:var(--pale)}
.dim i{display:block;background:#b4d7db;height:12px;border-radius:4px;overflow:hidden}
.dim i i{background:#275477;border-radius:0}
.dim span:last-child{text-align:right}
@media(max-width:680px){.dim{grid-template-columns:1fr auto;gap:6px}.dim span:nth-child(2){grid-row:2;grid-column:1/-1}.dim span:last-child{grid-row:1;grid-column:2}}
@media(max-width:410px){.dim{font-size:13px}.dim span:last-child{max-width:118px}}
.phase{grid-column:1/-1;display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.phase button{border:1px solid #6c8c95;background:white;color:#1b4051;border-radius:8px;padding:10px 14px;font:600 15px system-ui;cursor:pointer}
.phase button[aria-pressed=true]{background:#11465d;color:white}
.phase p{flex:1 1 270px;margin:0 6px}
.source{display:inline-block;margin-left:6px;color:#045471}
.spend{display:grid;grid-template-columns:125px minmax(100px,1fr) 158px;align-items:center;font-size:14px;gap:14px;padding:12px 0;border-top:1px solid var(--line)}
.spend small{display:block;color:var(--muted);font-size:13px}
.spent{position:relative;display:block;height:19px;background:#edf1f3;border-radius:3px}
.spent i{height:100%;display:block;background:#254e70;border-radius:3px}
.spent b{position:absolute;height:135%;top:-17%;border-left:2px solid #9a460b}
.timeline{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.timeline div{background:#edf3f6;color:#193e59;padding:12px;border-radius:8px;min-width:0}
.timeline svg{width:100%;height:90px;display:block;margin:10px 0}
#cap{margin:12px 0}
#cap select{max-width:380px}
.zone{margin-top:8px}
.zone span{display:inline-block;padding:6px 9px;margin:3px;border:1px solid #b1c7d0;border-radius:6px}
@media(max-width:680px){.spend{grid-template-columns:1fr auto;gap:7px}.spent{grid-row:2;grid-column:1/-1}.timeline{grid-template-columns:1fr}}
@media(max-width:490px){.phase button{width:100%}.phase p{margin:0}}
</style></head>
<body>
<header><div class="wrap">
<div class="kicker"><svg aria-hidden="true" width="36" height="28" viewBox="0 0 36 28"><path d="M4 23V5H32M17 5v18M17 14h15" stroke="#90d5bb" stroke-width="2" fill="none"/><g fill="#ffdf92"><circle cx="4" cy="23" r="3"/><circle cx="32" cy="5" r="3"/><circle cx="32" cy="14" r="3"/><circle cx="17" cy="23" r="3"/></g></svg>BoostPaths · Внешняя проверка 203</div>
<h1>Как меняется результат при настройке бустингов</h1>
<p class="intro">AlignedRouteBoost против CatBoost, LightGBM и XGBoost на 25 новых источниках. <span id="conclusion"></span></p>
<div class="key" id="key"></div></div></header>
<main>
<noscript>Для просмотра включите JavaScript. Соединение с интернетом не требуется.</noscript>
<div class="controls">
<div class="phase" role="group" aria-label="Режим сравнения">
<button id="tuned" aria-pressed="true">С настройкой · tuned</button>
<button id="fixed" aria-pressed="false">Фиксированные · fixed</button>
<p id="which" class="hint" aria-live="polite"></p></div>
<label>Источники<select id="panel"><option value="all">Все 25 источников</option><option value="markets">Америка · 8</option><option value="measure">Измерения и спорт · 8</option><option value="catalog">Европа и Австралия · 9</option></select></label>
<label>Показатель<select id="metric"><option value="logloss">Log loss</option><option value="fraction90">Доля полей для 90% вклада</option><option value="top3">Устойчивость тройки</option><option value="mask_win">Маскирование</option></select></label>
<label>Соперник<select id="rival"><option value="catboost">CatBoost</option><option value="lightgbm">LightGBM</option><option value="xgboost">XGBoost</option></select></label>
</div>
<section aria-labelledby="fh"><h2 id="fh">Парные различия по источникам</h2>
<p id="overview" aria-live="polite"></p><p id="definition" class="hint"></p>
<div id="forest"></div><p id="bounds" class="note"></p>
</section>
<section aria-labelledby="mh"><h2 id="mh">Четыре модели на выбранных данных</h2>
<p class="hint">Каждый источник имеет одинаковый вес. «Основная» обозначает AlignedRouteBoost. Ранг определяется по log loss.</p>
<div id="models"></div>
<details><summary>Обучение, прогноз и аудит объяснений</summary><div id="exact"></div></details>
</section>
<section aria-labelledby="cpuhead"><h2 id="cpuhead">Сколько стоил поиск</h2>
<p id="cpudesc"></p>
<div id="budget"></div><p class="hint" id="floor"></p>
<details id="cpuview"><summary>Затраты по попыткам и подвыборкам</summary>
<label id="cap">Задача<select id="costTask"></select></label>
<p id="cpumethod"></p><div id="chart" class="timeline"></div><p id="chartkey" class="hint"></p>
</details>
</section>
<section aria-labelledby="wh"><h2 id="wh">Сколько полей видит модель</h2>
<p id="shape"></p><details><summary>Посмотреть размеры каждой таблицы</summary>
<p class="hint">Тёмная часть показывает исходные поля, светлая — добавочные столбцы после кодирования категорий. Объяснение объединяет все столбцы одного поля. Цифры рядом с полосой показывают число полей и столбцов, затем объём выборки. Нажмите строку, чтобы перейти к задаче.</p>
<div id="widths"></div></details></section>
<section aria-labelledby="th"><h2 id="th">Результаты по отдельным задачам</h2>
<p class="hint">Откройте строку для сравнения всех моделей. Под названием указаны общее число строк и число исходных полей. Полосы показывают разность на одном источнике, без доверительного интервала.</p>
<p class="note" id="counts"></p>
<details><summary>Какие задачи сильнее всего меняют среднюю разность</summary>
<p id="sensitivity"></p><div class="zone" id="groups"></div>
<p class="hint">Для каждой задачи в её карточке приведено среднее без неё. Исключения служат для оценки чувствительности. Первичная проверка сохраняет все задачи.</p>
</details><div id="list"></div></section>
<section aria-labelledby="ah"><h2 id="ah">Как читать результат</h2>
<details open><summary>Условия общей проверки</summary>
<p>Метод и критерии заданы в 201 до раскрытия источников разработчику. Для общего вывода в режиме tuned требуются три верхние границы разности log loss ниже нуля и затем девять верхних границ ухудшения объяснений ниже 3 процентных пунктов. Поправка Бонферрони учитывает число сравнений на каждом этапе. У каждой библиотеки должен быть выполнен план вычислений.</p>
<p id="decision"></p><p>Все разборы по группам, режим fixed, тест знаков и исключения отдельных источников описательные. Подбор задач целевой. У разных таблиц могут встречаться связанные события.</p></details>
<details><summary>Как распределяли процессорное время</summary>
<p>Две подгонки с семенами 203011 и 203014 исключают по 10% доступных внутренних обучающих профилей. Валидация, опоры и тест сохранены. Сначала усреднены оценки двух подгонок одной задачи. Основная модель обучена один раз на каждой такой подвыборке. Обе версии соперников используют одинаковые первые шесть траекторий с числовым кодированием, до 768 итераций на траекторию. У CatBoost десять ньютоновских шагов на лист. Показаны затраты исходного запуска. При воспроизведении фиксируют длину поиска.</p>
<p>В tuned для обратимых групп индикаторов обязательно пробуют также родное кодирование категорий библиотеки. Затем добавляют конфигурации до достижения бюджета или максимума в 512 попыток. Из всех вариантов оставляют шесть лучших по валидации. Их веса и длины тоже определяют без тестовых ответов. Один поток на запуск. Суммарная работа зависит от машины и ранней остановки.</p>
</details>
<details><summary>Объяснения и их ограничения</summary>
<p>Вклад исходного поля измерен в логите. Для всех моделей использованы одни и те же перестановки полей на 32 тестовых объектах и четыре опорных объекта. Для маскирования выделены ещё четыре. Устойчивость тройки — доля совпавших полей между двумя подгонками, без учёта знака. Пустые места совпадением не считаются.</p>
<p>Замена полей может создавать нереалистичные комбинации. Устойчивость и компактность не показывают, насколько объяснения понятны человеку. Разность в 3 пункта задана как рабочий допуск.</p>
</details></section>
<footer>Исследование 203 · Числа округлены для вывода. Первоисточники в раскрывающихся строках открываются по нажатию при наличии интернета. Все графики работают автономно.
<p>WDC–SILSO, Royal Observatory of Belgium · CC BY-NC 4.0 · Срез и преобразование индексов. Cricsheet · ODC-By. © Участники OpenStreetMap · ODbL.</p>
<p lang="en">The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".</p></footer>
</main>
<script type="application/json" id="payload">@@DATA@@</script>
<script>
"use strict"
const el=id=>document.getElementById(id)
const RAW=JSON.parse(el("payload").textContent)
let phase="tuned", D=RAW.views.tuned
const names={aligned:"Основная",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost"}
const models=Object.keys(names)
const info={
 logloss:"Меньше означает более точные вероятности. Порог превосходства равен нулю.",
 fraction90:"Доля полей для 90% суммы абсолютных вкладов. При нулевой сумме засчитывается 100%. Меньше означает компактнее.",
 top3:"Доля общих полей в двух тройках с наибольшими абсолютными вкладами. Выше означает устойчивее.",
 mask_win:"Как часто замена трёх главных полей сильнее меняет логит по модулю, чем замена случайной тройки. Использованы 16 случайных троек, ничья даёт полбалла. Больше означает лучше."
}
const num=(x,k=0)=>x.toLocaleString("ru-RU",{minimumFractionDigits:k,maximumFractionDigits:k})
const pct=x=>num(100*x,2)+"%"
const dx=(x,p)=>(x>0?"+":x<0?"−":"")+num(Math.abs(x)*(p?1:100),p?6:2)+(p?"":" п. п.")
const passed=D.effects.filter(e=>e.panel==="all"&&e.passed)
const pred=passed.filter(e=>e.metric==="logloss").length
const funded=RAW.budget.filter(q=>q.met).length
el("conclusion").textContent=pred<3?"У основной модели средний log loss ниже, чем у каждой из трёх библиотек с настройкой. Все три интервала разностей включают ноль. Превосходство не подтверждено, результаты по объяснениям диагностические.":passed.length!==12?"Критерий по прогнозу выполнен, но часть границ по объяснениям вышла за допуск.":funded===RAW.budget.length?"Все условия основной проверки на этой панели выполнены.":"Бюджет выполнен не везде, общий вывод сделать нельзя."
el("decision").textContent=pred===3?"Условия по прогнозу пройдены.":"Первый этап не пройден. Показатели объяснений служат для диагностики."
el("key").innerHTML=`<div><b>${pred} / 3</b>условий по log loss выполнено</div><div><b>${passed.length-pred} / 9</b>границ в допуске по объяснениям</div><div><b>${funded} / ${RAW.budget.length}</b>бюджетов библиотек выполнено</div>`
function table(data,columns,title,rival) {
 let head=columns.map(([key,label])=>`<th scope="col">${label}</th>`).join("")
 let body=models.filter(k=>data[k][columns[0][0]]!=null).map(k=>{
  const cells=columns.map(([key,label,fmt])=>`<td><span class="field" aria-hidden="true">${label}</span>${fmt(data[k][key])}</td>`).join("")
  return `<tr><th scope="row" class="${k===rival?"pick":""}">${names[k]}</th>${cells}</tr>`
 }).join("")
 return `<div tabindex="0" role="region" aria-label="${title}" class="scroll"><table><caption>${title}</caption><thead><tr><th scope="col">Модель</th>${head}</tr></thead><tbody>${body}</tbody></table></div>`
}
const measures=[
 ["logloss","Log loss ↓",x=>num(x,6)],["brier","Брайер ↓",x=>num(x,5)],["auc","AUC ↑",x=>num(x,5)],
 ["fraction90","Поля ↓",pct],["top3","Тройка ↑",pct],["mask_win","Маска ↑",pct],["rank","Ранг ↓",x=>num(x,2)]]
const costs=[["cpu","Обучение",x=>num(x,3)],["predict","Прогноз",x=>num(x,4)],["explain","Аудит вкладов",x=>num(x,4)],["paths","Эфф. путей",x=>num(x,2)]]
function extra(rows,rival) {
 return table(rows,costs,"Процессорное время в секундах за одну подгонку",rival)+
 '<p class="hint">Эффективное число путей равно единице, делённой на сумму квадратов весов. Аудит включает проверку точного разложения основной модели. Для сравнения объяснений всех моделей используются общие перестановки.</p>'
}
function signed(x){return x<0?"good":x>0?"bad":""}
function scale(max){return x=>50+46*x/(max||1)}
function axis(max,p){
 return `<div class="axis"><span>Лучше у основной</span><span><b>${dx(-max,p)}</b><b>0</b><b>${dx(max,p)}</b></span><span class="nums">Лучше у соперника</span></div>`
}
function dimensions(panel){
 const ids=D.panels[panel].slice().sort((x,y)=>D.tasks[y].columns-D.tasks[x].columns)
 const rows=ids.map(id=>D.tasks[id])
 const range=key=>num(Math.min(...rows.map(t=>t[key])))+"–"+num(Math.max(...rows.map(t=>t[key])))
 const n=rows.reduce((v,t)=>v+t.train+t.test,0)
 el("shape").textContent=`Всего строк в выбранных таблицах — ${num(n)}. На таблицу приходится ${range("groups")} исходных полей и ${range("columns")} числовых столбцов после кодирования. Каждая строка участвует только в своей задаче.`
 const max=Math.max(...Object.values(D.tasks).map(t=>t.columns))
 el("widths").innerHTML=ids.map(id=>{
  const t=D.tasks[id]
  return `<button type="button" class="dim" data-jump="${id}" aria-controls="task-${id}"><span>${t.label[0]}</span><span aria-hidden="true"><i style="width:${100*t.columns/max}%"><i style="width:${100*t.groups/t.columns}%"></i></i></span><span>${t.groups} → ${t.columns} · строк ${num(t.train+t.test)}</span></button>`
 }).join("")
}
el("widths").addEventListener("click",event=>{
 const target=event.target.closest("[data-jump]")
 if(!target)return
 const row=el("task-"+target.dataset.jump)
 row.open=true
 row.querySelector("summary").focus({preventScroll:true})
 row.scrollIntoView({block:"start"})
})
const lib=models.slice(1)
const sum=(items,key)=>items.reduce((v,r)=>v+r[key],0)
const average=(items,key)=>sum(items,key)/items.length
const blocks={measure:"Измерения и спорт",markets:"Америка",catalog:"Европа и Австралия"}
function cpu(panel,rival){
 const tuned=phase==="tuned",ids=D.panels[panel]
 const entries=RAW.budget.filter(u=>ids.includes(u.task))
 const subset=entries.filter(u=>u.model===rival)
 const target=average(subset,"budget")
 const spent=tuned?"actual":"fixed",limit=1.04*Math.max(target,...lib.map(m=>average(entries.filter(u=>u.model===m),spent)))
 const title=tuned?"Бюджет каждой библиотеки в каждом запуске не меньше времени обучения основной модели.":"В режиме fixed показаны первые шесть конфигураций на подгонку. Минимальный бюджет к ним не применяется."
 el("cpudesc").textContent=title+` Полоса показывает полное время обучения за подгонку, чёрточка — среднее основной модели (${num(target,3)} с). Всего попыток у библиотек — ${num(tuned?sum(entries,'trials'):6*entries.length)}.`
 el("budget").innerHTML=lib.map(m=>{
  const batch=entries.filter(u=>u.model===m)
  const actual=average(batch,spent)
  const n=tuned?sum(batch,"trials"):6*batch.length
  const tested=tuned?sum(batch,"native_trials"):0
  const used=tuned?sum(batch,"native_selected"):0
  return `<div class="spend"><span><b>${names[m]}</b><small>Попыток ${num(n)}</small></span><span class="spent" aria-hidden="true"><i style="width:${100*actual/limit}%"></i><b style="left:${100*target/limit}%"></b></span><span><b>${num(actual,2)} с · ×${num(actual/target,2)}</b><small>${tuned?`В зачёт ${num(average(batch,"counted"),2)} с`:"За шесть попыток"}</small></span></div>
  <div class="hint">Среднее число попыток на подгонку — ${num(n/batch.length,1)}. ${tuned?`Попыток с нативными категориями — ${num(tested)}. В итоговых шестёрках такие варианты заняли ${num(used)} мест из ${num(batch.length*6)}.`:"Общее числовое кодирование."}</div>`
 }).join("")
 const floor=subset.filter(q=>q.trials===6+Number(q.native_fields>0)).length
 el("floor").textContent=tuned?`У ${names[rival]} в ${floor} из ${subset.length} запусков хватило обязательного минимума. Всегда оценивают шесть конфигураций, а при наличии подходящих групп ещё одну с категориями. Эти попытки и последняя целая подгонка могут превысить бюджет. В зачёт входят поиск по всем попыткам и переобучение шести лучших по валидации. Полное время включает также отброшенные переобучения и накладные расходы.`:"Результат фиксированной шестёрки служит контролем чувствительности. Набор соперников и число задач сохранены."
 const last=el("costTask").value
 const sorted=ids.slice().sort((a,b)=>D.tasks[b].models.aligned.cpu-D.tasks[a].models.aligned.cpu)
 el("costTask").innerHTML=sorted.map(id=>`<option value="${id}">${D.tasks[id].label[0]}</option>`).join("")
 el("costTask").value=ids.includes(last)?last:sorted[0]
 chart()
}
function chart(){
 const rival=el("rival").value,tuned=phase==="tuned"
 const sub=RAW.budget.filter(q=>q.task===el("costTask").value&&q.model===rival).sort((a,b)=>a.seed-b.seed)
 const curves=sub.map(q=>q.path.slice(0,tuned?q.trials:6))
 const max=Math.max(...curves.flat(),...sub.map(z=>z.budget))
 const longest=Math.max(...curves.map(z=>z.length))
 const y=v=>83-76*v/max
 el("cpumethod").textContent=`${names[rival]} · Время в зачёте после каждой полной попытки`
 el("chart").innerHTML=sub.map((r,j)=>{
  const ticks=curves[j],last=ticks.length-1
  const x=i=>5+290*i/(longest-1)
  const poly=ticks.map((v,i)=>x(i)+","+y(v)).join(" ")
  return `<div><b>Семя ${r.seed}</b> · Попыток ${last+1}
  <svg aria-hidden="true" viewBox="0 0 300 90" preserveAspectRatio="none">
  <path d="M5 83H295" stroke="#7993a6"/>
  <path d="M5 ${y(r.budget)}H295" stroke="#994000" stroke-width="1.5" stroke-dasharray="4 3"/>
  <polyline points="${poly}" fill="none" stroke="#12685e" stroke-width="2.4" stroke-linejoin="round"/>
  <circle cx="${x(last)}" cy="${y(ticks[last])}" r="3.5" fill="#12685e"/></svg>
  <span>Основная ${num(r.budget,3)} с · В зачёте ${num(ticks[last],3)} с</span><br>
  <span>Полное время ${num(tuned?r.actual:r.fixed,3)} с</span>
  <p class="hint">${tuned?`Обязательных попыток ${6+Number(r.native_fields>0)}. С категориями в итоговой шестёрке ${r.native_selected}. Всего замен в исходной шестёрке ${r.novel}.`:"Использована только исходная шестёрка."}</p></div>`
 }).join("")
 el("chartkey").textContent=`Общие шкалы двух рисунков. Слева направо — от первой попытки до ${longest}-й, снизу вверх — от 0 до ${num(max,3)} с. Пунктир отмечает время обучения основной модели. При замене участника шестёрки время его повторной подгонки выходит из зачёта.`
}
el("costTask").addEventListener("change",chart)
for(const name of ["fixed","tuned"])el(name).addEventListener("click",()=>{
 phase=name
 D=RAW.views[name]
 draw()
})
function influence(tasks,chosen,f,panel){
 const n=tasks.length
 for(const u of tasks)u.without=(n*chosen.delta-u.d)/(n-1)
 const first=tasks[0],last=tasks[n-1]
 el("sensitivity").textContent=`Без задачи «${first.t.label[0]}» средняя разность составила бы ${f(first.without)}, без задачи «${last.t.label[0]}» — ${f(last.without)}. Это крайние значения при исключении по одной задаче. Двусторонний тест знаков без ничьих даёт p = ${chosen.sign<.0001?chosen.sign.toExponential(2):num(chosen.sign,4)} без поправки на число сравнений.`
 el("groups").innerHTML=panel==="all"?"Без целой группы"+Object.keys(blocks).map(k=>{
  const keep=tasks.filter(u=>u.t.block!==k)
  return `<span>${blocks[k]} · ${f(sum(keep,"d")/keep.length)}</span>`
 }).join(""):"Для оценки влияния целых групп выберите все источники."
}
function draw(){
 const panel=el("panel").value,metric=el("metric").value,rival=el("rival").value
 for(const name of ["fixed","tuned"])el(name).setAttribute("aria-pressed",phase===name)
 el("which").textContent=phase==="tuned"?"Основной режим. Библиотеки подбирают параметры, до достижения целевого времени обучения.":"Дополнительное сравнение с исходной шестёркой каждой библиотеки. В шапке остаётся основной результат."
 dimensions(panel)
 cpu(panel,rival)
 const p=metric==="logloss",direction=["mask_win","top3"].includes(metric)?-1:1, f=x=>dx(x,p)
 const effects=D.effects.filter(e=>e.panel===panel&&e.metric===metric)
 const chosen=effects.find(e=>e.rival===rival)
 const max=Math.max(p?0:.03,...effects.flatMap(e=>[Math.abs(e.delta),Math.abs(e.low||0),Math.abs(e.high)]))
 const pos=scale(max)
 el("overview").textContent=`Разность с моделью «${names[rival]}»  ${f(chosen.delta)} · Источников ${D.panels[panel].length}`
 el("definition").textContent=info[metric]+" Отрицательная разность всегда в пользу основной модели. Нажмите строку соперника для подробного сравнения."
 el("forest").innerHTML=axis(max,p)+models.slice(1).map(m=>{
  const e=effects.find(e=>e.rival===m),left=pos(p?e.low:e.delta)
  const bounds=p?`[${f(e.low)} … ${f(e.high)}]`:`верх ${f(e.high)}`
  return `<button type="button" class="forest" data-id="${m}" aria-pressed="${rival===m}"><span><b>${names[m]}</b><br><small>${e.passed?"Критерий выполнен":"Критерий не выполнен"}</small></span><span class="plot ${signed(e.delta)}" aria-hidden="true">${p?"":`<i class="limit" style="left:${pos(.03)}%"></i>`}<i class="line ${p?"":"one"}" style="left:${left}%;width:${pos(e.high)-left}%"></i><i class="dot" style="left:${pos(e.delta)}%"></i></span><span class="nums"><b>${f(e.delta)}</b><small>${bounds}</small></span></button>`
 }).join("")
 el("bounds").textContent=(p?"Точка — средняя разность потерь. Показан двусторонний парный t-интервал 98,33%. Для превосходства обе границы должны лежать левее нуля.":"От точки средней разности проведена линия до верхней односторонней t-границы 99,44%. Она должна лежать левее пунктира в +3 п. п.")+(phase==="fixed"||panel!=="all"?" Сравнение описательное.":p?" Режим основной проверки.":pred<3?" Проверка объяснений диагностическая.":" Основная проверка охватывает только три библиотеки.")
 el("models").innerHTML=table(D.means[panel],measures,"Средние по источникам · Стрелка указывает лучшее направление",rival)
 el("exact").innerHTML=extra(D.means[panel],rival)
 const tasks=D.panels[panel].map(id=>{
  const t=D.tasks[id],a=t.models.aligned[metric],b=t.models[rival][metric]
  return {id,t,a,b,d:(a-b)*direction}
 }).sort((a,b)=>a.d-b.d)
 const span=Math.max(...tasks.map(o=>Math.abs(o.d))),x=scale(span)
 let counts=`Основная модель лучше на ${chosen.wins} из ${tasks.length} · Хуже на ${chosen.losses} · Ничьи ${tasks.length-chosen.wins-chosen.losses}`
 counts+=`. Медиана разности ${f(chosen.median)}.`
 influence(tasks,chosen,f,panel)
 el("counts").textContent=counts
 el("list").innerHTML=axis(span,p)+tasks.map(({id,t,a,b,d,without})=>{
  const [name,event,unit,url]=t.label,display=p?v=>num(v,6):pct
  return `<details id="task-${id}" data-task="${id}"><summary class="task"><strong>${name}<small>Строк ${num(t.train+t.test)} · Полей ${t.groups}</small></strong><span aria-hidden="true" class="plot ${signed(d)}"><i class="band" style="left:${Math.min(50,x(d))}%;width:${Math.abs(x(d)-50)}%"></i></span><span class="nums"><b class="${signed(d)}">${f(d)}</b><small>${display(a)} против ${display(b)}</small></span></summary>
  <div class="inside"><p><b>${id}</b> · ${event}. Разделение по блокам — ${unit}.<a href="${url}" class="source" target="_blank" rel="noopener noreferrer">Первоисточник</a></p>
  <p>Средняя разность без этой задачи ${f(without)}. Сдвиг относительно всех выбранных задач ${f(without-chosen.delta)}.</p>
  <p class="hint">Обучающая выборка ${num(t.train)}, включая валидацию ${num(t.valid)}. Размеры двух подвыборок вместе с валидацией — ${num(t.kept[0])} и ${num(t.kept[1])}. Тест ${num(t.test)}, положительный класс ${pct(t.positives/t.test)}. Исходных полей ${t.groups}, столбцов ${t.columns}.</p>
  ${table(t.models,measures,"Средние двух подгонок",rival)}
  <details><summary>Время на процессоре и поиск</summary>${extra(t.models,rival)}</details></div></details>`
 }).join("")
}
for (const id of ["panel","metric","rival"]) el(id).addEventListener("change",draw)
el("forest").addEventListener("click",event=>{
 const target=event.target.closest("[data-id]")
 if(!target)return
 el("rival").value=target.dataset.id
 draw()
 el("forest").querySelector('[aria-pressed="true"]').focus({preventScroll:true})
})
draw()
</script></body></html>
"""


def build():
    raw = json.dumps(payload(), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("@@DATA@@", raw.replace("<", r"\u003c")).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="write the standalone HTML report")
    args = parser.parse_args()
    page = build()
    if args.build:
        OUTPUT.write_bytes(page)
    require(OUTPUT.read_bytes() == page, "The stored report differs from the verified journal")
    print("203 External.html verified")


if __name__ == "__main__":
    main()
