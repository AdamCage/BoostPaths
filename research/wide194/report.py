"""Rebuild or verify the self-contained wide-table report. No training or network access."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.wide194 import check
from research.joint115.verify import RESULTS, require


OUTPUT = RESULTS / "194/Wide.html"
# Short labels, event definitions and the unit kept together across splits.
SOURCES = {
    "suitepower": ("Счётчики в Торонто", "В здании зарегистрирован раздельный учёт электроэнергии для квартир", "почтовые районы"),
    "vegetable": ("Состав продуктов", "Продукт относится к овощам или изделиям из них по справочнику США", "начальные части названий"),
    "farmmarket": ("Фермерские рынки", "В округе США учтён хотя бы один фермерский рынок в 2018 году", "штаты"),
    "rigid": ("Покрытие дорог", "Участок дороги в США имеет жёсткое цементобетонное покрытие", "штаты"),
    "retailspace": ("Торговые площади", "На участке в Нью-Йорке зарегистрирована площадь под розничную торговлю", "ячейки 0,01°"),
    "recovery": ("Переработка отходов", "Предприятие в США передало отходы на переработку за свои пределы", "штаты и территории"),
    "entries": ("Открытия заведений", "В отрасли региона США с марта 2022 по март 2023 года открытий больше, чем закрытий", "статистические области"),
    "gridmeters": ("Умные счётчики", "У поставщика электроэнергии в США есть хотя бы один прибор с дистанционным учётом AMI", "поставщики"),
    "ukmajor": ("Дороги Англии", "Пункт подсчёта транспорта на юго-западе Англии относится к крупной дороге", "пункты и ячейки 10 км"),
    "dkbelow": ("Энергия в Дании", "Цена электроэнергии на рынке на сутки вперёд в зоне DK1 ниже нуля", "отрезки времени с недельной историей"),
    "rdwbody": ("Кузов автомобиля", "В Нидерландах зарегистрирован универсал при выборе между универсалом и хетчбэком", "марка вместе с торговым обозначением"),
    "brair": ("Экспорт Бразилии", "Груз отправлен воздушным путём при выборе между морской и воздушной перевозкой", "товарные позиции по первым четырём цифрам кода"),
    "irvecard": ("Оплата зарядки", "На выбранном пункте зарядки во Франции отмечен приём банковской карты", "ячейки 0,1°"),
    "sportgate": ("Спорт в Иль-де-Франс", "У спортивного объекта в реестре отмечен свободный доступ", "комплексы и коммуны"),
    "dpeelec": ("Энергия в жилье", "В сертификате жилья во Франции первый энергоноситель — электричество при выборе между ним и природным газом", "коммуны"),
    "curbcheck": ("Парковки Парижа", "Знаки на участке парковки соответствуют требованиям по записи в реестре", "улицы"),
    "spectra": ("Квазары", "По фотометрии определяется спектральный класс квазара среди квазаров и галактик", "спектроскопические пластины"),
    "riversize": ("Класс водотока", "По химии воды различаем реки и меньшие водотоки в обследовании США", "водосборы"),
    "bottles": ("Кислород в океане", "Концентрация кислорода в морской пробе ниже 1,4 мл/л", "станции отбора проб"),
    "snowpack": ("Снег в Берлине", "Снежный покров через двое суток имеет ненулевую высоту", "время, тест с 2002 года"),
    "lowvis": ("Видимость в Де-Билте", "Минимальная видимость на следующий день меньше километра", "время, тест с 2014 года"),
    "airno2": ("Воздух в Италии", "Через час концентрация NO₂ превышает 200 мкг/м³", "время, тест с 1 февраля 2005 года"),
    "rainhour": ("Осадки в Йене", "За следующий час зарегистрированы осадки", "время, тест с 8 августа 2025 года"),
    "soilrise": ("Влажность почвы", "В Огайо на глубине 5 см влажность почвы вырастет с завтрашнего дня на послезавтрашний", "время, тест с 15 марта 2024 года"),
}


def payload():
    check.verify()
    cfg = check._registry()
    rows = check._records(cfg)
    points = check._points(rows, cfg["order"])
    panels = cfg["panels"]
    means, effects, leave = check._summaries(points, panels)
    require(set(panels["all"]) == set(SOURCES), "Incomplete task labels")
    main = [e for e in effects if e["panel"] == "all" and e["rival"] in check.LIBS and e["metric"] == "logloss"]
    require(len(main) == 3 and all(e["low"] < 0 < e["delta"] < e["high"] for e in main),
            "Recheck the headline against the three prediction intervals")
    widths = [item["groups"] for item in cfg["data"].values()]
    require((len(widths), min(widths), max(widths)) == (24, 9, 18), "Recheck the stated source dimensions")
    keep = ("model logloss brier auc rank fraction90 top3 mask_win cpu paths predict explain "
            "exact_fraction90 exact_top3 exact_mask_win exact_agree group_error retained rounds").split()

    def subset(row):
        return {k: row[k] for k in keep if k in row}

    data = {}
    for task, info in cfg["data"].items():
        block = next(b for b in check.SOURCES if task in panels[b])
        values = {m: subset(points[task, m]) for m in check.METHODS}
        data[task] = dict(label=SOURCES[task], block=block, models=values, train=info["n_train"],
                          valid=info["n_valid"], test=info["n_test"], groups=info["groups"],
                          columns=info["features"], positives=info["test_positives"],
                          kept=[cfg["train"][task][str(s)]["retained"] for s in check.SEEDS])
    return dict(tasks=data, panels=panels, effects=effects, leave=leave,
                means={p: {r["model"]: subset(r) for r in means if r["panel"] == p} for p in panels})


PAGE = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Внешняя проверка на 24 источниках · BoostPaths</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e35;--muted:#4b6469;--line:#d5dfdb;--green:#006664;--red:#a4351d;--gold:#ffdf92;--pale:#e8f4f4}
body{margin:0;color:var(--ink);background:#f1f5f8;font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#132d4a;color:white;border-top:5px solid #6dd4d8}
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
</style></head>
<body>
<header><div class="wrap">
<div class="kicker"><svg aria-hidden="true" width="36" height="28" viewBox="0 0 36 28"><path d="M4 23V5H32M17 5v18M17 14h15" stroke="#90d5bb" stroke-width="2" fill="none"/><g fill="#ffdf92"><circle cx="4" cy="23" r="3"/><circle cx="32" cy="5" r="3"/><circle cx="32" cy="14" r="3"/><circle cx="17" cy="23" r="3"/></g></svg>BoostPaths · Внешняя проверка 194</div>
<h1>Широкие таблицы и точность прогноза</h1>
<p class="intro">RouteEvidenceBoost сравнили с CatBoost, LightGBM и XGBoost на 24 новых источниках с 9–18 исходными полями. <span id="conclusion"></span></p>
<div class="key" id="key"></div>
</div></header>
<main>
<noscript>Для просмотра графиков включите JavaScript в браузере. Страница работает без интернета.</noscript>
<div class="controls">
<label>Источники<select id="panel"><option value="all">Все 24 источника</option><option value="america">США и Канада · 8</option><option value="globaldata">Другие страны · 8</option><option value="science">Научные данные · 8</option></select></label>
<label>Показатель<select id="metric"><option value="logloss">Log loss</option><option value="fraction90">Доля полей для 90% вклада</option><option value="top3">Устойчивость тройки</option><option value="mask_win">Маскирование</option></select></label>
<label>Соперник<select id="rival"><option value="catboost">CatBoost</option><option value="lightgbm">LightGBM</option><option value="xgboost">XGBoost</option><option value="uniform">Контроль</option></select></label>
</div>
<section aria-labelledby="fh"><h2 id="fh">Парные различия по источникам</h2>
<p id="overview" aria-live="polite"></p><p id="definition" class="hint"></p>
<div id="forest"></div><p id="bounds" class="note"></p>
</section>
<section aria-labelledby="mh"><h2 id="mh">Пять моделей на выбранных данных</h2>
<p class="hint">Каждый источник имеет одинаковый вес. Строка «Основная» обозначает RouteEvidenceBoost. «Контроль» обозначает MixedSubtreeBoost с одинаковой силой обрезки на всех шести траекториях.</p>
<div id="models"></div>
<details><summary>Обучение, стоимость и точные вклады</summary><div id="exact"></div></details>
</section>
<section aria-labelledby="wh"><h2 id="wh">Сколько полей видит модель</h2>
<p id="shape"></p><details><summary>Посмотреть размеры каждой таблицы</summary>
<p class="hint">Тёмная часть показывает исходные поля, светлая — добавочные столбцы после кодирования категорий. Объяснение объединяет все столбцы одного поля. Цифры рядом с полосой показывают число полей и столбцов, затем объём выборки. Нажмите строку, чтобы перейти к задаче.</p>
<div id="widths"></div></details></section>
<section aria-labelledby="th"><h2 id="th">Результаты по отдельным задачам</h2>
<p class="hint">Откройте строку для сравнения всех моделей. Под названием указаны общее число строк и число исходных полей. Полосы показывают разность на одном источнике, без доверительного интервала.</p>
<p class="note" id="counts"></p><div id="list"></div></section>
<section aria-labelledby="ah"><h2 id="ah">Как читать результат</h2>
<details open><summary>Условия общей проверки</summary>
<p>Правила обучения закрепили в исследовании 193 до раскрытия источников разработчику. Все три верхние границы разности log loss должны быть ниже нуля. Затем требуются девять верхних границ ухудшения объяснений строго ниже 3 процентных пунктов. <span id="decision"></span></p>
<p>Проверка относится ко всем 24 источникам и трём библиотекам. Разбор блоков и сравнение с контрольным методом служат для изучения различий. Подбор источников целевой, и их ошибки могут быть связаны. Поправка Бонферрони учитывает число сравнений внутри каждого этапа.</p>
</details>
<details><summary>Две подгонки и шесть траекторий</summary>
<p>Каждый метод дважды обучен на одном внешнем разрезе. В каждой подгонке убрали 10% доступных уникальных профилей внутренней обучающей части с округлением вниз. Семена 194011 и 194014. Валидация, опорные объекты и тест сохранены. Показатели прогноза усреднены между двумя подгонками.</p>
<p>Каждому методу доступны шесть траекторий до 768 итераций и остановка после 50 шагов без улучшения. Длины и веса выбираются по валидации. У CatBoost десять ньютоновских шагов на лист. Общий предел раундов допускает разное процессорное время.</p>
<p>У RouteEvidenceBoost выбран профиль с одним общим преобразованием на уровень дерева. Отдельные узлы могут по-разному распределять строки по ветвям. На трёх траекториях доступны многомерные разрезы. У контрольного метода допускается второе преобразование, а показатель степени для вложенной обрезки равен ½ на каждом пути. Такое сравнение отражает совокупность изменений.</p>
</details>
<details><summary>Объяснения и их ограничения</summary>
<p>Вклад исходного поля измерен в логите. Для всех моделей использованы одни и те же перестановки полей на 32 тестовых объектах и четыре опорных объекта. Для маскирования выделены ещё четыре. Устойчивость тройки — доля совпавших полей между двумя подгонками, без учёта знака. Пустые места совпадением не считаются.</p>
<p>Замена полей может создавать нереалистичные комбинации. Устойчивость и компактность не показывают, насколько объяснения понятны человеку. Разность в 3 пункта задана как рабочий допуск.</p>
</details></section>
<footer>Исследование 194 · Локальный отчёт по журналу 240 подгонок · Все числа округлены только для вывода</footer>
</main>
<script type="application/json" id="payload">@@DATA@@</script>
<script>
"use strict"
const el=id=>document.getElementById(id)
const D=JSON.parse(el("payload").textContent)
const names={evidence:"Основная",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost",uniform:"Контроль"}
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
const passed=D.effects.filter(e=>e.panel==="all"&&e.rival!=="uniform"&&e.passed)
const pred=passed.filter(e=>e.metric==="logloss").length
el("conclusion").textContent=pred<3?"Средний log loss у основной модели выше, чем у каждой библиотеки. Все три интервала разностей включают ноль.":passed.length<12?"Преимущество по точности вероятностей подтвердилось, но не все границы по объяснениям уложились в допуск.":"Все условия по прогнозу и объяснениям выполнены на этой панели."
el("decision").textContent=pred<3?"Первый этап не пройден. Поэтому результаты по объяснениям диагностические.":passed.length<12?"Первый этап пройден, второй не пройден.":"Оба этапа пройдены."
const total=Object.values(D.tasks).reduce((n,t)=>n+t.train+t.test,0)
el("key").innerHTML=`<div><b>${pred} / 3</b>условий по log loss выполнено</div><div><b>${passed.length-pred} / 9</b>границ в допуске по объяснениям</div><div><b>${num(total)}</b>строк в общей проверке</div>`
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
const costs=[["cpu","Обучение",x=>num(x,3)],["predict","Прогноз",x=>num(x,4)],["explain","Аудит вкладов",x=>num(x,4)],["paths","Эфф. путей",x=>num(x,2)],["rounds","Шаги",x=>num(x,1)]]
const native=[["exact_fraction90","Поля ↓",pct],["exact_top3","Тройка ↑",pct],["exact_mask_win","Маска ↑",pct],["exact_agree","Согласие троек",pct],["group_error","Ошибка",x=>x.toExponential(2)]]
function extra(rows,rival) {
 return table(rows,costs,"Затраты за подгонку · Время в секундах на процессоре",rival)+
 '<p class="hint">Эффективное число путей равно единице, делённой на сумму квадратов весов. Шаги — среднее выбранное число итераций на путь. Аудит включает проверку точного разложения у двух собственных вариантов.</p>'+
 table(rows,native,"Точные групповые вклады Шепли в логит",rival)+
 '<p class="hint">Согласие показывает пересечение точной и перестановочной троек. Ошибка — максимальное отклонение при восстановлении логита на источнике, для блока показано среднее максимумов. Допуск 10⁻⁸. Для библиотек использован только общий перестановочный расчёт.</p>'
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
 el("shape").textContent=`Всего строк в выбранных таблицах — ${num(n)}. На одну таблицу приходится ${range("groups")} исходных полей и ${range("columns")} числовых столбцов после кодирования. Каждая строка участвует только в своей задаче.`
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
function draw(){
 const panel=el("panel").value,metric=el("metric").value,rival=el("rival").value
 dimensions(panel)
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
 el("bounds").textContent=(p?"Точка — средняя разность потерь. Показан двусторонний парный t-интервал 98,33%. Для превосходства обе границы должны лежать левее нуля.":"От точки средней разности проведена линия до верхней односторонней t-границы 99,44%. Она должна лежать левее пунктира в +3 п. п.")+(panel!=="all"?" Сравнения внутри блока описательные.":p?" Сравнение с контрольной моделью описательное.":pred<3?" Проверка объяснений диагностическая.":" Основная проверка охватывает только три библиотеки.")
 el("models").innerHTML=table(D.means[panel],measures,"Средние по источникам · Стрелка указывает лучшее направление",rival)
 el("exact").innerHTML=extra(D.means[panel],rival)
 const tasks=D.panels[panel].map(id=>{
  const t=D.tasks[id],a=t.models.evidence[metric],b=t.models[rival][metric]
  return {id,t,a,b,d:(a-b)*direction}
 }).sort((a,b)=>a.d-b.d)
 const span=Math.max(...tasks.map(o=>Math.abs(o.d))),x=scale(span)
 let counts=`Основная модель лучше на ${chosen.wins} из ${tasks.length} · Хуже на ${chosen.losses} · Ничьи ${tasks.length-chosen.wins-chosen.losses}`
 if(p){
  const loo=D.leave.find(z=>z.panel===panel&&z.rival===rival)
  counts+=`. Медиана ${f(loo.median)}. При исключении одного источника среднее меняется от ${f(loo.min_loo)} до ${f(loo.max_loo)}.`
 }
 el("counts").textContent=counts
 el("list").innerHTML=axis(span,p)+tasks.map(({id,t,a,b,d})=>{
  const [name,event,unit]=t.label,display=p?v=>num(v,6):pct
  return `<details id="task-${id}" data-task="${id}"><summary class="task"><strong>${name}<small>Строк ${num(t.train+t.test)} · Полей ${t.groups}</small></strong><span aria-hidden="true" class="plot ${signed(d)}"><i class="band" style="left:${Math.min(50,x(d))}%;width:${Math.abs(x(d)-50)}%"></i></span><span class="nums"><b class="${signed(d)}">${f(d)}</b><small>${display(a)} против ${display(b)}</small></span></summary>
  <div class="inside"><p><b>${id}</b> · ${event}. Разделение по блокам — ${unit}.</p>
  <p class="hint">Обучающая выборка ${num(t.train)}, включая валидацию ${num(t.valid)}. Размеры двух подвыборок вместе с валидацией — ${num(t.kept[0])} и ${num(t.kept[1])}. Тест ${num(t.test)}, положительный класс ${pct(t.positives/t.test)}. Исходных полей ${t.groups}, столбцов ${t.columns}.</p>
  ${table(t.models,measures,"Средние двух подгонок",rival)}
  <details><summary>Стоимость и точные вклады</summary>${extra(t.models,rival)}</details></div></details>`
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
    print("194 Wide.html verified")


if __name__ == "__main__":
    main()
