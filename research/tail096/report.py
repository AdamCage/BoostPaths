"""Build the standalone TailBoost report from the finished 100, 101 and 102 tables."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[2] / "results"
REPORT = "TailBoost.html"
METHODS = {"tail", "catboost", "lightgbm", "xgboost", "compact_six"}
LABELS = {
    "orbital": "Исход космического запуска",
    "strike": "Ущерб при столкновении с животным",
    "summit": "Успех экспедиции",
    "furniture": "Другие цвета мебели",
    "waterpoint": "Доступность воды",
    "firebrigade": "Спасение кошки",
    "museum": "Аккредитация музея",
    "elevator": "Грузовой лифт",
    "tornado": "Травмы при торнадо",
    "lichess": "Победа белых",
    "palmfruit": "Цвет плодов пальмы",
    "junction": "Многополосная развязка",
    "fixit": "Успех ремонта",
    "baltbridge": "Состояние моста",
    "doctors": "Четыре и более врачей",
    "thermogram": "Температура от 37,5",
    "mathe": "Ответ на задание",
    "monica": "Исход острого события",
    "toronto": "Освобождение с повесткой",
    "mplsstops": "Досмотр человека",
    "flscreen": "Повторный проступок",
    "rotterdam": "Назначение химиотерапии",
    "ahcavote": "Голосование по AHCA",
    "milwaukee": "Посещение выбранной школы",
    "framing": "Обращение в Конгресс",
    "perinatal": "Курение при рождении ребёнка",
}
LARGE = {
    "diamonds": "Цена бриллианта",
    "jfk": "Задержка вылета",
    "epa": "Расход топлива",
    "altfuel": "Частный доступ к станции",
    "bayrent": "Арендная плата",
    "sftrees": "Уход за городским деревом",
}


def _value(field):
    if field in ("True", "False"):
        return field == "True"
    if not field:
        return None
    try:
        return float(field)
    except ValueError:
        return field


def _read(root, number, names):
    folder = root / str(number)
    manifest = folder / "checksums.json"
    if manifest.is_file():
        hashes = json.loads(manifest.read_bytes())
        for table in names:
            name = table + ".csv"
            if hashes.get(name) != sha256((folder / name).read_bytes()).hexdigest():
                raise ValueError(f"{number}: changed table {name}")
    else:
        raise ValueError(f"{number}: incomplete experiment, missing checksums.json")
    result = {}
    for table in names:
        with (folder / (table + ".csv")).open(encoding="utf-8", newline="") as src:
            result[table] = [{k: _value(v) for k, v in row.items()} for row in csv.DictReader(src)]
    return result


def _require_grid(rows, keys, expected):
    observed = [tuple(row[k] for k in keys) for row in rows]
    if set(observed) != expected or len(observed) != len(expected):
        raise ValueError(f"Incomplete or duplicated rows for {keys}")


def _accuracy(table, labels, native=()):
    expected = {(t, m) for t in labels for m in METHODS}
    expected.update((t, "catboost_native") for t in native)
    _require_grid(table["tasks"], ("task", "model"), expected)
    _require_grid(table["means"], ("model",), {(m,) for m in METHODS})
    for row in table["means"]:
        part = [r for r in table["tasks"] if r["model"] == row["model"]]
        for col in ("logloss", "brier", "auc", "cpu", "rank"):
            if abs(mean(r[col] for r in part) - row[col]) > 1e-8:
                raise ValueError(f"Different mean for {col}")


def data(root=RESULTS):
    quality = _read(root, 100, ("tasks", "means", "effects", "strata", "native"))
    explain = _read(root, 101, ("tasks", "summary", "effects"))
    size = _read(root, 102, ("tasks", "means"))
    categorical = {r["task"] for r in quality["tasks"] if r["model"] == "tail" and r["categorical"]}
    if len(categorical) != 23 or any(r["splits"] != 3 for r in quality["tasks"]):
        raise ValueError("Check 100 native coverage or split counts")
    _accuracy(quality, LABELS, categorical)
    _accuracy(size, LARGE)
    rivals = METHODS - {"tail"}
    _require_grid(quality["effects"], ("reference",), {(m,) for m in rivals})
    _require_grid(quality["strata"], ("reference", "group"),
                  {(m, g) for m in rivals for g in ("small", "large")})
    _require_grid(quality["native"], ("group", "model"),
                  {("all", "tail"), ("categorical", "catboost"), ("categorical", "tail")})
    _require_grid(explain["tasks"], ("task", "model"), {(t, m) for t in LABELS for m in METHODS})
    _require_grid(explain["summary"], ("model",), {(m,) for m in METHODS})
    _require_grid(explain["effects"], ("competitor", "metric"),
                  {(m, k) for m in rivals for k in ("fraction90", "top3", "mask_win")})
    for row in quality["effects"]:
        if row["confirmed"] != (row["high"] < 0 and row["loo_high"] < 0):
            raise ValueError("Check the primary decision")
    return dict(q=quality, e=explain, s=size, labels=LABELS, large=LARGE)


def render(root=RESULTS):
    raw = json.dumps(data(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return HTML.replace("__DATA__", raw.replace("<", r"\u003c")).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Write results/100/TailBoost.html")
    mode.add_argument("--check", action="store_true", help="Verify inputs and exact report bytes")
    args = parser.parse_args()
    output = RESULTS / "100" / REPORT
    blob = render()
    if args.build:
        output.write_bytes(blob)
    elif output.read_bytes() != blob:
        raise SystemExit("Stale TailBoost report. Rebuild with --build")
    print(f"TailBoost report OK ({len(blob)} bytes)")


HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TailBoost · 100 / 101 / 102</title>
<style>
:root{--ink:#17283a;--navy:#13283d;--teal:#00725c;--orange:#b04327;--gray:#56677a;--line:#dbe1e6;
--soft:#f4f6f7;--mint:#e1f4ec;--gold:#ffda8b;--active:#1853ac}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#fafaf7;font:15px/1.49 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}a:hover{text-decoration-thickness:2px}
button,select{cursor:pointer;font:inherit;color:inherit;background:white;border:1px solid #c6d1d9;border-radius:8px;
padding:9px 13px}button:hover,select:hover{border-color:var(--active)}:focus-visible{outline:3px solid #3d8cff;outline-offset:3px}
h1,h2,h3,p{margin:0}h1,h2,h3{line-height:1.16;letter-spacing:-.03em}p+p{margin-top:10px}
h1{font-size:clamp(32px,4.6vw,63px);font-weight:620}h2{font-size:clamp(24px,3vw,32px);font-weight:630}
h3{font-size:21px}b,strong{font-weight:650}small,.hint{color:var(--gray);font-size:13px}
.wrap{width:min(1210px,93%);margin:auto}header{background:var(--navy);color:white}
nav,.flex,.switch,.links{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
nav,.flex{justify-content:space-between}nav{padding:18px 0;border-bottom:1px solid #385067}
nav a{text-decoration:none;color:#dae6ed;font-size:14px}nav a:hover{text-decoration:underline}
.links{gap:22px}.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:700}
nav .eyebrow,.hero .eyebrow{color:#92e7cb}.hero{padding:25px 0 28px;display:grid;grid-template-columns:1.5fr 1fr;gap:5%;align-items:center}
.hero p{font-size:clamp(15px,1.4vw,18px);line-height:1.47;max-width:680px;margin-top:12px;color:#dee8f1}
.hero strong{color:var(--gold)}.summary{border-left:1px solid #526779;padding:5px 0 5px 9%}
.summary b{font-size:clamp(19px,2.1vw,27px);display:block;letter-spacing:-.02em;margin-top:3px}
.summary p{margin-top:4px;font-size:15px}.switch{gap:4px;padding:4px;border-radius:10px;background:#e6ebef}
.switch button{border:0;background:transparent;padding:8px 14px;font-weight:600}
.switch button[aria-pressed=true]{background:white;box-shadow:0 1px 5px #17283a20;color:var(--active)}
section{padding:25px 0 28px;border-bottom:1px solid var(--line);scroll-margin-top:12px}
section>p,.lead{margin-top:10px;color:var(--gray);max-width:975px}
.panel{border:1px solid var(--line);border-radius:14px;background:white;overflow:hidden}
.grid{display:grid;grid-template-columns:minmax(0,2.8fr) minmax(265px,1fr);gap:14px;align-items:stretch;margin:19px 0 11px}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;text-align:right;white-space:nowrap;line-height:1.26}
th,td{padding:12px 13px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:0}th{font-weight:600;font-size:12px;color:var(--gray);background:var(--soft)}
th:first-child,td:first-child{text-align:left}th small,td small{display:block;font-size:12px;margin-top:3px;font-weight:400}
tbody tr:hover{background:#f6fafc}tr.selected{background:#eef5ff}
[data-pair],[data-task]{color:var(--active);font-weight:650;border:0;padding:4px 0;background:none;text-align:left}
[data-pair]:hover,[data-task]:hover{text-decoration:underline}
.selected [data-pair]:before{content:"● ";font-size:11px}.left{text-align:left}.center{text-align:center}
.axis,.bars{height:20px;position:relative;min-width:145px;margin:0 auto}
.axis:after,.bars:after{content:"";position:absolute;left:50%;top:-7px;bottom:-7px;border-left:1px solid #94a6b6}
.axis:before,.bars:before{content:"";position:absolute;left:0;right:0;top:50%;border-top:1px solid #dfe3e9}
.axis i,.bars i{position:absolute;height:3px;top:9px;background:currentColor;border-radius:2px;z-index:1}
.axis i:before,.axis i:after{content:"";position:absolute;top:-3px;height:9px;border-left:2px solid currentColor}
.axis i:before{left:0}.axis i:after{right:0}.axis b{position:absolute;top:4px;width:13px;height:13px;
border-radius:100%;transform:translateX(-50%);background:currentColor;border:2px solid white;z-index:2}
.win{color:var(--teal)}.loss{color:var(--orange)}.muted{color:var(--gray)}
.axis-label{display:flex;justify-content:space-between;align-items:center;font-size:12px;gap:3px}
#selection{padding:18px 20px;display:flex;flex-direction:column;justify-content:space-between;gap:9px}
.big{font-size:31px;font-weight:650;letter-spacing:-.03em}.statline{display:flex;justify-content:space-between;gap:10px;
font-size:14px;border-top:1px solid #e6eaef;padding:6px 0}.statline b{white-space:nowrap}
.note{padding:11px 13px;background:var(--soft);border-radius:8px;font-size:14px}.pass{background:var(--mint);color:var(--teal)}
#forest td{padding-top:17px;padding-bottom:17px}#forest th:nth-child(4){width:29%}
#selection{padding:14px 18px}.summary b{font-size:clamp(19px,2.1vw,25px)}
.links{gap:12px 20px}footer{padding:21px 0 35px;color:var(--gray);font-size:14px}
.lead{font-size:14px;max-width:none}section>p:last-child{font-size:13px}
.pair{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.label{font-size:12px;font-weight:650;letter-spacing:.07em;color:var(--gray);text-transform:uppercase}
label{font-size:13px;font-weight:600;display:inline-flex;align-items:center;gap:8px}
select{max-width:100%;font-size:14px;font-weight:500;padding:8px 11px}
.bars i{height:9px;top:6px;border-radius:1px}
.pad{margin-top:15px}.callout{background:#e8eef5;padding:11px 15px;display:flex;flex-wrap:wrap;
gap:3px 20px;font-size:14px;align-items:center}
#by-task{max-height:510px}#by-task thead th{position:sticky;top:0;z-index:4;border-bottom:1px solid #c8d3df}
#by-task th:nth-child(4){width:25%}#by-task td{padding-top:8px;padding-bottom:8px}
[data-skip]{border:1px solid var(--line);font-size:13px;font-weight:550;padding:6px 10px;color:var(--active)}
[data-skip][aria-pressed=true]{color:white;background:var(--active)}.skipped{background:#f4f3eb}
#stress-table tr:last-child,#timing tr:first-child{background:#e6f4f0;font-weight:600}
#stress-table tr:last-child,#timing tr:first-child{background:#eef4fb}
#stress-table td:not(:first-child),#timing td:not(:first-child){font-size:14px}
#stress-table th,#stress-table td{padding:11px 14px}
#stress-table .focus{color:var(--active);text-decoration:underline;text-underline-offset:3px}
#timing .highlight{color:var(--active);font-weight:600}
#scores td{padding:9px 13px}summary{cursor:pointer;font-weight:600}details{margin-top:13px}
details p{font-size:14px;max-width:1000px;color:var(--gray);margin-top:9px}
.subtle{font-weight:500;font-size:14px;color:var(--gray)}
#tolerance button{font-size:14px}.secondary{font-size:13px;padding:7px 10px}
@media(max-width:1110px){
.grid{grid-template-columns:1fr}#selection{display:grid;grid-template-columns:1fr 1fr;gap:8px 25px;align-items:center}
#selection .note{grid-column:1/-1}.hero{grid-template-columns:1.4fr 1fr}}
@media(max-width:720px){.hero{display:block}.summary{border:0;border-top:1px solid #526779;padding:13px 0 0;margin-top:15px}
nav .links{gap:14px}.hero{padding:20px 0}.wrap{width:93%}.hero p{font-size:16px}.summary p{font-size:14px}
section{padding:21px 0}.switch{width:100%;flex-wrap:nowrap}.switch button,#tolerance button{flex:1;padding:8px 3px;font-size:13px}
#selection{display:flex;align-items:stretch}label{display:flex;flex-wrap:wrap}.pair{gap:8px}
th,td,#forest td,#forest th{font-size:13px;padding:10px 8px}#by-task th:first-child,#by-task td:first-child{max-width:140px;white-space:normal}}
@media print{.scroll,#by-task{max-height:none;overflow:visible}nav{display:none}.grid{display:block}
header{background:white!important}header *{color:#17283a!important}.panel{break-inside:avoid}*{print-color-adjust:exact}
table,td,th,td small{font-size:10px!important}th,td{padding:5px!important}.axis,.bars{min-width:85px}}
#hero-note{max-width:740px}.hero h1{font-size:clamp(40px,6.1vw,74px)}
#forest td{padding:16px 12px}.flag{display:inline-flex;align-items:center;font-size:12px;padding:3px 8px;border-radius:4px;
background:var(--soft);color:var(--gray);font-weight:600}.flag.yes{background:#dff3ea;color:#00664c}
.flag.no{background:#f9eee8;color:#9e3b21}h3{margin-top:22px}
#by-task th:nth-child(4){width:24%}.mini{font-weight:400;font-size:13px;color:var(--gray)}
#explain-cells td:not(:first-child){white-space:normal;min-width:145px}
#explain-cells .flag{margin-left:7px}#explain-cells th{text-align:right}
#explain-cells th:first-child{text-align:left}.tally{font-weight:650}
#task-extra{padding:14px 16px}.focus-task{background:#eef5ff}
[data-task][aria-pressed=true]:before{content:"● ";font-size:11px}
#strata td:first-child,#native td:first-child{white-space:normal;min-width:160px}
#task-extra table td{font-size:13px;padding:8px 10px}
#timing tr:first-child,#scores tr:first-child,#usage tr:first-child{background:var(--mint)}
#forest .marker{display:block;color:var(--teal);font-size:12px}
#threshold{background:#eff2f5;border-radius:10px;padding:10px 13px}
.flexset{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.switch button{font-size:14px}.caption{font-size:14px;font-weight:600;color:var(--gray)}
#tolerance{gap:2px}.wrap section{scroll-margin:10px}
#task-extra h3{margin:0 0 11px}#stress-table tbody tr:first-child{background:white}
#stress-table tbody tr:last-child{background:#e8eff9}
@media(max-width:720px){#explain-cells .flag{display:block;margin:4px 0}
#forest td{padding:10px 8px}.hero h1{font-size:46px}.wrap{width:93%}.label{letter-spacing:.04em}
#explain-cells td:not(:first-child){min-width:115px}#task-extra{padding:12px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="eyebrow">BoostPaths &nbsp; / &nbsp; 100–102</div>
<div class="links"><a href="#main">Качество</a><a href="#tasks">Задачи</a><a href="#categories">Категории</a><a href="#explain">Объяснения</a><a href="#stress">Масштаб</a><a href="#cost">CPU</a></div></nav>
<div class="hero"><div><h1>TailBoost</h1><p id="hero-note"></p></div>
<div class="summary"><div class="eyebrow">Две отдельные проверки</div><b id="hero-check"></b><p id="hero-large"></p></div>
</div></div></header>
<noscript>Для интерактивного просмотра включите JavaScript. Исходные таблицы перечислены внизу.</noscript>
<main class="wrap">
<section id="main">
<div class="flex"><h2>100 · Основное сравнение</h2><span class="label">26 задач &nbsp;×&nbsp; 3 разбиения</span></div>
<p class="lead">Первичная метрика — Log Loss. У каждой задачи одинаковый вес после усреднения трёх разбиений. Отрицательная Δ в пользу TailBoost.</p>
<div class="grid"><div class="panel scroll" id="forest"></div><div class="panel" id="selection" aria-live="polite"></div></div>
<p>Точки — средняя потеря TailBoost минус потеря соперника. Отрезки — парные t-интервалы. В / Н / П — победы, ничьи и поражения TailBoost. Выберите соперника для подробностей.</p>
<details><summary>Когда преимущество можно считать подтверждённым</summary>
<p>Для каждой библиотеки верхняя граница двустороннего 98,33% интервала должна быть ниже нуля. Второе условие — отрицательная средняя Δ при удалении любой одной задачи. Для общего вывода о трёх библиотеках нужны оба условия во всех трёх парах. Внутренний контроль CompactBoostSix проверяется отдельно на уровне 95%. Совместное покрытие всех четырёх интервалов не заявлено.</p>
<p>Снижение считается по отношению средних потерь. Ничья соответствует |Δ| ≤ 10⁻¹². Приведённые интервалы приближённые. Панель составлена вручную из открытых данных. Родственные предметные области могут приводить к зависимым оценкам.</p></details>
<details><summary>Что различается в подгонке</summary><p>Пять методов получают одни и те же матрицы и внутренние разбиения. У каждого шесть заранее заданных траекторий до 768 раундов с остановкой после 50 шагов без улучшения. В TailBoost веса распределяются между траекториями и длинами. После повторной подгонки коэффициент каждого шага учитывает вес всех длин, включающих этот шаг. Соперники используют одну выбранную длину каждого пути и среднее логитов с весами. Тестовые метки при подборе не используются.</p>
<p>Возможный эффект относится к этим конфигурациям и процедурам подбора. Число траекторий уравнено. Фактические затраты CPU могут различаться. Для оценки вклада отдельного изменения нужны специальные эксперименты.</p></details>
</section>
<section id="tasks">
<div class="flex"><h2>Вклад задач в 100</h2><div class="pair">
<label>Соперник <select id="rival"></select></label>
<label>Размер <select id="subset"><option value="all">Все задачи</option><option value="small">До 2 000</option><option value="large">Больше 2 000</option></select></label>
<label>Порядок <select id="sort"><option value="abs">По модулю Δ</option><option value="asc">Сначала выигрыши</option><option value="desc">Сначала проигрыши</option><option value="size">По размеру</option><option value="name">По алфавиту</option></select></label>
</div></div>
<div class="panel pad"><div class="callout" id="scope" aria-live="polite"></div><div class="scroll" id="by-task"></div></div>
<p>Размер определяется средним числом строк внешнего обучения. В последнем столбце средняя Δ по выбранной группе без конкретной задачи. Срезы по размеру описательные. Нажмите название для сопоставления всех методов.</p>
<div id="task-extra" class="panel pad" aria-live="polite"></div>
</section>
<section id="categories">
<div class="flex"><h2>CatBoost с исходными категориями</h2><span class="label">100 · Дополнительный анализ</span></div>
<p class="lead">На 23 задачах CatBoost получал исходные категории вместо индикаторов, с повторным подбором длин и весов. На остальных трёх в общей строке используется обычный CatBoost. Δ равна потере слева минус потеря справа.</p>
<div id="native" class="panel scroll pad"></div>
<p>Все три интервала 95% описательные. Выбор представления задан типом полей. Дополнительный CatBoost не входит в основные ранги.</p>
</section>
<section id="explain">
<div class="flex"><h2>101 · Объяснения по исходным полям</h2><span class="label" id="coverage"></span></div>
<p class="lead">Сравниваем вклад исходных полей в логит. Для всех моделей применена общая оценка по перестановкам. Допуск в плане — 3 процентных пункта. Чем ниже верхняя граница ухудшения, тем лучше.</p>
<div class="flex pad" id="threshold"><div id="margin-summary" aria-live="polite"></div>
<div class="switch" id="tolerance" role="group" aria-label="Допуск ухудшения в процентных пунктах">
<button data-margin="0">0</button><button data-margin="1">1</button><button data-margin="2">2</button><button data-margin="3">3 п.п.</button><button data-margin="5">5</button></div></div>
<div id="explain-cells" class="panel scroll pad"></div>
<p>В каждой ячейке показаны верхняя односторонняя граница и среднее ухудшение в п.п. Проверка пройдена, если граница строго ниже допуска. При других допусках показан анализ чувствительности.</p>
<h3>Средние показатели</h3><div id="scores" class="panel scroll pad"></div>
<p>Для компактности меньше лучше. Для двух других показателей больше лучше. Это автоматические проверки свойств объяснений. Понятность для человека и причинный смысл они не устанавливают.</p>
<details><summary>Дизайн и знаки ухудшения</summary>
<p>Одно внешнее разбиение 100011, два обучения с семенами 100011 и 100014. Первые 32 тестовые строки каждой подходящей задачи, четыре общих опорных примера, 32 порядка подстановок на строку. Индикаторы одного поля меняются вместе. В сравнение входят задачи с четырьмя и более полями и не менее 32 тестовых строк.</p>
<p><b>Компактность</b> — доля полей для покрытия 90% суммы абсолютных вкладов. При нулевой сумме ставится 100%. Ухудшение равно доле TailBoost минус доля соперника.</p>
<p><b>Устойчивость</b> — доля общих ненулевых полей среди трёх ведущих при повторном обучении. <b>Маскирование</b> — частота, с которой замена ведущей тройки меняет логит сильнее случайной замены. Ничья засчитывается за половину. Для этих двух показателей ухудшение равно оценке соперника минус оценка TailBoost.</p>
<p>Для трёх показателей и трёх библиотек действует поправка на девять сравнений. Для CompactBoostSix отдельно применяется поправка на три сравнения. Чтобы подтвердить допуск по всему семейству, пройти нужно каждую его проверку. Вес исходного поля в объяснении зависит от фоновых данных.</p></details>
</section>
<section id="stress">
<div class="flex"><h2>102 · Шесть больших таблиц</h2><span class="label">Отдельная проверка</span></div>
<p class="lead" id="stress-note"></p><div class="panel scroll pad" id="stress-table"></div>
<p>Один внешний разрез 102011 на источник, с группировкой по ключам. Внутри обучения группируются совпадающие профили. Все модели работают с индикаторами. Результаты 102 не объединяются с основной панелью. Статистический вывод по шести задачам не заявлен.</p>
</section>
<section id="cost"><div class="flex"><h2>Качество и затраты</h2>
<div class="switch" role="group" aria-label="Панель для затрат"><button data-cost="q">100 · 26 задач</button><button data-cost="s">102 · 6 задач</button></div></div>
<div id="timing" class="panel scroll pad"></div>
<p id="time-note"></p><p>CPU включает внутренний подбор и итоговое обучение. Загрузка, прогрев, прогноз и объяснения вне таймера подгонки. Время прогноза относится ко всему тестовому блоку по настенным часам. Меньше лучше для Log Loss, Brier и ранга. Для ROC AUC больше лучше.</p>
</section>
</main>
<footer class="wrap"><div class="links"><a href="../../research/holdout100/plan.md">План 100</a><a href="../../research/holdout100/sources.md">Источники 100</a>
<a href="tasks.csv">Задачи 100</a><a href="effects.csv">Интервалы 100</a><a href="native.csv">Категории</a>
<a href="../../research/external101/plan.md">План 101</a><a href="../101/effects.csv">Границы 101</a>
<a href="../../research/large102/plan.md">План 102</a><a href="../../research/large102/sources.md">Источники 102</a><a href="../102/tasks.csv">Задачи 102</a>
<a href="../../src/boostpaths/tail.py">Алгоритм</a></div>
<p class="pad">Для просмотра интернет не требуется. Ссылки открывают локальные файлы проекта.</p></footer>
<script>
'use strict';
const D=__DATA__;
const $=id=>document.getElementById(id);
const names={tail:'TailBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',compact_six:'CompactBoostSix',catboost_native:'CatBoost · категории'};
const libraries=['catboost','lightgbm','xgboost'],rivals=[...libraries,'compact_six'],methods=['tail',...rivals];
let rival='catboost',group='all',order='abs',task='',margin=3,cost='q';
const effect=m=>D.q.effects.find(r=>r.reference===m);
const mean=(m,panel=D.q)=>panel.means.find(r=>r.model===m);
const pct=(x,n=2)=>x==null?'—':fmt(100*x,n)+'%';
const points=x=>x==null?'—':sign(100*x,2);
const yes=(ok,good='Пройдено',other='Не пройдено')=>'<span class="flag '+(ok?'yes':'no')+'">'+(ok?good:other)+'</span>';
const fmt=(x,n=5)=>x==null?'—':Number(x).toFixed(n).replace('.',',').replace('-','−');
const sign=(x,n=5)=>x==null?'—':(x>0?'+':'')+fmt(x,n);
const count=x=>Math.round(x).toLocaleString('ru-RU');
const tone=x=>x < -1e-12?'win':x > 1e-12?'loss':'muted';
const range=(l,h)=>'['+sign(l)+'; '+sign(h)+']';
const fraction=x=>x.wins+' / '+x.ties+' / '+x.losses;
const stat=(k,v)=>'<div class="statline"><span>'+k+'</span><b>'+v+'</b></div>';
const rows=(head,body)=>'<table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table>';
const cells=(fields,cls='')=>'<tr class="'+cls+'">'+fields.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
const axis=n=>'<div class="axis-label"><span>−'+fmt(n,3)+'</span><span>0</span><span>+'+fmt(n,3)+'</span></div>';
const options=values=>values.map(([id,text])=>'<option value="'+id+'">'+text+'</option>').join('');
const libChecks=m=>D.e.effects.filter(r=>r.family==='libraries'&&r['pass_'+m+'pp']).length;
function intro(){
  const met=libraries.filter(m=>effect(m).confirmed);
  const ahead=libraries.filter(m=>effect(m).delta<0);
  const best=D.q.means.reduce((a,b)=>a.logloss<b.logloss?a:b);
  const bestLarge=D.s.means.reduce((a,b)=>a.logloss<b.logloss?a:b);
  $('hero-note').innerHTML='На 26 задачах средняя Log Loss у TailBoost ниже, чем у '+ahead.length+' из 3 библиотек. '+
    (met.length===3?'<strong>Преимущество подтверждено во всех трёх парах.</strong>':
     met.length===0?'<strong>Ни в одной паре с библиотекой критерий преимущества не выполнен.</strong>':
      'Критерий преимущества выполнен для '+met.length+' из 3 сравнений с библиотеками.' )+
    ' Минимум средней потери у <strong>'+names[best.model]+'</strong>.';
  $('hero-check').textContent='Объяснения · '+libChecks(3)+' из 9 проверок';
  $('hero-large').textContent='Допуск 3 п.п. в сравнении с библиотеками. На шести крупных таблицах лучшая средняя Log Loss у '+names[bestLarge.model]+' ('+fmt(bestLarge.logloss)+').';
}
function summary(){
  const records=rivals.map(effect), t=mean('tail');
  const scale=Math.max(.001,Math.ceil(Math.max(...records.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1000)/1000);
  const pos=x=>50+50*x/scale;
  $('forest').innerHTML=rows(['Соперник','Log Loss','Средняя Δ',axis(scale),'Интервал','В / Н / П'],records.map(r=>{
    const bar='<div class="axis '+tone(r.delta)+'"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><b style="left:'+pos(r.delta)+'%"></b></div>';
    const m=r.reference;
    return cells(['<button data-pair="'+m+'" aria-pressed="'+(m===rival)+'">'+names[m]+'</button><small>'+(r.confirmed?'Критерий выполнен':'Не подтверждено')+'</small>',
      fmt(mean(m).logloss),'<b class="'+tone(r.delta)+'">'+sign(r.delta)+'</b>',bar,range(r.low,r.high)+'<small>'+pct(r.level)+'</small>',fraction(r)],m===rival?'selected':'');
  }));
  const r=effect(rival);
  $('selection').innerHTML='<div><small>TailBoost − '+names[rival]+'</small><div class="big '+tone(r.delta)+'">'+sign(r.delta)+'</div><p class="hint">Средняя Δ Log Loss</p></div>'+
    '<div>'+stat('Потеря TailBoost',fmt(t.logloss))+stat('Снижение потери',sign(100*r.reduction,2)+'%')+
    stat('Медиана Δ',sign(r.median))+stat('CPU, с',fmt(t.cpu,2)+' · '+fmt(mean(rival).cpu,2))+
    '<div class="hint">Средняя Δ без одной задачи</div><b>'+range(r.loo_low,r.loo_high)+'</b></div>'+
    '<div>'+yes(r.confirmed,'Критерий преимущества выполнен','Преимущество не подтверждено')+'</div>';
}
function pairs(){
  const all=D.q.tasks.filter(x=>x.model==='tail');
  const b=new Map(D.q.tasks.filter(x=>x.model===rival).map(x=>[x.task,x]));
  return all.map(x=>{const y=b.get(x.task);return {task:x.task,x,y,d:x.logloss-y.logloss}})
    .filter(r=>group==='all'||(r.x.n_train<=2000?'small':'large')===group);
}
function details(){
  const d=D.q.tasks.filter(x=>x.task===task).sort((a,b)=>a.logloss-b.logloss);
  const e=D.e.tasks.filter(x=>x.task===task);
  $('task-extra').innerHTML='<div class="flex"><h3>'+task+' · '+D.labels[task]+'</h3><span class="caption">'+count(d[0].n_train+d[0].n_test)+' строк · '+d[0].groups+' исходных полей</span></div>'+
    '<div class="scroll">'+rows(['Метод','Log Loss','ROC AUC','Brier','CPU, с','Компактность','Устойчивость','Маскирование'],
      d.map(x=>{
        const m=e.find(y=>y.model===x.model);
        return cells([names[x.model],fmt(x.logloss,6),fmt(x.auc),fmt(x.brier),fmt(x.cpu,3),pct(m?.fraction90),pct(m?.top3),pct(m?.mask_win)],x.model==='tail'?'selected':'');
      }))+'</div><p class="hint">Слева метрики 100 по трём разбиениям. Справа показатели объяснений из 101 по одному внешнему разбиению. Для нативного CatBoost объяснения здесь не измерялись.</p>';
}
function tasks(){
  const d=pairs(), total=d.reduce((s,x)=>s+x.d,0);
  const scale=Math.max(.001,Math.ceil(Math.max(...d.map(x=>Math.abs(x.d)))*1000)/1000);
  const sorters={abs:(u,v)=>Math.abs(v.d)-Math.abs(u.d),asc:(u,v)=>u.d-v.d,desc:(u,v)=>v.d-u.d,
    size:(u,v)=>v.x.n_train-u.x.n_train,name:(u,v)=>u.task.localeCompare(v.task)};
  d.sort(sorters[order]);
  if(!d.some(r=>r.task===task))task=d[0].task;
  const s=group==='all'?effect(rival):D.q.strata.find(r=>r.group===group&&r.reference===rival);
  $('scope').innerHTML='<b>TailBoost − '+names[rival]+'</b><span>Задач '+d.length+'</span><span>Средняя Δ <b class="'+tone(s.delta)+'">'+sign(s.delta,6)+'</b></span>'+
    '<span>'+pct(s.level)+' '+range(s.low,s.high)+'</span><span>В / Н / П &nbsp;'+fraction(s)+'</span>';
  $('by-task').innerHTML=rows(['Задача','TailBoost',names[rival],axis(scale),'Δ Log Loss','Обучение<small>строк</small>','Без задачи'],
    d.map(r=>{
      const w=50*Math.abs(r.d)/scale, active=task===r.task;
      const bar='<div class="bars '+tone(r.d)+'"><i style="left:'+(r.d<0?50-w:50)+'%;width:'+w+'%"></i></div>';
      return cells(['<button data-task="'+r.task+'" aria-pressed="'+active+'">'+r.task+'</button><small>'+D.labels[r.task]+'</small>',
        fmt(r.x.logloss),fmt(r.y.logloss),bar,'<b class="'+tone(r.d)+'">'+sign(r.d,6)+'</b>',
        count(r.x.n_train),sign((total-r.d)/(d.length-1),6)],active?'focus-task':'');
    }));
  details();
}
function native(){
  $('native').innerHTML=rows(['Сравнение','Задач','Слева','Справа','Средняя Δ','Интервал 95%','В / Н / П'],D.q.native.map(r=>{
    const lhs=r.model==='tail'?'TailBoost':'CatBoost с индикаторами';
    const rhs=r.group==='all'?'CatBoost по типу данных':'CatBoost с категориями';
    return cells([lhs+' − '+rhs,r.tasks,fmt(r.model_loss),fmt(r.reference_loss),
      '<b class="'+tone(r.delta)+'">'+sign(r.delta,6)+'</b>',range(r.low,r.high),fraction(r)]);
  }));
}
function explain(){
  document.querySelectorAll('[data-margin]').forEach(x=>x.setAttribute('aria-pressed',String(Number(x.dataset.margin)===margin)));
  const target='pass_'+margin+'pp';
  const inner=D.e.effects.filter(x=>x.family==='internal'&&x[target]).length;
  $('coverage').textContent=D.e.effects[0].tasks+' задач · 2 обучения';
  $('margin-summary').innerHTML='<span class="tally">'+(margin===3?'По плану':'Чувствительность')+' · '+margin+' п.п.</span> &nbsp; Библиотеки '+libChecks(margin)+'/9 &nbsp; CompactBoostSix '+inner+'/3';
  const metrics=['fraction90','top3','mask_win'];
  $('explain-cells').innerHTML=rows(['Соперник','Компактность','Устойчивость','Маскирование'],
    rivals.map(m=>cells([names[m],...metrics.map(k=>{
      const r=D.e.effects.find(x=>x.competitor===m&&x.metric===k);
      return '<b>'+points(r.upper)+'</b>'+yes(r[target],'Да','Нет')+'<small>Среднее '+points(r.harm)+'</small>';
    })])));
  $('scores').innerHTML=rows(['Метод','Доля полей для 90% ↓','Полей в среднем','Совпадение тройки ↑','С учётом знака','Маскирование ↑'],methods.map(m=>{
    const r=D.e.summary.find(x=>x.model===m);
    return cells([names[m],pct(r.fraction90),fmt(r.count90,2),pct(r.top3),pct(r.signed_top3),pct(r.mask_win)]);
  }));
}
function stress(){
  const source=D.s;
  const values=methods.map(m=>mean(m,source).logloss);
  const ahead=values.slice(1,4).filter(x=>x>values[0]).length;
  $('stress-note').innerHTML='На отдельных больших выборках средняя Log Loss TailBoost ниже, чем у '+ahead+' из 3 библиотек. В таблице отмечен минимум в каждой строке.';
  const marked=v=>v.map(x=>x===Math.min(...v)?'<b class="win">'+fmt(x,6)+'</b>':fmt(x,6));
  const body=Object.entries(D.large).map(([k,desc])=>{
    const part=source.tasks.filter(x=>x.task===k);
    const v=methods.map(m=>part.find(r=>r.model===m).logloss);
    return cells(['<b>'+k+'</b><small>'+desc+'</small>',count(part[0].n_train+part[0].n_test),...marked(v)]);
  });
  body.push(cells(['Средняя Log Loss','',...marked(values)]));
  body.push(cells(['Средняя Δ','',...values.map((x,i)=>i===0?'—':'<span class="'+tone(values[0]-x)+'">'+sign(values[0]-x,6)+'</span>')]));
  $('stress-table').innerHTML=rows(['Задача','Строк',...methods.map(m=>names[m])],body);
}
function timing(){
  document.querySelectorAll('[data-cost]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.cost===cost)));
  const detail=cost==='s', extra=detail?['Время, с','Пик до, МиБ','Пик, МиБ']:[];
  $('timing').innerHTML=rows(['Метод','Log Loss','ROC AUC','Brier','Ранг','CPU, с','Прогноз, мс',...extra],
    methods.map(m=>{
      const x=mean(m,D[cost]);
      return cells([names[m],fmt(x.logloss),fmt(x.auc),fmt(x.brier),fmt(x.rank,2),fmt(x.cpu,3),fmt(x.predict*1000,2),
        ...(detail?[fmt(x.seconds,2),fmt(x.pre_peak_mib,1),fmt(x.peak_mib,1)]:[])]);
    }));
  $('time-note').textContent=detail?'102 · Средние по шести задачам. Пики процесса измерены до подгонки и после прогноза. Включены импорты, данные и прогрев.':'100 · Средние по задачам и трём разбиениям для пяти основных процедур. Память в этой серии не измерялась.';
}
function draw(){
  $('rival').value=rival;summary();tasks();
}
$('rival').innerHTML=options(rivals.map(m=>[m,names[m]]));
$('rival').onchange=e=>{rival=e.target.value;task='';draw();$('by-task').scrollTop=0};
$('sort').onchange=e=>{order=e.target.value;task='';tasks();$('by-task').scrollTop=0};
$('subset').onchange=e=>{group=e.target.value;task='';tasks();$('by-task').scrollTop=0};
document.addEventListener('click',event=>{
  const button=event.target.closest('button');
  if(!button)return;
  const d=button.dataset;
  if(d.pair){rival=d.pair;task='';draw();$('by-task').scrollTop=0;
    $('forest').querySelector('[data-pair="'+rival+'"]').focus({preventScroll:true});return}
  if(d.margin!==undefined){margin=Number(d.margin);explain();return}
  if(d.cost){cost=d.cost;timing();return}
  if(d.task){task=d.task;tasks();$('by-task').querySelector('[data-task="'+task+'"]').focus({preventScroll:true});
    $('task-extra').scrollIntoView({block:'nearest'})}
});
intro();draw();native();explain();stress();timing();
</script>
</body></html>
'''


if __name__ == "__main__":
    main()
