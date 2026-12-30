"""Build the offline, read-only view of the completed 088 experiment."""

import argparse
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "results" / "088"
REPORT = "CompactBoost.html"
LABELS = {
    "vehicleloan": "Дефолт по автокредиту",
    "padskin": "Биопсия кожи",
    "techsurvey": "Технологический сектор",
    "kickfund": "Статус краудфандинга",
    "airservice": "Оценка перелёта",
    "jobchange": "Планы сменить работу",
    "retailrisk": "Кредитный статус",
    "campaign": "Отклик на предложение",
    "pumpkin": "Сорт семян",
    "meso351": "Диагностический класс",
    "sani": "Коронарное обследование",
    "infarction": "Отёк лёгких",
    "gallstone": "Жёлчные камни",
    "brant": "Взлёт стаи казарок",
    "union93": "Членство в профсоюзе",
    "allstar": "Участие в матче звёзд",
    "favorite": "Победа фаворита",
    "births14": "Малая масса при рождении",
    "lendingclub": "Статус кредита",
    "cellquality": "Сегментация клетки",
    "mailreply": "Ответ законодателя",
    "courts": "Лишение свободы",
    "sgclaims": "Страховой случай",
    "motorcycle": "Требования по полисам",
    "oasis": "Ненулевая оценка CDR",
    "psafollow": "Рецидив по ПСА",
    "chop": "Положительный тест",
    "els2002": "Драка в школе",
    "thornton": "Получение результата",
    "books": "Изъятие книги",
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


def data(root):
    """Include the five checked tables and only aggregate statistics for each split."""
    checksums = json.loads((root / "checksums.json").read_bytes())
    tables = ("tasks", "effects", "cost", "strata", "heterogeneity")
    if set(checksums) != {"protocol.json", "runs.jsonl.gz", *(name + ".csv" for name in tables)}:
        raise ValueError("Incomplete 088 manifest")
    for name, digest in checksums.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"088 checksum mismatch for {name}")
    plan = json.loads((root / "protocol.json").read_bytes())
    if (set(plan["tasks"]) != set(LABELS) or plan["seeds"] != [88011, 88012, 88013]
            or set(plan["methods"]) != {"compact", "pulse", "trees", "catboost", "lightgbm", "xgboost"}
            or (plan["width"], plan["size"], plan["cap"]) != (25, 2000, 16)):
        raise ValueError("Check the narrative and the 088 protocol")
    payload = dict(labels=LABELS, seeds=plan["seeds"], splits={})
    for name in tables:
        with (root / f"{name}.csv").open(encoding="utf-8", newline="") as file:
            payload[name] = [{k: _value(v) for k, v in row.items()} for row in csv.DictReader(file)]
    with gzip.open(root / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        for line in file:
            r = json.loads(line)
            key = f'{r["task"]}/{r["model"]}/{r["seed"]}'
            if key in payload["splits"]:
                raise ValueError(f"Duplicate row for {key}")
            payload["splits"][key] = {
                "first": r["first"]["logloss"], "ensemble": r["ensemble"]["logloss"],
                "train": r["n_train"], "test": r["n_test"], "features": r["features"],
                "members": r["members"], "attempts": len(r["attempts"]),
                "spent": r["cpu"] + r["excluded_cpu"], "limit": r["limit"],
                "initial": r["attempts"][0]["cpu"],
            }
    expected = {f"{t}/{m}/{s}" for t in LABELS for m in plan["methods"] for s in plan["seeds"]}
    if set(payload["splits"]) != expected:
        raise ValueError("Incomplete 088 split archive")
    # Guard the headline against accidental reuse on another set of results.
    primary = {r["model"]: r for r in payload["effects"] if r["stage"] == "first"}
    if ({m for m, r in primary.items() if r["confirmed"]} != {"lightgbm"}
            or not all(primary[m]["delta"] < 0 for m in ("catboost", "lightgbm", "xgboost"))
            or min(primary, key=lambda m: primary[m]["logloss"]) != "pulse"
            or min(primary, key=lambda m: primary[m]["mean_rank"]) != "compact"):
        raise ValueError("Review updated primary results before publishing")
    return payload


def render(root=ROOT):
    raw = json.dumps(data(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return HTML.replace("__DATA__", raw.replace("<", r"\u003c")).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Write the offline report")
    mode.add_argument("--check", action="store_true", help="Check all inputs and the exact HTML bytes")
    args = parser.parse_args()
    output = ROOT / REPORT
    blob = render()
    if args.build:
        output.write_bytes(blob)
    elif output.read_bytes() != blob:
        raise SystemExit("Stale 088 report. Run with --build")
    print(f"088 report OK ({len(blob)} bytes)")


HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CompactBoost · внешняя проверка 088</title>
<style>
:root{--ink:#17283a;--navy:#13283d;--teal:#00725c;--orange:#b04327;--gray:#56677a;--line:#dbe1e6;
--soft:#f4f6f7;--mint:#e1f4ec;--gold:#ffda8b;--active:#1853ac}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#fafaf7;font:15px/1.49 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:4px}a:hover{text-decoration-thickness:2px}
button,select{cursor:pointer;font:inherit;color:inherit;background:white;border:1px solid #c6d1d9;border-radius:8px;
padding:9px 13px}button:hover,select:hover{border-color:var(--active)}:focus-visible{outline:3px solid #3d8cff;outline-offset:3px}
h1,h2,h3,p{margin:0}h1,h2,h3{line-height:1.16;letter-spacing:-.03em}p+p{margin-top:10px}
h1{font-size:clamp(39px,5.1vw,65px);font-weight:620}h2{font-size:clamp(24px,3vw,32px);font-weight:630}
h3{font-size:21px}b,strong{font-weight:650}small,.hint{color:var(--gray);font-size:13px}
.wrap{width:min(1210px,93%);margin:auto}header{background:var(--navy);color:white}
nav,.flex,.switch,.links{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
nav,.flex{justify-content:space-between}nav{padding:18px 0;border-bottom:1px solid #385067}
nav a{text-decoration:none;color:#dae6ed;font-size:14px}nav a:hover{text-decoration:underline}
.links{gap:22px}.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:700}
nav .eyebrow,.hero .eyebrow{color:#92e7cb}.hero{padding:31px 0 36px;display:grid;grid-template-columns:1.5fr 1fr;gap:5%;align-items:center}
.hero p{font-size:clamp(16px,1.52vw,20px);line-height:1.47;max-width:680px;margin-top:12px;color:#dee8f1}
.hero strong{color:var(--gold)}.summary{border-left:1px solid #526779;padding:5px 0 5px 9%}
.summary b{font-size:clamp(19px,2.1vw,27px);display:block;letter-spacing:-.02em;margin-top:3px}
.summary p{margin-top:4px;font-size:15px}.switch{gap:4px;padding:4px;border-radius:10px;background:#e6ebef}
.switch button{border:0;background:transparent;padding:8px 14px;font-weight:600}
.switch button[aria-pressed=true]{background:white;box-shadow:0 1px 5px #17283a20;color:var(--active)}
section{padding:32px 0 36px;border-bottom:1px solid var(--line);scroll-margin-top:12px}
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
#forest td{padding-top:15px;padding-bottom:15px}#forest th:nth-child(4){width:29%}
#selection{padding:18px 20px;display:flex;flex-direction:column;justify-content:space-between;gap:9px}
.big{font-size:31px;font-weight:650;letter-spacing:-.03em}.statline{display:flex;justify-content:space-between;gap:10px;
font-size:14px;border-top:1px solid #e6eaef;padding:6px 0}.statline b{white-space:nowrap}
.note{padding:11px 13px;background:var(--soft);border-radius:8px;font-size:14px}.pass{background:var(--mint);color:var(--teal)}
.matrix{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;align-content:stretch}
.matrix button{padding:10px 12px;text-align:left;display:flex;flex-direction:column;justify-content:center;line-height:1.28;
border:1px solid var(--line);font-size:14px}.matrix button:hover{border-color:var(--active)}
.matrix b{font-size:20px;margin:6px 0}.matrix button[data-group=all]{background:#e8eef5}
.matrix [aria-pressed=true]{box-shadow:inset 0 0 0 2px var(--active);background:#eff6ff}
.matrix small{font-size:12px}.group-grid{display:grid;grid-template-columns:1.2fr 1fr;gap:15px;margin-top:18px}
.contrasts{padding:19px}.contrasts table{margin:10px 0}.contrasts th,.contrasts td{padding:10px 6px}
.tools{margin:26px 0 12px}label{font-size:13px;font-weight:600;display:inline-flex;align-items:center;gap:8px}
select{max-width:100%;font-size:14px;font-weight:500}.bars i{height:9px;top:6px;border-radius:1px}
#by-task{max-height:590px}#by-task thead th{position:sticky;top:0;z-index:4;border-bottom:1px solid #c8d3df}
#by-task th:nth-child(5){width:29%}#by-task td{padding-top:8px;padding-bottom:8px}
#by-task details{white-space:normal}.detail td{text-align:right}.detail>td{padding:12px 20px!important;background:#f2f6fa}
.detail table{font-size:13px;background:white}.detail th{position:static!important;width:auto!important}
.detail td:first-child{text-align:left}.detail p{text-align:left;white-space:normal}
#scope{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;padding:13px 15px;background:#e8eef5}
#cost{margin:18px 0 10px}#cost tr:first-child{background:var(--mint)}#cost th,#cost td{padding:13px 11px}
details{margin-top:15px}summary{cursor:pointer;font-weight:600}details p{margin-top:9px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:15px 0 0}.cols p{font-size:14px;color:var(--gray)}
footer{padding:25px 0 35px;color:var(--gray);font-size:14px}footer .links{gap:9px 18px;margin-bottom:12px}
@media(max-width:1050px){
.grid,.group-grid{grid-template-columns:1fr}#selection{display:grid;grid-template-columns:1fr 1fr;gap:10px 25px;align-items:center}
#selection .note{grid-column:1/-1}.matrix button{padding:12px 15px}.hero{grid-template-columns:1.4fr 1fr}}
@media(max-width:710px){.hero,.cols{display:block}.summary{border:0;border-top:1px solid #526779;padding:16px 0 0;margin-top:16px}
nav .links{gap:15px}.hero{padding:22px 0}.wrap{width:93%}.hero p{font-size:16px}.summary p{font-size:14px}
section{padding:25px 0}.switch{width:100%;flex-wrap:nowrap}.switch button{flex:1;padding:8px 4px;font-size:13px}
#selection{display:flex;align-items:stretch}.matrix{gap:4px}.matrix button{font-size:12px;padding:8px 6px;min-width:0}
.matrix small{font-size:11px}.matrix b{font-size:clamp(13px,3.8vw,18px)}.matrix span{min-height:30px}
label{display:flex;flex-wrap:wrap}.contrasts{padding:13px}.contrasts td,.contrasts th{font-size:12px}
th,td{font-size:13px;padding:10px 8px}#forest th,#forest td{padding:10px 8px}.cols p+p{margin-top:10px}}
@media print{.scroll,#by-task{max-height:none;overflow:visible}nav,.tools select{display:none}.grid,.group-grid{display:block}
header{background:white!important}header *{color:#17283a!important}.panel{break-inside:avoid}*{print-color-adjust:exact}
table,td,th,td small{font-size:10px!important}th,td{padding:5px!important}.axis,.bars{min-width:85px}.matrix{margin-bottom:10px}}
</style>
</head>
<body>
<header><div class="wrap">
<nav><div class="eyebrow">BoostPaths &nbsp; / &nbsp; Опыт 088</div>
<div class="links"><a href="#main">Сравнение</a><a href="#groups">Группы</a><a href="#tasks">Задачи</a><a href="#budget">Затраты</a></div></nav>
<div class="hero"><div>
<h1>CompactBoost</h1>
<p>В первом запуске средняя Log Loss ниже, чем у всех трёх библиотек. Заранее заданный критерий преимущества выполнен <strong>только в паре с LightGBM</strong>.</p>
</div><div class="summary"><div class="eyebrow">Внешняя проверка</div>
<b>30 задач × 3 разбиения</b>
<p>Лучший средний ранг у CompactBoost. Минимальная средняя потеря у PulseBoost. Ранг учитывает порядок мест, а средняя потеря — ещё и величину ошибок.</p>
</div></div></div></header>
<noscript>Для интерактивного просмотра включите JavaScript. Исходные таблицы доступны по ссылкам внизу.</noscript>
<main class="wrap">
<section id="main">
<div class="flex"><h2>Потеря на всей панели</h2>
<div class="switch" role="group" aria-label="Режим сравнения">
<button data-stage="first" aria-pressed="true">Первый запуск</button>
<button data-stage="ensemble" aria-pressed="false">Общий лимит CPU</button></div></div>
<p id="intro"></p>
<div class="grid">
<div class="panel scroll" id="forest"></div>
<div class="panel" id="selection" aria-live="polite"></div></div>
<p class="hint">Слева от нуля лучше CompactBoost. Каждая точка показывает среднюю разность потерь, отрезок — парный t-интервал. У каждой задачи равный вес после усреднения по трём разбиениям. Выбор соперника меняет подробности и таблицы ниже.</p>
<details><summary>Как проверяли преимущество</summary>
<p>В первом запуске верхняя граница интервала должна быть ниже нуля. Среднее Δ должно оставаться отрицательным при исключении любой одной задачи. Для общего вывода по семейству нужны положительные результаты во всех его парах. Этого нет ни в одном семействе.</p>
<p>Поправка Бонферрони даёт двусторонние интервалы 98,33% для трёх библиотек и 97,5% для двух внутренних сравнений. Для совокупности пяти сравнений контроль ошибки на уровне 5% не заявлен. Победа соответствует Δ &lt; −10⁻¹², поражение — Δ &gt; 10⁻¹², остальные случаи считаются ничьей.</p>
<p>Относительное снижение равно единице минус отношение средних потерь. Для проверки запаса в 1% в таблице эффектов дан верхний предел интервала для потери CompactBoost минус 0,99 потери соперника. Он положителен во всех пяти первичных парах.</p></details>
</section>
<section id="groups">
<div class="flex"><h2>Размер и ширина таблиц</h2>
<label>Пара <select id="pair" aria-label="Сравнить методы"></select></label></div>
<p id="group-intro"></p>
<div class="group-grid"><div class="matrix" id="matrix" role="group" aria-label="Фильтр задач по размеру и ширине"></div>
<div class="panel contrasts"><h3>Различия между группами</h3><div id="contrasts" class="scroll"></div>
<p class="hint">Положительный сдвиг означает ухудшение относительного результата первого метода. Интервалы Уэлча 95% без поправки на число срезов. Группы малы и различаются по составу, причинный вывод о роли ширины или размера невозможен.</p></div></div>
<p class="hint">Границы заданы заранее по средним размерам обучающей части. Широкие таблицы имеют более 25 признаков после кодирования, большие — более 2 000 строк обучения. В ячейках указаны средняя Δ и число побед из всех задач группы. Выберите ячейку, чтобы рассмотреть отдельные задачи.</p>
<div class="flex tools" id="tasks"><h3>Разности по задачам</h3><div class="flex">
<label>Порядок <select id="sort"><option value="abs">По модулю Δ</option><option value="asc">Сначала выигрыши</option><option value="desc">Сначала проигрыши</option><option value="size">По размеру обучения</option><option value="name">По алфавиту</option></select></label>
<button id="reset">Все задачи</button></div></div>
<div class="panel"><div id="scope" aria-live="polite"></div><div class="scroll" id="by-task"></div></div>
<p class="hint">Нажмите на имя задачи для просмотра разбиений. Масштаб полос общий для задач выбранной пары, включая скрытые фильтром. Средние размеры обучения и число признаков приведены с округлением. Изменения ROC AUC также считаются как первый метод минус второй, но для AUC большее значение лучше.</p>
</section>
<section id="budget">
<div class="flex"><h2>Качество и цена повторов</h2><span class="eyebrow" id="cost-mode"></span></div>
<p id="cost-intro"></p><div id="cost" class="panel scroll"></div>
<p id="totals" class="hint"></p>
<details><summary>Что входит в замеры CPU</summary>
<p>Один поток на модель. Учитываются внутреннее разбиение, подбор и повторное обучение двух траекторий. Загрузка, прогрев, компиляция, внешнее прогнозирование, хеширование и расчёт метрик вынесены за таймер. Время прогноза приведено по настенным часам для принятых экземпляров на всём тестовом блоке.</p>
<p>После первого экземпляра общий лимит для задачи и семени равен максимуму из 0,25 с и шести первых времён CPU. Для новой попытки нужен остаток не меньше 1/64 с и 90% средней стоимости принятого экземпляра. Всего разрешено до 16 попыток. Первая попытка сверх лимита оплачивается, её прогноз исключается, повторы прекращаются. Количество повторов зависит от машины и нагрузки.</p></details>
</section>
<section><h2>Границы вывода</h2>
<div class="cols"><p><b>Круг задач.</b> Отобраны 30 публичных таблиц из OpenML, UCI и Rdatasets. В четырёх случаях взята подвыборка до 20 000 строк. Профили с одинаковыми признаками сохранялись вместе. Общие источники, редкие классы и неполная информация о повторных наблюдениях ограничивают переносимость результата.</p>
<p><b>Сопоставимость.</b> Все шесть методов получили одни и те же матрицы и два пути обучения с выбором длин и весов на внутренней проверке. Для каждой библиотеки взяты две конфигурации. Широкий подбор параметров и собственное кодирование категорий библиотеками здесь не проверялись. Объяснимость этот опыт не измеряет.</p></div>
</section>
</main>
<footer class="wrap"><div class="links">
<a href="../../research/088.md">Разбор 088</a>
<a href="../../research/holdout088/plan.md">План</a><a href="../../research/holdout088/sources.md">Происхождение данных</a>
<a href="effects.csv">Эффекты</a><a href="tasks.csv">Задачи</a><a href="strata.csv">Группы</a>
<a href="heterogeneity.csv">Контрасты</a><a href="cost.csv">CPU</a><a href="protocol.json">Протокол</a><a href="checksums.json">SHA-256</a></div>
Весь отчёт работает локально. Ссылки на исходные материалы открываются из каталога проекта.</footer>
<script>
'use strict';
const D=__DATA__;
const $=id=>document.getElementById(id);
const names={compact:'CompactBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',pulse:'PulseBoost',trees:'Trees'};
const rivals=['catboost','lightgbm','xgboost','pulse','trees'];
const pairs=rivals.map(r=>['compact',r]).concat([['pulse','catboost']]);
const groups={all:'Все задачи',narrow:'Узкие',wide:'Широкие',small:'Малые',small_narrow:'Малые узкие',
  small_wide:'Малые широкие',large:'Большие',large_narrow:'Большие узкие',large_wide:'Большие широкие'};
let stage='first', pair=1, group='all', opened='', order='abs';
const mode=()=>stage==='first'?'Первый запуск':'Общий лимит CPU';
const fmt=(x,n=5)=>x==null?'—':Number(x).toFixed(n).replace('.',',').replace('-','−');
const sign=(x,n=5)=>x==null?'—':(x>0?'+':'')+fmt(x,n);
const count=x=>Math.round(x).toLocaleString('ru-RU');
const tone=x=>x < -1e-12?'win':x > 1e-12?'loss':'muted';
const range=(l,h)=>l==null||h==null?'—':'['+sign(l)+'; '+sign(h)+']';
const effect=(m,s=stage)=>D.effects.find(x=>x.model===m&&x.stage===s);
const focused=x=>x.stage===stage&&x.model===pairs[pair][0]&&x.reference===pairs[pair][1];
const current=()=>pairs[pair].map(m=>names[m]).join(' − ');
const fraction=x=>x.wins+' / '+x.ties+' / '+x.losses;
const stat=(k,v)=>'<div class="statline"><span>'+k+'</span><b>'+v+'</b></div>';
const rows=(head,body)=>'<table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table>';
const cells=(fields,cls='')=>'<tr class="'+cls+'">'+fields.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
const axis=n=>'<div class="axis-label"><span>−'+fmt(n,3)+'</span><span>0</span><span>+'+fmt(n,3)+'</span></div>';
function summary(){
  const initial=stage==='first', main=effect('compact'), records=rivals.map(r=>effect(r));
  $('intro').innerHTML=initial
    ?'Первичная проверка. У CompactBoost средняя Log Loss <b>'+fmt(main.logloss)+'</b>. Меньшая потеря означает более точную вероятностную оценку в среднем.'
    :'Вторичное сравнение. Усредняются логиты принятых попыток. У CompactBoost средняя Log Loss <b>'+fmt(main.logloss)+'</b>. Все интервалы в этом режиме описательны.';
  const scale=Math.ceil(Math.max(...records.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1000)/1000;
  const pos=x=>50+50*x/scale;
  $('forest').innerHTML=rows(['Соперник','Log Loss','Средняя Δ',axis(scale),'Интервал','В / Н / П'],records.map((r,i)=>{
    const line='<div class="axis '+tone(r.delta)+'"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><b style="left:'+pos(r.delta)+'%"></b></div>';
    return cells(['<button data-pair="'+i+'" aria-pressed="'+(i===pair)+'">'+names[r.model]+'</button>',
      fmt(r.logloss),'<b class="'+tone(r.delta)+'">'+sign(r.delta)+'</b>',line,range(r.low,r.high)+'<small>'+fmt(100*r.level,2)+'%</small>',fraction(r)],i===pair?'selected':'');
  }));
  const r=records[pair];
  if(!r){
    $('selection').innerHTML='<div><h3>PulseBoost − CatBoost</h3><p class="lead">Дополнительная пара для анализа ширины и размера. В таблице слева по-прежнему показаны пять сравнений CompactBoost.</p></div><div class="note">Выберите соперника в таблице, чтобы вернуться к паре с CompactBoost.</div>';
    return;
  }
  $('selection').innerHTML='<div><small>'+current()+'</small><div class="big '+tone(r.delta)+'">'+sign(r.delta)+'</div><p class="hint">Средняя Δ Log Loss</p></div>'+
    '<div>'+stat('Снижение потери',sign(100*r.reduction,2)+'%')+stat('Медиана Δ',sign(r.median))+
    stat('Победы / ничьи / поражения',fraction(r))+stat('Проигрыши свыше 0,01',r.harm_01)+
    '<div class="hint">Средняя Δ без одной задачи</div><b>'+range(r.loo_low,r.loo_high)+'</b></div>'+
    '<div class="note '+(r.confirmed?'pass':'')+'">'+(!initial?'Описательный результат при общем лимите CPU.':r.confirmed?'Критерий преимущества выполнен.':'Критерий преимущества не выполнен.')+'</div>';
}
function paired(){
  const [a,b]=pairs[pair], t=D.tasks.filter(x=>x.stage===stage);
  const ref=new Map(t.filter(x=>x.model===b).map(x=>[x.task,x]));
  return t.filter(x=>x.model===a).map(x=>{
    const y=ref.get(x.task), size=x.n_train>2000?'large':'small', width=x.features>25?'wide':'narrow';
    return {task:x.task, x,y,d:x.logloss-y.logloss,auc:x.auc-y.auc,group:['all',size,width,size+'_'+width]};
  });
}
function strata(){
  const table=D.strata.filter(focused), diff=D.heterogeneity.filter(focused), data=paired();
  const total={tasks:data.length,delta:data.reduce((a,r)=>a+r.d,0)/data.length,wins:data.filter(r=>r.d< -1e-12).length};
  $('group-intro').innerHTML='<b>'+mode()+' · '+current()+'</b>. Отрицательная Δ в пользу '+names[pairs[pair][0]]+'. Анализ групп исследовательский.';
  $('matrix').innerHTML=Object.entries(groups).map(([key,title])=>{
    const cell=key==='all'?total:table.find(x=>x.group===key);
    return '<button data-group="'+key+'" aria-pressed="'+(key===group)+'"><span>'+title+'</span><b class="'+tone(cell.delta)+'">'+sign(cell.delta)+'</b><small>побед '+cell.wins+' из '+cell.tasks+'</small></button>';
  }).join('');
  const labels={wide:'Широкие − узкие',large:'Большие − малые',small_wide:'Широкие − узкие<br><small>Среди малых</small>',large_wide:'Широкие − узкие<br><small>Среди больших</small>'};
  $('contrasts').innerHTML=rows(['Группы','Сдвиг Δ','Интервал 95%'],diff.map(x=>cells([labels[x.right],sign(x.difference),range(x.low,x.high)])));
}
function detail(task){
  const [a,b]=pairs[pair], cpu=stage==='ensemble';
  const lines=D.seeds.map(seed=>{
    const record=m=>D.splits[task+'/'+m+'/'+seed], x=record(a),y=record(b);
    const attempt=r=>r.members+' / '+r.attempts;
    const time=r=>fmt(cpu?r.spent:r.initial,3);
    return cells([seed,count(x.train)+' / '+count(x.test),x.features,fmt(x[stage]),fmt(y[stage]),sign(x[stage]-y[stage]),
      time(x)+' · '+time(y),...(cpu?[fmt(x.limit,3),attempt(x)+' · '+attempt(y)]:[])]);
  });
  return '<tr class="detail"><td colspan="8"><p class="hint">'+D.labels[task]+' · '+current()+
    (cpu?'. Для каждого метода указаны принятые экземпляры / все попытки. Стоимость включает исключённые попытки.':'. Время обучения дано в порядке методов.')+
    '</p>'+rows(['Семя','Обучение / тест','Признаки',names[a],names[b],'Δ Log Loss','CPU, с',...(cpu?['Лимит, с','Попытки']:[])],lines)+'</td></tr>';
}
function tasks(){
  const all=paired(), subset=all.filter(x=>x.group.includes(group));
  const stats=D.strata.find(x=>focused(x)&&x.group===group);
  const mean=subset.reduce((s,x)=>s+x.d,0)/subset.length;
  const scale=Math.max(.001,Math.ceil(Math.max(...all.map(x=>Math.abs(x.d)))*1000)/1000);
  const [a,b]=pairs[pair];
  const sorters={abs:(u,v)=>Math.abs(v.d)-Math.abs(u.d),asc:(u,v)=>u.d-v.d,desc:(u,v)=>v.d-u.d,
    size:(u,v)=>v.x.n_train-u.x.n_train,name:(u,v)=>u.task.localeCompare(v.task)};
  subset.sort(sorters[order]);
  $('scope').innerHTML='<b>'+groups[group]+' · '+subset.length+' из '+all.length+'</b><span>'+current()+'</span><span>'+mode()+'</span>'+
    '<span>Средняя Δ <b class="'+tone(mean)+'">'+sign(mean)+'</b></span>'+(stats?'<span>95% t-интервал '+range(stats.low,stats.high)+'</span>':'');
  $('by-task').innerHTML=rows(['Задача','Обучение<small>строк × признаков</small>',names[a],names[b],axis(scale),'Δ Log Loss','Δ ROC AUC','CPU, с<small>принятые</small>'],
    subset.map(r=>{
      const w=50*Math.abs(r.d)/scale, active=opened===r.task;
      const bar='<div class="bars '+tone(r.d)+'"><i style="left:'+(r.d<0?50-w:50)+'%;width:'+w+'%"></i></div>';
      return cells(['<button data-task="'+r.task+'" aria-expanded="'+active+'">'+(active?'− ':'+ ')+r.task+'</button><small>'+D.labels[r.task]+'</small>',
        count(r.x.n_train)+' × '+fmt(r.x.features,1),fmt(r.x.logloss),fmt(r.y.logloss),bar,
        '<b class="'+tone(r.d)+'">'+sign(r.d,6)+'</b>',sign(r.auc),fmt(r.x.cpu,3)+' · '+fmt(r.y.cpu,3)],active?'selected':'')+(active?detail(r.task):'');
    }));
}
function cost(){
  const cpu=stage==='ensemble', jobs=Object.keys(D.labels).length*D.seeds.length;
  const header=['Метод','Log Loss','ROC AUC','Brier','Ранг','Прогноз<small>мс</small>','CPU<small>принятые, с</small>'];
  if(cpu)header.push('Принято<small>в среднем</small>','Отказов<small>из '+jobs+'</small>','Принято 16<small>из '+jobs+'</small>','CPU<small>отказы, с</small>','CPU<small>всего, с</small>');
  $('cost-mode').textContent=mode();
  $('cost-intro').textContent='Средние значения по '+jobs+' разбиениям для каждого метода. Ранг рассчитан по '+Object.keys(D.labels).length+' задачам. '+
    (cpu?'Средний лимит равен '+fmt(D.cost[0].limit,3)+' с на метод. В последнем столбце учтены все попытки, включая исключённые.':'Каждая попытка включает две траектории и повторное обучение. Переключите режим для просмотра повторов и исключённых попыток.');
  $('cost').innerHTML=rows(header,['compact',...rivals].map(m=>{
    const x=effect(m), y=D.cost.find(t=>t.model===m);
    const fields=['<b>'+names[m]+'</b>',fmt(x.logloss),fmt(x.auc),fmt(x.brier),fmt(x.mean_rank,2),fmt(1000*x.predict,2),fmt(x.cpu,3)];
    if(cpu)fields.push(fmt(x.members,2),count(y.overrun*jobs),count(y.capped*jobs),fmt(y.excluded_cpu,3),'<b>'+fmt(y.total_cpu,3)+'</b>');
    return cells(fields);
  }));
  const r=Object.values(D.splits);
  const attempts=r.reduce((s,x)=>s+x.attempts,0), accepted=r.reduce((s,x)=>s+x.members,0), time=r.reduce((s,x)=>s+x.spent,0);
  $('totals').textContent='За весь опыт выполнено '+count(attempts)+' попыток, включая '+count(r.length)+' первых. Принято '+count(accepted)+', исключено '+count(attempts-accepted)+'. Суммарное CPU обучения с исключёнными попытками составило '+fmt(time,2)+' с.';
}
function draw(){
  document.querySelectorAll('[data-stage]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.stage===stage)));
  $('pair').value=String(pair);
  summary(); strata(); tasks(); cost();
}
$('pair').innerHTML=pairs.map(([a,b],i)=>'<option value="'+i+'">'+names[a]+' − '+names[b]+'</option>').join('');
$('pair').onchange=e=>{pair=Number(e.target.value);draw()};
$('sort').onchange=e=>{order=e.target.value;opened='';tasks();$('by-task').scrollTop=0};
$('reset').onclick=()=>{group='all';opened='';strata();tasks();$('by-task').scrollTop=0};
document.addEventListener('click',event=>{
  const button=event.target.closest('button');
  if(!button)return;
  const d=button.dataset;
  if(d.stage){stage=d.stage;draw();return}
  if(d.pair!==undefined){pair=Number(d.pair);draw();$('forest').querySelector('[data-pair="'+pair+'"]').focus({preventScroll:true});return}
  if(d.group){group=d.group;opened='';strata();tasks();$('by-task').scrollTop=0;
    $('matrix').querySelector('[data-group="'+group+'"]').focus({preventScroll:true});return}
  if(d.task){
    const y=button.getBoundingClientRect().top;
    opened=opened===d.task?'':d.task;
    tasks();
    const next=$('by-task').querySelector('[data-task="'+d.task+'"]');
    next.focus({preventScroll:true});
    $('by-task').scrollTop+=next.getBoundingClientRect().top-y;
  }
});
draw();
</script>
</body></html>
'''


if __name__ == "__main__":
    main()
