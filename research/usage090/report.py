"""Build the offline, read-only view of experiments 090 and 092."""

import argparse
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "results" / "090"
REPORT = "CompactBoostSix.html"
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


STRESS = ROOT.parent / "092"
# Only finished, published data are read. The 092 fingerprints are also
# independently pinned in tests/test_large092_run.py.
ARCHIVE = {
    "means.csv": "d292bc0928fd9cfc0787632532a3a83d4c2ea7fd2fb28917e99802d456dd7d4b",
    "protocol.json": "2b4912a31f1492ed2c85694c5cc82776a478991b3f4459652d346b8242c4e9a6",
    "runs.jsonl": "535376ef0044989005bf74aa1e9e8318127cb4a56d84d6eba1473ec0bbf043db",
    "tasks.csv": "234f20baacc4d039192b16434333c0d8d3c7ff167d07bb92660782f38c42c13c",
}


def _table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return [{k: _value(v) for k, v in row.items()} for row in csv.DictReader(src)]


def _check(root, hashes):
    for name, digest in hashes.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed result file {name}")


def data(root=ROOT, stress=STRESS):
    checksums = json.loads((root / "checksums.json").read_bytes())
    if set(checksums) != {"means.csv", "tasks.csv", "effects.csv", "runs.jsonl.gz", "protocol.json"}:
        raise ValueError("Incomplete 090 manifest")
    _check(root, checksums)
    _check(stress, ARCHIVE)
    protocol = json.loads((root / "protocol.json").read_bytes())
    other = json.loads((stress / "protocol.json").read_bytes())
    if other["setup"]["paths"] != protocol or set(protocol["tasks"]) != set(LABELS):
        raise ValueError("Incompatible experiments")
    paths = {}
    for folder, name, reader in [(root, "runs.jsonl.gz", gzip.open), (stress, "runs.jsonl", open)]:
        with reader(folder / name, "rt", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["model"] != "compact":
                    continue
                seed = record.get("seed", other["setup"]["seed"])
                key = f'{record["task"]}/{seed}'
                if key in paths:
                    raise ValueError(f"Duplicate record for {key}")
                paths[key] = {k: record[k] for k in ("rounds", "evaluated", "weights", "prior_weights")}
    expected = {f"{t}/{s}" for t in LABELS for s in protocol["seeds"]}
    expected.update(f"{t}/92011" for t in other["data"])
    if set(paths) != expected or len(paths) != 94:
        raise ValueError("Incomplete path archive")
    payload = dict(labels=LABELS, seeds=protocol["seeds"], paths=paths, specs=protocol["compact"],
                   means=_table(root / "means.csv"), tasks=_table(root / "tasks.csv"),
                   effects=_table(root / "effects.csv"), large=_table(stress / "tasks.csv"),
                   summary=_table(stress / "means.csv"), stress=list(other["data"]))
    if (len(payload["tasks"]) != 150 or len(payload["large"]) != 20
            or min(payload["means"], key=lambda r: r["six"])["model"] != "pulse"
            or min(payload["summary"], key=lambda r: r["six_logloss"])["model"] != "catboost"
            or sum(r["scheme"] == "6v6" and r["high"] < 0 for r in payload["effects"]) != 3):
        raise ValueError("Review results before publishing")
    return payload


def render(root=ROOT, stress=STRESS):
    raw = json.dumps(data(root, stress), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return HTML.replace("__DATA__", raw.replace("<", r"\u003c")).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Write the offline report")
    mode.add_argument("--check", action="store_true", help="Verify inputs and exact report bytes")
    args = parser.parse_args()
    output = ROOT / REPORT
    blob = render()
    if args.build:
        output.write_bytes(blob)
    elif output.read_bytes() != blob:
        raise SystemExit("Stale CompactBoostSix report. Rebuild with --build")
    print(f"090 + 092 report OK ({len(blob)} bytes)")


HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CompactBoostSix · 090 и 092</title>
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
#summary92 tr:nth-last-child(-n+2),#timing tr:first-child{background:#e6f4f0;font-weight:600}
#summary92 tr:last-child,#timing tr:first-child{background:#eef4fb}
#summary92 td:not(:first-child),#timing td:not(:first-child){font-size:14px}
#summary92 th,#summary92 td{padding:11px 14px}
#summary92 .focus{color:var(--active);text-decoration:underline;text-underline-offset:3px}
#timing .highlight{color:var(--active);font-weight:600}
#weights td{padding:9px 13px}.tube{display:inline-block;vertical-align:middle;border-radius:3px;background:#e6edf2;
height:9px;width:clamp(54px,10vw,150px);margin-right:12px;overflow:hidden;text-align:left}
.tube i{display:block;height:100%;background:#167aac}.tube i.hybrid{background:#15866b}
.weight-val{display:inline-block;width:64px}.legend{display:flex;flex-wrap:wrap;gap:5px 18px;align-items:center}
#weights td:first-child{font-weight:650}summary{cursor:pointer;font-weight:600}details{margin-top:13px}
details p{font-size:14px;max-width:1000px;color:var(--gray);margin-top:9px}
.subtle{font-weight:500;font-size:14px;color:var(--gray)}
#mode92 button{font-size:14px}.secondary{font-size:13px;padding:7px 10px}
@media(max-width:1110px){
.grid{grid-template-columns:1fr}#selection{display:grid;grid-template-columns:1fr 1fr;gap:8px 25px;align-items:center}
#selection .note{grid-column:1/-1}.hero{grid-template-columns:1.4fr 1fr}}
@media(max-width:720px){.hero{display:block}.summary{border:0;border-top:1px solid #526779;padding:13px 0 0;margin-top:15px}
nav .links{gap:14px}.hero{padding:20px 0}.wrap{width:93%}.hero p{font-size:16px}.summary p{font-size:14px}
section{padding:21px 0}.switch{width:100%;flex-wrap:nowrap}.switch button,#mode92 button{flex:1;padding:8px 3px;font-size:13px}
#selection{display:flex;align-items:stretch}label{display:flex;flex-wrap:wrap}.pair{gap:8px}
th,td,#forest td,#forest th{font-size:13px;padding:10px 8px}#by-task th:first-child,#by-task td:first-child{max-width:140px;white-space:normal}}
@media print{.scroll,#by-task{max-height:none;overflow:visible}nav{display:none}.grid{display:block}
header{background:white!important}header *{color:#17283a!important}.panel{break-inside:avoid}*{print-color-adjust:exact}
table,td,th,td small{font-size:10px!important}th,td{padding:5px!important}.axis,.bars{min-width:85px}}
</style></head>
<body>
<header><div class="wrap">
<nav><div class="eyebrow">BoostPaths &nbsp; / &nbsp; 090 + 092</div>
<div class="links"><a href="#main">Сравнение</a><a href="#stress">Крупные выборки</a><a href="#tasks">Задачи</a><a href="#budget">CPU</a><a href="#paths">Веса путей</a></div></nav>
<div class="hero"><div>
<h1>CompactBoostSix</h1>
<p>На 30 задачах средняя Log Loss ниже, чем у трёх библиотек с шестью путями, <strong>на 1,29–1,62%</strong>. Лучший средний ранг у CompactBoostSix, минимальная средняя потеря у PulseBoost.</p>
</div><div class="summary"><div class="eyebrow">Отдельная проверка · 092</div>
<b>376 523 новые строки</b>
<p>На четырёх крупных выборках все три библиотеки впереди по средней потере. CatBoost выиграл три задачи, CompactBoostSix — одну.</p>
</div></div></div></header>
<noscript>Для интерактивного просмотра включите JavaScript. Исходные таблицы доступны по ссылкам внизу.</noscript>
<main class="wrap">
<section id="main">
<div class="flex"><h2>090 · 30 задач, по 3 разбиения</h2>
<div class="switch" role="group" aria-label="Число путей у CompactBoost и соперника">
<button data-stage="2v2">2 против 2</button><button data-stage="6v6">6 против 6</button><button data-stage="2v6">2 против 6</button></div></div>
<p class="lead" id="intro"></p>
<div class="grid"><div class="panel scroll" id="forest"></div><div class="panel" id="selection" aria-live="polite"></div></div>
<p>Δ равна потере CompactBoost минус потеря соперника. Слева от нуля лучше CompactBoost. Точки показывают среднюю Δ, отрезки — парные t-интервалы по задачам. В / Н / П — победы, ничьи и поражения CompactBoost.</p>
<details><summary>Какие выводы допускает проверка</summary>
<p>В <a href="../088/CompactBoost.html">первичном сравнении 088</a> с двумя путями критерий преимущества выполнен только против LightGBM. Для повторного анализа 090 использованы те же данные. Интервалы 090 описательные, 98,33% для трёх библиотек с поправкой Бонферрони и 95% для PulseBoost. В 088 для PulseBoost применялся уровень 97,5%.</p>
<p>Одна единица анализа — среднее трёх разбиений одной задачи. Все 30 задач имеют одинаковый вес. Ничьей считается |Δ| ≤ 10⁻¹². Относительное снижение рассчитано по отношению средних потерь. При шести путях ни для одной библиотеки нельзя уверенно заявить выигрыш хотя бы 1% по границам интервала для этой величины.</p>
<p>Во всех методах использованы общая матрица признаков, одинаковые внутренние разбиения и заранее заданные конфигурации. Произвольный поиск параметров и нативное кодирование категорий библиотеками здесь не проверялись.</p></details>
</section>
<section id="stress">
<div class="flex"><h2>092 · Четыре крупных выборки</h2>
<div class="switch" id="mode92" role="group" aria-label="Число путей в обоих опытах">
<button data-stage="2v2">2 против 2</button><button data-stage="6v6">6 против 6</button><button data-stage="2v6">2 против 6</button></div></div>
<p id="info92" class="lead"></p>
<div class="panel scroll pad" id="summary92"></div>
<p>Одно разбиение на источник. Старые строки и совпадающие профили исключены. Возможны повторные клиенты и общие рейсы. Обе панели рассматриваются отдельно. Четырёх задач мало для общего вывода.</p>
</section>
<section id="tasks">
<div class="flex"><h2>090 · Вклад каждой задачи</h2>
<div class="pair"><label>Соперник <select id="rival"></select></label>
<label>Порядок <select id="sort"><option value="abs">По модулю Δ</option><option value="asc">Сначала выигрыши</option><option value="desc">Сначала проигрыши</option><option value="name">По алфавиту</option></select></label>
<button class="secondary" id="reset">Все 30</button></div></div>
<div class="panel pad"><div class="callout" id="scope" aria-live="polite"></div><div class="scroll" id="by-task"></div></div>
<p>«Без задачи» показывает среднюю Δ по остальным 29. Временно исключите одну задачу для проверки влияния. Исходные интервалы и остальные таблицы сохраняют все задачи. Время CPU указано в порядке методов. Имя задачи открывает веса путей.</p>
</section>
<section id="budget"><div class="flex"><h2>Качество и затраты</h2><span class="label" id="cost-mode"></span></div>
<p class="lead" id="cost-intro"></p>
<div class="panel pad scroll" id="timing"></div>
<p>CPU обучения в секундах на подгонку. Время двух путей взято из 088, шести — из 090 и 092. В 092 оба прогноза рассчитаны в одном запуске. Пик памяти включает прогрев и чтение данных. ¹ Ранг рассчитан среди пяти методов с тем же числом путей.</p>
<details><summary>Изменения от двух до шести путей в 090</summary><div id="expansion" class="panel scroll pad"></div>
<p>Δ внутри одного метода равна потере шести путей минус потеря двух. Все пять 99% интервалов включают ноль. Сравнение с конкурентами не устанавливает самостоятельный эффект расширения.</p></details>
</section>
<section id="paths">
<div class="flex"><h2>Как складывается прогноз</h2><div class="pair">
<label>Задача <select id="dataset"></select></label><label>Разбиение <select id="seed"></select></label></div></div>
<p class="lead">У CompactBoostSix три древесные и три гибридные траектории. Длина и вес каждой зависят от внутренней Log Loss. Модель усредняет логиты с этими весами и применяет сигмоиду.</p>
<div class="panel pad"><div id="path-caption" class="callout" aria-live="polite"></div><div id="weights" class="scroll"></div></div>
<p>Веса описывают доли траекторий в сумме логитов. Для объяснений пройдены 6 из 9 проверок с библиотеками в <a href="../../research/093.md">опыте 093</a> и 4 из 9 при <a href="../../research/095.md">шести путях у всех в 095</a>. В 095 допуск по устойчивости трёх ведущих признаков после переобучения не подтверждён ни для одной библиотеки.</p>
<details><summary>Как выбраны веса и длины</summary>
<p>Внутри пути каждый раунд получает вес, зависящий от потери на внутренней проверке, её объёма и убывающего приоритета длин. Выбирается взвешенная медиана номеров раундов. Путь получает вес по сумме оценок всех своих длин, нормированной среди двух или шести путей. Длины первых двух при этом остаются прежними. Все пути обучаются заново на всей внешней обучающей части. Тестовые метки в выборе не участвуют.</p>
<p>Максимум 768 шагов, остановка после 50 шагов без улучшения. У гибридов возможны проекции и произведения знаков. Вес гибридного пути сам по себе не показывает, сколько таких поправок вошло в прогноз.</p></details>
</section>
</main>
<footer class="wrap"><div class="links"><a href="../088/CompactBoost.html">Отчёт 088</a><a href="../../research/090.md">Разбор 090</a><a href="../../research/092.md">Разбор 092</a>
<a href="tasks.csv">Задачи 090</a><a href="effects.csv">Интервалы 090</a><a href="../092/tasks.csv">Задачи 092</a><a href="../../src/boostpaths/compact_six.py">Классификатор</a><a href="../../research/usage090/verify.py">Проверка</a></div>
<p class="pad">Интерактивная часть работает без интернета. Ссылки открывают файлы проекта.</p></footer>
<script>
'use strict';
const D=__DATA__;
const $=id=>document.getElementById(id);
const names={compact:'CompactBoost',catboost:'CatBoost',lightgbm:'LightGBM',xgboost:'XGBoost',pulse:'PulseBoost'};
const rivals=['catboost','lightgbm','xgboost','pulse'], methods=['compact',...rivals];
let stage='6v6', rival='catboost', skipped='', order='abs', task='airservice', seed=88011;
const N=m=>Number(stage[m==='compact'?0:2]);
const key=m=>N(m)===6?'six':'two';
const name=m=>m==='compact'&&N(m)===6?'CompactBoostSix':names[m];
const label=()=>stage[0]+' против '+stage[2];
const fmt=(x,n=5)=>x==null?'—':Number(x).toFixed(n).replace('.',',').replace('-','−');
const sign=(x,n=5)=>x==null?'—':(x>0?'+':'')+fmt(x,n);
const count=x=>Math.round(x).toLocaleString('ru-RU');
const tone=x=>x < -1e-12?'win':x > 1e-12?'loss':'muted';
const range=(l,h)=>'['+sign(l)+'; '+sign(h)+']';
const effect=m=>D.effects.find(x=>x.scheme===stage&&x.reference===m);
const mean=m=>D.means.find(x=>x.model===m);
const pair=()=>name('compact')+' − '+name(rival);
const fraction=x=>x.wins+' / '+x.ties+' / '+x.losses;
const stat=(k,v)=>'<div class="statline"><span>'+k+'</span><b>'+v+'</b></div>';
const rows=(head,body)=>'<table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table>';
const cells=(fields,cls='')=>'<tr class="'+cls+'">'+fields.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
const axis=n=>'<div class="axis-label"><span>−'+fmt(n,3)+'</span><span>0</span><span>+'+fmt(n,3)+'</span></div>';
const options=values=>values.map(([id,text])=>'<option value="'+id+'">'+text+'</option>').join('');
function summary(){
  const desc={'6v6':'Исследовательское сравнение на данных 088. У всех методов шесть путей.',
    '2v2':'Первый запуск 088 с двумя путями. Здесь интервалы рассчитаны по правилам 090.',
    '2v6':'Дополнительный срез. Два пути CompactBoost сравниваются с шестью путями каждого соперника.'};
  $('intro').innerHTML=desc[stage]+' У '+name('compact')+' средняя Log Loss <b>'+fmt(mean('compact')[key('compact')])+'</b>.';
  const records=rivals.map(effect);
  const scale=Math.ceil(Math.max(...records.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1000)/1000;
  const pos=x=>50+50*x/scale;
  $('forest').innerHTML=rows(['Соперник','Log Loss','Средняя Δ',axis(scale),'Интервал','В / Н / П'],records.map(r=>{
    const line='<div class="axis '+tone(r.delta)+'"><i style="left:'+pos(r.low)+'%;width:'+(pos(r.high)-pos(r.low))+'%"></i><b style="left:'+pos(r.delta)+'%"></b></div>';
    const m=r.reference;
    return cells(['<button data-pair="'+m+'" aria-pressed="'+(m===rival)+'">'+names[m]+'</button>',
      fmt(mean(m)[key(m)]),'<b class="'+tone(r.delta)+'">'+sign(r.delta)+'</b>',line,range(r.low,r.high)+'<small>'+fmt(100*r.level,2)+'%</small>',fraction(r)],m===rival?'selected':'');
  }));
  const r=effect(rival), a=mean('compact'), b=mean(rival);
  $('selection').innerHTML='<div><small>'+pair()+'</small><div class="big '+tone(r.delta)+'">'+sign(r.delta)+'</div><p class="hint">Средняя Δ Log Loss</p></div>'+
    '<div>'+stat('Снижение потери',sign(100*r.reduction,2)+'%')+stat('Медиана Δ',sign(r.median))+
    stat('CPU, с',fmt(a['cpu'+N('compact')],2)+' · '+fmt(b['cpu'+N(rival)],2))+
    '<div class="hint">Средняя Δ без одной задачи</div><b>'+range(r.loo_low,r.loo_high)+'</b></div>'+
    '<div class="note">'+(r.high<0?'Интервал целиком ниже нуля.':'Интервал включает ноль.')+'</div>';
}
function stress(){
  const pick=(m,d)=>d.find(r=>r.model===m)[key(m)+'_logloss'];
  const values=methods.map(m=>pick(m,D.summary)), first=values[0];
  const title={'6v6':'Основное сравнение 092.','2v2':'Вторичный срез 092.','2v6':'Дополнительный срез с разным числом путей.'};
  $('info92').innerHTML=title[stage]+' У '+name('compact')+' против '+name(rival)+' средняя Δ Log Loss <b class="'+tone(first-pick(rival,D.summary))+'">'+sign(first-pick(rival,D.summary))+'</b>.';
  const render=v=>v.map(x=>x===Math.min(...v)?'<b class="win">'+fmt(x,6)+'</b>':fmt(x,6));
  const body=D.stress.map(t=>{
    const d=D.large.filter(x=>x.task===t);
    return cells(['<button data-task="'+t+'" data-study="92">'+t+'</button>',count(d[0].n_train+d[0].n_test),...render(methods.map(m=>pick(m,d)))]);
  });
  body.push(cells(['Средняя Log Loss','376 523',...render(values)]));
  body.push(cells(['Средняя Δ','',...values.map((x,i)=>i===0?'—':'<span class="'+tone(first-x)+'">'+sign(first-x,6)+'</span>')]));
  $('summary92').innerHTML=rows(['Задача','Строк',...methods.map(m=>name(m)+'<small>'+N(m)+' '+(N(m)===6?'путей':'пути')+'</small>')],body);
}
function paired(){
  const a=D.tasks.filter(x=>x.model==='compact');
  const b=new Map(D.tasks.filter(x=>x.model===rival).map(x=>[x.task,x]));
  return a.map(x=>{const y=b.get(x.task);return {task:x.task,x,y,d:x[key('compact')]-y[key(rival)]}});
}
function tasks(){
  const all=paired(), total=all.reduce((a,r)=>a+r.d,0), drop=all.find(r=>r.task===skipped);
  const without=r=>(total-r.d)/(all.length-1);
  const scale=Math.max(.001,Math.ceil(Math.max(...all.map(x=>Math.abs(x.d)))*1000)/1000);
  const sorters={abs:(u,v)=>Math.abs(v.d)-Math.abs(u.d),asc:(u,v)=>u.d-v.d,desc:(u,v)=>v.d-u.d,
    name:(u,v)=>u.task.localeCompare(v.task)};
  all.sort(sorters[order]);
  $('scope').innerHTML='<b>'+label()+' · '+pair()+'</b><span>Все 30 <b>'+sign(total/all.length,6)+'</b></span>'+
    (drop?'<span>Без '+drop.task+' <b class="'+tone(without(drop))+'">'+sign(without(drop),6)+'</b></span>':'<span>Выберите строку для исключения</span>');
  $('by-task').innerHTML=rows(['Задача',name('compact'),name(rival),axis(scale),'Δ Log Loss','CPU, с','Без задачи',''],
    all.map(r=>{
      const w=50*Math.abs(r.d)/scale, active=skipped===r.task;
      const bar='<div class="bars '+tone(r.d)+'"><i style="left:'+(r.d<0?50-w:50)+'%;width:'+w+'%"></i></div>';
      return cells(['<button data-task="'+r.task+'" data-study="90">'+r.task+'</button><small>'+D.labels[r.task]+'</small>',
        fmt(r.x[key('compact')]),fmt(r.y[key(rival)]),bar,'<b class="'+tone(r.d)+'">'+sign(r.d,6)+'</b>',
        fmt(r.x['cpu'+N('compact')],2)+' · '+fmt(r.y['cpu'+N(rival)],2),sign(without(r),6),
        '<button data-skip="'+r.task+'" aria-pressed="'+active+'">'+(active?'Вернуть':'Исключить')+'</button>'],active?'skipped':'');
    }));
}
function cost(){
  $('cost-mode').textContent=label();
  $('cost-intro').textContent='Средние метрики и ранги среди пяти методов в 090. Последние два столбца относятся только к шести путям на крупных выборках 092.';
  const current=(m,n)=>'<span class="'+(N(m)===n?'highlight':'')+'">'+fmt(mean(m)['cpu'+n],2)+'</span>';
  $('timing').innerHTML=rows(['Метод','Пути','Log Loss','ROC AUC','Brier','Ранг¹','CPU 2, с','CPU 6, с','092 · CPU 6, с','092 · пик, МиБ'],
    methods.map(m=>{
      const x=mean(m), other=D.summary.find(r=>r.model===m);
      return cells([name(m),N(m),fmt(x[key(m)]),fmt(x['auc'+N(m)]),fmt(x['brier'+N(m)]),fmt(x['rank'+N(m)],2),
        current(m,2),current(m,6),fmt(other.cpu,2),fmt(other.peak_mib,1)]);
    }));
  $('expansion').innerHTML=rows(['Метод','Средняя Δ','Интервал 99%','Победы из 30','Вес путей 3–6'],
    methods.map(m=>{
      const x=D.effects.find(r=>r.scheme==='expanded'&&r.model===m);
      return cells([names[m],sign(x.delta,6),range(x.low,x.high),x.wins,fmt(mean(m).extra_weight*100,1)+'%']);
    }));
}
function weights(){
  const choices=[...D.seeds,...(D.stress.includes(task)?[92011]:[])];
  if(!choices.includes(seed))seed=choices[0];
  $('seed').innerHTML=options(choices.map(k=>[k,(k===92011?'092':'090')+' · '+k]));
  $('dataset').value=task;$('seed').value=String(seed);
  const x=D.paths[task+'/'+seed], hybrid=x.weights.reduce((s,w,i)=>s+(D.specs[i].hybrid?w:0),0);
  $('path-caption').innerHTML='<b>'+D.labels[task]+' · '+(seed===92011?'092':'090')+'</b>'+
    '<span>Доля гибридов <b>'+fmt(100*hybrid,2)+'%</b></span><span>Доля путей 3–6 <b>'+fmt(100*x.weights.slice(2).reduce((s,w)=>s+w,0),2)+'%</b></span>';
  const meter=(v,hybrid)=>v===undefined?'—':'<span class="tube"><i class="'+(hybrid?'hybrid':'')+'" style="width:'+100*v+'%"></i></span>'+
    '<span class="weight-val" title="'+v+'">'+(v>0&&v<.00005?'&lt;0,01':fmt(v*100,2))+'%</span>';
  $('weights').innerHTML=rows(['Путь','Тип','Глубина','Шаг','Проверено','Выбрано','Вес из 2','Вес из 6'],D.specs.map((p,i)=>
    cells([i+1,p.hybrid?'Гибрид':'Деревья',p.depth,fmt(p.learning_rate,2),x.evaluated[i],x.rounds[i],
      meter(x.prior_weights[i],p.hybrid),meter(x.weights[i],p.hybrid)])));
}
function draw(){
  document.querySelectorAll('[data-stage]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.stage===stage)));
  $('rival').value=rival;summary();stress();tasks();cost();
}
$('rival').innerHTML=options(rivals.map(m=>[m,names[m]]));
$('dataset').innerHTML=options(Object.keys(D.labels).sort().map(t=>[t,t]));
$('rival').onchange=e=>{rival=e.target.value;draw()};
$('sort').onchange=e=>{order=e.target.value;tasks();$('by-task').scrollTop=0};
$('dataset').onchange=e=>{task=e.target.value;weights()};
$('seed').onchange=e=>{seed=Number(e.target.value);weights()};
$('reset').onclick=()=>{skipped='';tasks()};
document.addEventListener('click',event=>{
  const button=event.target.closest('button');
  if(!button)return;
  const d=button.dataset;
  if(d.stage){stage=d.stage;draw();return}
  if(d.pair){rival=d.pair;draw();$('forest').querySelector('[data-pair="'+rival+'"]').focus({preventScroll:true});return}
  if(d.skip){
    skipped=skipped===d.skip?'':d.skip;tasks();
    $('by-task').querySelector('[data-skip="'+d.skip+'"]').focus({preventScroll:true});return
  }
  if(d.task){task=d.task;seed=d.study==='92'?92011:D.seeds[0];weights();$('paths').scrollIntoView()}
});
draw();weights();
</script>
</body></html>
'''


if __name__ == "__main__":
    main()
