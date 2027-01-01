"""An offline, self-contained view of the measured tables and two trace logs."""

import argparse
import base64
import csv
from html import escape
import json
from pathlib import Path

OUT = Path("results/254")
SOURCES = {
    "banknote": "Банкноты",
    "wine": "Вино",
    "wdbc": "WDBC",
    "credit": "Кредиты",
    "donation": "Доноры",
    "ionosphere": "Радар",
}
LAWS = {
    "ros": "Рентабельность",
    "product": "Произведение",
    "weak": "Слабые оси",
    "radial": "Радиус",
    "triple": "Разность / поле",
    "prodtriple": "Произведение / поле",
    "quad": "Разность / сумма",
    "segment": "Два сегмента",
    "stress": "Знаки и пропуски",
    "axis": "Один порог",
    "noise": "Шум",
    "permuted": "Перестановка",
    "additive": "Аддитивная",
}

STYLE = """
*{box-sizing:border-box}body{margin:0 auto;background:#f6f5f0;color:#162d40;font:17px/1.53 Segoe UI,Arial,sans-serif}
main,header,footer{max-width:1120px;padding:24px 4%;margin:auto}
header{padding-top:48px}section{margin-bottom:52px}header b,small{font-size:13px;font-weight:650;letter-spacing:.07em;color:#00665d}
h1,h2,h3{font-family:Georgia,serif;letter-spacing:-.02em;font-weight:normal;line-height:1.15}
h1{font-size:clamp(42px,8vw,82px);margin:18px 0}h2{font-size:34px;margin:12px 0}h3{font-size:26px}
p{max-width:800px}header p{font-size:20px}a{color:#00665d}nav a{margin-right:20px}
summary{cursor:pointer;font-weight:600;padding:14px 0}summary:hover,a:hover{color:#954112}
details{border-top:1px solid #bec9c9}details:last-child{border-bottom:1px solid #bec9c9}
.wrap{overflow-x:auto;background:white;border-radius:4px;margin:14px 0 24px}
table{width:100%;border-collapse:collapse;font:15px/1.35 Segoe UI,Arial,sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #e8ebeb}th{font-size:13px;font-weight:600;color:#526673}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:inherit}
tr{background:white}tr.focus{background:#d9ece8;font-weight:600}tbody tr:hover{background:#edf1f2}
.win{color:#00665d}.loss{color:#a24516}.zero{color:#516779}img{width:100%;display:block}
figure{margin:18px 0}figcaption,footer,.note{font-size:15px;color:#516779}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:16px}
article{background:white;border-top:3px solid #00776f;padding:18px}article strong{display:block;font:36px Georgia;margin:5px 0}
input{position:absolute;opacity:0}label{border-bottom:3px solid #bbc6cc;display:inline-block;padding:8px 18px;font-weight:600;cursor:pointer}
input:checked+label{border-color:#00776f;color:#00776f}input:focus-visible+label{outline:2px solid #00776f}
#fixed:checked~.budget,#budget:checked~.fixed{display:none}
code{font:14px Consolas,monospace}footer{border-top:1px solid #97a8b2;margin-bottom:32px}
@media print{body{background:white}header{padding-top:5px}section,figure{break-before:page}tr{break-inside:avoid}label,nav{display:none}}
"""


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def number(x, n=5):
    return "·" if x is None or x == "" else f"{float(x):.{n}f}".replace(".", ",")


def diff(x):
    x = float(x)
    group = "zero" if abs(x) <= 1e-12 else "win" if x < 0 else "loss"
    return f'<span class="{group}">{x:+.5f}</span>'.replace(".", ",")


def table(header, rows):
    head = "".join(f"<th>{h}</th>" for h in header.split("|"))
    body = ""
    for row in rows:
        kind = "focus" if row[0] == "local-4" else ""
        body += f'<tr class="{kind}">' + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def collapsible(title, body):
    return f"<details><summary>{title}</summary>{body}</details>"


def detail(rows):
    return table(
        "Модель|Log Loss|AUC|Brier|CPU, с|Попытки|мкс / строка¹|Деревья|Чтения|КиБ",
        [
            [
                r["method"],
                number(r["loss"]),
                number(r["auc"], 4),
                number(r["brier"], 4),
                number(r["cpu"], 3),
                number(r["attempts"], 1),
                number(float(r["one_ns"]) / 1000, 1),
                number(r["best"], 1),
                number(r["reads"], 1),
                number(float(r["bytes"]) / 1024, 1),
            ]
            for r in sorted(rows, key=lambda a: float(a["loss"]))
        ],
    )


def report():
    summary = read("summary")
    effects = [
        r
        for r in read("contrasts")
        if r["candidate"] == "local-4" and r["panel"] == "real"
    ]
    index = {
        (r["regime"], r["source"], r["method"]): r["loss"]
        for r in summary
        if r["panel"] != "small"
    }
    hits = read("hit_rates")
    gate = all(r["gate"] == "1" for r in effects if r["gate"])
    verdict = (
        "Оба критерия продолжения выполнены."
        if gate
        else "Совместный критерий преимущества перед осью и глобальным словарём не выполнен."
    )
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ExpressionBoost · Исследование 254</title><style>{STYLE}</style>
<header><b>BOOSTPATHS &nbsp; / &nbsp; ИССЛЕДОВАНИЕ 254</b><h1>ExpressionBoost</h1>
<p>Стоит ли искать новую формулу в каждом узле дерева? {verdict}</p>
<nav><a href="#real">Источники</a><a href="#synth">Синтетика</a><a href="#rules">Разрезы</a><a href="#paths">Логиты</a></nav></header>
<main><section id="real"><small>01 &nbsp; / &nbsp; ШЕСТЬ ИЗВЕСТНЫХ ИСТОЧНИКОВ</small><h2>Цена локального поиска</h2>
<p>Знак разности задан как local-4 минус контроль. Отрицательные значения означают меньшую потерю. Каждый источник имеет один голос после усреднения трёх разбиений.</p>
<input checked type="radio" name="mode" id="budget"><label for="budget">Общий лимит CPU</label>
<input type="radio" name="mode" id="fixed"><label for="fixed">Одна конфигурация</label>"""
    for mode in ("budget", "fixed"):
        html += (
            f'<div class="{mode}"><p class="note">'
            + (
                "Выбор по валидации среди завершившихся в лимите вариантов. Указана цена допустимого префикса."
                if mode == "budget"
                else "Первый вариант каждого метода. Здесь же показаны четыре исторические модели."
            )
            + '</p><div class="cards">'
        )
        for control in ("axis-local", "global-FE"):
            x = next(
                r for r in effects if r["regime"] == mode and r["control"] == control
            )
            html += f"""<article>local-4 − {control}<strong>{diff(x["mean"])}</strong>
            95% ДИ [{number(x["lo"])}, {number(x["hi"])}]<br>{x["wins"]} побед из 6 · CPU ×{number(x["cpu_ratio"], 2)}</article>"""
        html += '</div><p class="note">Описательный bootstrap по источникам, 20 000 выборок. Независимое подтверждение на новых данных потребуется отдельно.</p>'
        if mode == "budget":
            omitted = {r["control"]: r["mean"] for r in read("deletion")
                       if r["dropped"] == "ionosphere-25402"}
            html += ("<p><b>Проверка после теста.</b> Если убрать одно разбиение "
                     "ionosphere-25402 и сохранить вес источника, разности с осью и словарём "
                     f"составят {diff(omitted['axis-local'])} и {diff(omitted['global-FE'])}. "
                     "Все разбиения включены в основные результаты.</p>")
        rows = []
        for s, name in SOURCES.items():
            a = index[mode, s, "local-4"]
            rows.append(
                [
                    name,
                    number(a),
                    *(
                        diff(float(a) - float(index[mode, s, k]))
                        for k in (
                            "axis-local",
                            "global-FE",
                            "catboost",
                            "lightgbm",
                            "xgboost",
                        )
                    ),
                ]
            )
        html += table(
            "Источник|local-4|Δ ось|Δ словарь|Δ CatBoost|Δ LightGBM|Δ XGBoost", rows
        )
        for s, name in [("all", "Средние по панели"), *SOURCES.items()]:
            html += collapsible(
                name,
                detail(
                    [r for r in summary if r["regime"] == mode and r["source"] == s]
                ),
            )
        html += "</div>"
    html += '<p class="note">¹ Медиана пяти одиночных вызовов в каждом разбиении, затем среднее. Цена включает вычисление выражений. Размеры зависят от формата сохранения.</p></section>'
    html += '<section id="synth"><small>02 &nbsp; / &nbsp; 13 ЗАКОНОВ</small><h2>Ожидаемая Log Loss</h2><p>Десять общих семян на закон. В основной задаче 20 полей. Oracle получает правильные выражения без порога. Прочерк означает отсутствие такого контроля.</p>'
    cols = (
        "local-4",
        "axis-local",
        "ratio-local",
        "local-2",
        "local-3",
        "global-FE",
        "oracle",
    )
    html += table(
        "Закон|" + "|".join(cols),
        [
            [
                name,
                *[
                    number(index.get(("fixed", s, m)))
                    if ("fixed", s, m) in index
                    else "—"
                    for m in cols
                ],
            ]
            for s, name in LAWS.items()
        ],
    )
    for s, name in LAWS.items():
        body = detail(
            [r for r in summary if r["source"] == s and r["panel"] == "synthetic"]
        )
        small = [r for r in summary if r["source"] == s and r["panel"] == "small"]
        if small:
            body += "<h3>Малое число полей</h3>" + detail(small)
        html += collapsible(name, body)
    html += "<h3>Восстановление точной формулы</h3><p>Доли семян, где local-4 хотя бы раз предложил, пропустил в финал и выбрал выражение. Последний столбец показывает лучшее сбалансированное совпадение разреза с истиной до инверсии. Возможна другая формула.</p>"
    html += table(
        "Закон|Поля в пуле|Формула|В финале|Выбрана|Сходство",
        [
            [
                LAWS[r["source"]]
                + (" · S=" + r["target"] if r["source"] == "segment" else ""),
                *(
                    number(r[k], 3)
                    for k in (
                        "fields_proposed",
                        "proposed",
                        "screened",
                        "won",
                        "similarity",
                    )
                ),
            ]
            for r in hits
            if r["method"] == "local-4" and r["panel"] == "synthetic"
        ],
    )
    html += '</section><section id="rules"><small>03 &nbsp; / &nbsp; ДВА ПРИМЕРА ИЗ ДЕРЕВЬЕВ</small><h2>Какие границы нашёл поиск</h2><p>Иллюстрации отобраны по структуре дерева после обучения. Они не показывают частоту успеха.</p>'
    for f, alt in (("ros", "Порог рентабельности"), ("siblings", "Соседние узлы")):
        img = base64.b64encode((OUT / (f + ".png")).read_bytes()).decode()
        html += f'<figure><img alt="{alt}" src="data:image/png;base64,{img}"></figure>'
    html += '</section><section id="paths"><small>04 &nbsp; / &nbsp; ПУТИ ОБЪЕКТОВ</small><h2>От исходных полей к логиту</h2><p>Три синтетических объекта каждого закона, семя 25401. В каждой строке одно дерево local-4. К текущему логиту прибавляются сдвиг и сумма вкладов по пройденным узлам. Показаны округлённые пороги и вклады.</p>'
    for law in ("ros", "segment"):
        for ex in json.loads((OUT / (law + "-25401-paths.json")).read_bytes()):
            rows = []
            for t in ex["trees"]:
                labels = []
                for _, expr, cut, right, impact in t["steps"]:
                    labels.append(
                        f"<code>{escape(expr)} &gt; {number(cut, 4)} &nbsp; {'R' if right else 'L'} &nbsp; {impact:+.5f}</code>"
                    )
                rows.append(
                    [
                        t["tree"],
                        number(t["shift"], 6),
                        "<br>".join(labels),
                        number(t["logit"], 6),
                    ]
                )
            title = f"{LAWS[law]} · объект {ex['synthetic_index']} · {number(ex['initial'])} → {number(t['logit'])}"
            html += collapsible(
                title, table("Дерево|Сдвиг|Условие · ветвь · вклад|Логит", rows)
            )
    return (
        html
        + '</section></main><footer>BoostPaths · 254 &nbsp; | &nbsp; <a href="https://github.com/AdamCage/BoostPaths/blob/main/research/254.md">Методика и ограничения</a></footer></html>\n'
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--build", action="store_true")
    path = OUT / "Review.html"
    raw = report().encode()
    if arg.parse_args().build:
        path.write_bytes(raw)
    elif raw != path.read_bytes():
        raise ValueError(path)
