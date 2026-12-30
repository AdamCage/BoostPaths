"""Generate a self-contained results page and an exact finite illustration."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import median, mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table

OUT = ROOT / "results/237"
NAMES = {"global":"Общие, свободный корень","shared":"Общие, осевой корень",
         "axis":"Раздельные, осевой корень","joint":"Раздельные, с парами",
         "pure":"Контроль 232","multi":"Три сетки 236",
         "catboost":"CatBoost","lightgbm":"LightGBM","xgboost":"XGBoost"}
FIELDS = ("logloss","auc","brier","fraction90","top3","mask_win")


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def num(value, signed=False, digits=6):
    fmt = ("+" if signed else "") + "." + str(digits) + "f"
    return format(float(value),fmt).replace(".",",").replace("-","−")


def comparisons():
    rows = [r for r in data("effects") if r["metric"]=="logloss" and r["panel"]=="all"]
    losses = {(r["task"],r["model"]):float(r["logloss"]) for r in data("tasks")}
    lines = []
    for r in rows:
        a, b = r["model"], r["rival"]
        med = median(v-losses[t,b] for (t,k),v in losses.items() if k==a)
        lo, hi, d = (num(r[k],True) for k in ("adjlow","adjhigh","delta"))
        w, l = int(r["less"]), int(r["more"])
        lines.append([f"{a} − {NAMES[b] if b in ('catboost','lightgbm','xgboost') else b}",
                      d,num(med,True),f"[{lo}, {hi}]", f"{w} / {108-w-l} / {l}"])
    return table(["Сравнение","Среднее","Медиана","Интервал с поправкой","В / Н / П"],lines)


def overview(panel):
    means = [r for r in data("means") if r["panel"]==panel]
    lines = []
    for r in sorted(means,key=lambda t: float(t["logloss"])):
        row = [NAMES[r["model"]]]
        for k in FIELDS:
            best = (min if k in ("logloss","brier","fraction90") else max)(float(t[k]) for t in means)
            cell = num(r[k])
            row.append(f"<strong>{cell}</strong>" if float(r[k])==best else cell)
        lines.append(row)
    return table(["Модель","Log loss ↓","AUC ↑","Brier ↓","Доля 90 % ↓","Топ-3 ↑","Замена ↑"],lines)


def growth(phase):
    rows = [r for r in data("choices") if r["phase"]==phase]
    lines = []
    for m in ("shared","axis","joint"):
        block = [r for r in rows if r["model"]==m]
        totals = [str(sum(round(float(r[k])) for r in block))
                  for k in ("n","pair","distinct","wide","tables")]
        lines.append([m,*totals,num(mean(float(r["weight"]) for r in block),digits=4)])
    return table(["Путь","Шаги","Пары","Разные наборы","Более 6 полей","Таблицы","Вес"],lines)


def by_task():
    labels = ("joint","axis","shared","global","pure","multi","catboost","lightgbm","xgboost")
    rows = data("tasks")
    score = {(r["task"],r["model"]):float(r["logloss"]) for r in rows}
    keys = sorted({t for t,_ in score},key=lambda t:score[t,"joint"]-score[t,"pure"])
    lines = []
    for t in keys:
        best = min(score[t,m] for m in labels)
        cells = [escape(t),num(score[t,"joint"]-score[t,"pure"],True)]
        for m in labels:
            v = score[t,m]
            cells.append(f"<strong>{num(v)}</strong>" if v==best else num(v))
        lines.append(cells)
    return table(["Источник","Δ к pure",*labels],lines)


def example():
    body = Path(__file__).with_name("example.html").read_text(encoding="utf-8")
    payload = json.dumps(json.loads((OUT/"example.json").read_bytes()),separators=(",",":"),allow_nan=False)
    return body.replace("__EXAMPLE__",payload.replace("<",r"\u003c"))


def render():
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Разные признаки для двух ветвей · BoostPaths 237</title>
<style>{STYLE}
h1{{max-width:22ch}}a{{color:var(--teal)}}header{{gap:18px}}
.stats{{gap:12px}}.stats b{{color:var(--teal)}}
</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 237</span><span>CONTEXT PATH BOOST</span></header>
<main><h1>Разные признаки для двух ветвей</h1>
<p class="intro">Дерево учится заново выбирать признаки после первого разреза.
На 108 знакомых задачах модель с парным разрезом обошла прежний контроль в 69 случаях,
а вариант с обычным порогом в корне выиграл 73 раза.</p>
<div class="stats"><div><b>10 849</b><small>выбранных парных корней</small></div>
<div><b>19 813</b><small>шагов с более чем шестью полями</small></div>
<div><b>0 из 10</b><small>интервалов без нуля после поправки</small></div></div>
<small>Первые два числа относятся к 55 186 шагам изменённой траектории в 216 итоговых
подгонках joint. <a href="#results">Перейти к сравнению моделей</a></small>
{example()}
<h2 id="results">Что дают разные наборы признаков</h2>
<p>Во всех четырёх вариантах меняется первая из шести траекторий.
Модель <b>global</b> использует общие пороги в свободном порядке.
В <b>shared</b> при открытии дерева первый порог фиксирован.
В <b>axis</b> последующие пороги ищутся отдельно в каждой ветви.
В <b>joint</b> с осевым корнем конкурирует разбиение сетки двух полей.</p>
{overview("all")}
<p>У joint наименьшая средняя ошибка Брайера, у axis наименьшая логарифмическая потеря.
У CatBoost выше средняя ROC AUC. Источники уже изучались в проекте.
Оценки библиотек и контролей 232 и 236 взяты из архива, время вычислений не уравнивалось.</p>
<small>Доля 90 % показывает, какая часть групп покрывает 90 % суммы абсолютных вкладов.
Топ-3 измеряет совпадение ведущих троек в двух подгонках. Последний столбец сравнивает
замену ведущих групп с заменой случайных. Удобство объяснений для человека здесь не проверялось.</small>
<details><summary>83 задачи первой панели</summary>{overview("develop")}</details>
<details><summary>25 задач второй панели</summary>{overview("transfer")}</details>
<h2>Насколько надёжны различия</h2>
<p>Разность log loss меньше нуля означает выигрыш первой модели.
Для каждой задачи усреднены два разреза. Ни один из десяти парных t-интервалов
с поправкой Бонферрони при семейном уровне 0,05 не исключает ноль.</p>
{comparisons()}
<small>В / Н / П — победы, ничьи и поражения первой модели.
В сравнении с CatBoost у joint лучше среднее, но хуже медиана. В сравнении
с axis у joint хуже и среднее, и медиана.</small>
<details><summary>Все 108 задач по разности joint и pure</summary>{by_task()}</details>
<h2>Когда пара становится корнем</h2>
<p>На каждом шаге до 28 сеток соревнуются с константой и лучшим порогом.
На других строках того же раунда сравниваются пробные прогнозы лучшей пары и порога.
Если пара проигрывает, остаётся порог. Открытие выбранного корня зависит и от качества продолжений.</p>
{growth("full")}
<p>В итоговых подгонках рассмотрено 1 348 458 сеток. В 46 276 раундах пара выиграла первую
проверку и в 10 849 прошла вторую. Парные корни встречаются в 212 из 216 подгонок.
Суммарный вес их открытия равен 5769,91, в том числе с продолжением хотя бы в одной ветви 4801,32.</p>
<small>Разные наборы — число раундов с разными множествами столбцов в продолжениях.
Более 6 полей — число раундов, для которых объединение столбцов обеих ветвей и корня превышает
шесть. Каждая отдельная таблица использует не более шести. Вес — средний вес первой траектории
в итоговом ансамбле.</small>
<details><summary>Та же диагностика при выборе длины на внутреннем разрезе</summary>
{growth("inner")}</details>
</main><footer>BoostPaths · 237 · Глубина поиска и вычислительный бюджет ограничены.
Проверка с повторным обучением описана в research/context237/reproduce.md.
Иллюстрация и все вычисленные результаты доступны без сети.</footer></body></html>
""".encode()


if __name__=="__main__":
    path = OUT/"Context.html"
    page = render()
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as file:
            file.write(page)
    elif sys.argv[1:] or path.read_bytes()!=page:
        raise ValueError("Archived HTML differs")
    print("237 verified Context.html",len(page),"bytes")
