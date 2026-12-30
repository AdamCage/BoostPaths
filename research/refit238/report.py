"""Generate a self-contained results page and the loss at different learning rates."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import median, mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table

OUT = ROOT / "results/238"
NAMES = {"axis":"Контроль 237","faster":"Двойной темп","once":"Один шаг","triple":"Три шага",
         "shrink":"Три со сжатием","pure":"Контроль 232","catboost":"CatBoost",
         "lightgbm":"LightGBM","xgboost":"XGBoost"}
MODES = ("axis","faster","once","triple","shrink")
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


def dry_run():
    """Five Bernoulli observations, fixed anchor 1. Show two exact applied losses."""
    from math import exp, log1p
    h, z = 1., 1.
    for _ in range(3):
        p = 1./(1.+exp(-z))
        g = 5*p-3+4*(z-h)
        z -= log1p(g/(4+5*p*(1-p)))
    def loss(a):
        return 5*log1p(exp(a))-3*a
    lines = []
    for i in range(1,101):
        rate = i/100.
        before, after = loss(rate*h), loss(rate*z)
        lines.append([rate, before, after, before-after])
    return z,lines


def dynamics(rows):
    runs = [r for r in data("choices") if r["phase"]=="full"]
    lines = []
    for m in MODES:
        path = [r for r in runs if r["model"]==m]
        duration = mean(row["cpu"][m] for row in rows)
        n = sum(int(r["n"]) for r in path)
        occup = sum(int(r["occupied"]) for r in path)
        if occup:
            rate = num(100*sum(int(r["accepted"]) for r in path)/occup,digits=2)+" %"
            mass = num(sum(float(r["mass"]) for r in path)/occup,digits=3)
            saved = num(sum(float(r["saved"]) for r in path)/occup,digits=5)
            bound = f'{sum(float(r["bound"]) for r in path)/occup:.3g}'.replace(".",",")
        else:
            rate = mass = saved = bound = "—"
        lines.append([NAMES[m],str(n),str(occup) if occup else "—",rate,mass,saved,bound,num(duration,digits=2)])
    return table(["Режим","Шаги","Листья","Принято","Вес","Снижение","Граница","CPU, с"],lines)


def per_task(cohort):
    labels = (*MODES,"catboost","lightgbm","xgboost")
    score = {(r["task"],r["model"]):float(r["logloss"]) for r in data("tasks")}
    lines = []
    for t in sorted(cohort, key=lambda t:score[t,"shrink"]-score[t,"axis"]):
        best = min(score[t,m] for m in labels)
        cells = [escape(t),num(score[t,"shrink"]-score[t,"axis"],True)]
        for m in labels:
            v = score[t,m]
            cells.append(f"<strong>{num(v)}</strong>" if v==best else num(v))
        lines.append(cells)
    return table(["Источник","Δ к axis",*labels],lines)


def example():
    z,rows = dry_run()
    script = """
<style>
.leaf{border:1px solid var(--line);border-radius:8px;background:white;padding:22px}
.leaf input{width:100%;accent-color:var(--teal);display:block;cursor:pointer;margin:8px 0}
.leaf button{border:1px solid #6f8995;color:var(--ink);background:#f8faf8;font:inherit;cursor:pointer;
padding:6px 12px;border-radius:4px} .leaf button:hover{border-color:var(--teal);background:#e2eee8}
.leaf .track{display:flex;justify-content:space-between;font-size:14px;color:var(--muted)}
.leaf label{margin:0;font-size:18px}.leaf output{font-weight:600}
#verdict{margin:12px 0 2px;padding:10px;font-weight:600;border-left:5px solid}
.yes{background:#e2f3ed;color:var(--teal)}.no{background:#f9e3da;color:var(--rust)}
#trend{display:block;width:100%;height:auto;max-height:225px;margin-top:8px}
.leaf .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
@media(max-width:600px){.leaf{padding:12px}.leaf button{font-size:14px;padding:6px}}
</style>
<h2>Когда полезный шаг приходится откатить</h2>
<p>Пример одного листа с тремя единицами и двумя нулями. Текущие логиты равны нулю.
Три итерации меняют исходную поправку 1 на __Z__. Полный шаг улучшает прогноз.
Уменьшая темп, можно получить противоположный результат.</p>
<div class="leaf">
<div class="bar"><label for="nu">Темп <output id="rate">0,16</output></label>
<button data-nu="16">0,16</button><button data-nu="24">0,24</button><button data-nu="100">Полный шаг</button></div>
<input type="range" min="1" max="100" step="1" id="nu" value="16" aria-label="Темп обучения">
<div class="track"><span>0,01</span><span>1,00</span></div>
<svg viewBox="0 0 700 166" id="trend" role="img" aria-label="Изменение суммарной потери при разном темпе">
<path id="zero" stroke="#718792" stroke-dasharray="4 4"/>
<path id="curve" fill="none" stroke="#195567" stroke-width="3"/>
<path id="cursor" stroke="#788595"/><circle id="point" r="6"/>
<text x="12" y="24" font-size="17" fill="#086654">выигрыш</text>
<text x="12" y="156" font-size="17" fill="#954225">потеря</text>
</svg>
<div class="stats"><div><b id="before"></b><small>Без уточнения</small></div>
<div><b id="after"></b><small>С уточнением</small></div>
<div><b id="diff"></b><small>Снижение log loss</small></div></div>
<div role="status" id="verdict"></div>
<small>Показана сумма по пяти строкам. Числа округлены после принятия решения.</small>
<noscript>Для изменения темпа нужен JavaScript. При темпе 0,16 и 0,24 исходное значение сохраняется.</noscript>
</div>
<script>
"use strict";
const rows=__ROWS__;
const el=k=>document.getElementById(k);
const fmt=(x,n=6)=>x.toFixed(n).replace(".",",").replace("-","−");
const low=Math.min(...rows.map(r=>r[3])), high=Math.max(...rows.map(r=>r[3]));
const x=i=>109+i*580/99, y=v=>151-138*(v-low)/(high-low);
el("curve").setAttribute("d",rows.map((r,i)=>(i?"L":"M")+x(i)+" "+y(r[3])).join(" "));
el("zero").setAttribute("d","M109 "+y(0)+"H689");
function change(){
  const i=Number(el("nu").value)-1;
  const [nu,before,after,drop]=rows[i], yes=drop>1e-12;
  el("rate").value=fmt(nu,2);
  el("point").setAttribute("cx",x(i));el("point").setAttribute("cy",y(drop));
  el("point").setAttribute("fill",yes?"#086654":"#954225");
  el("cursor").setAttribute("d","M"+x(i)+" 4V160");
  el("before").textContent=fmt(before);el("after").textContent=fmt(after);
  el("diff").textContent=fmt(drop);
  el("verdict").className=yes?"yes":"no";
  el("verdict").textContent=yes?"Принимаем уточнение":"Сохраняем исходную поправку";
}
el("nu").addEventListener("input",change);
document.querySelectorAll("[data-nu]").forEach(b=>b.onclick=()=>{el("nu").value=b.dataset.nu;change()});
change();
</script>"""
    return script.replace("__Z__",num(z)).replace("__ROWS__",json.dumps(rows))



def render():
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    all_tasks = cfg["order"]["develop"]+cfg["order"]["transfer"]
    cap = cfg["cohorts"]["cap"]
    runs = list(map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines()))
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Уточнение значений листьев · BoostPaths 238</title>
<style>{STYLE}
h1{{max-width:23ch}}a{{color:var(--teal)}}header{{gap:18px}}
.stats{{gap:12px}}.stats b{{color:var(--teal)}}
</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 238</span><span>REFIT PATH BOOST</span></header>
<main><h1>Где помогает уточнение значений листьев</h1>
<p class="intro">Среди 23 крупных задач результат улучшился на 17.
На 85 меньших задачах уточнение помогло в 38 случаях. В среднем по всей панели
исходный алгоритм сохранил преимущество.</p>
<div class="stats">
<div><b>7 из 7</b><small>Победы в группе у лимита</small></div>
<div><b>−0,005042</b><small>Среднее изменение в этой группе</small></div>
<div><b>+0,000674</b><small>Среднее изменение на 108 задачах</small></div></div>
<small>Сравниваем log loss модели shrink с контролем axis из 237. Отрицательная разность лучше.
<a href="#demo">Попробовать уточнение одного листа</a></small>
<h2>Семь задач у предела длины</h2>
<p>Во внешнем обучении каждой из этих задач не менее 10 000 строк. В архивном контроле pure
более половины веса приходилось на пути, проверившие все 768 шагов. Рассчитали этот показатель
по двум подгонкам. Группу выделили по ранее изученным данным до запуска текущей серии.</p>
{per_task(cap)}
<p>Средняя потеря снизилась с 0,304774 до 0,299731. Разрыв с CatBoost сократился с
0,006761 до 0,001719. Простой двойной темп дал 0,304114.
Самый большой вклад в сдвиг внесла irvecard. Без неё средняя разность с axis равна −0,002909.</p>
<details><summary>Все 23 крупные задачи</summary>{overview("large")}</details>
<details><summary>16 крупных задач за пределами этой группы</summary>{overview("rest")}</details>
<h2>Результат по всей панели</h2>
<p>Все пять вариантов на каждом из 216 разрезов используют четыре общих пути.
На двух остальных путях меняется правило расчёта значений. Форма дерева внутри
шага остаётся фиксированной. После уточнения меняются прогнозы, от которых зависят следующие шаги.</p>
{overview("all")}
<small>Доля 90 % измеряет долю групп, достаточную для 90 % суммы абсолютных вкладов.
Топ-3 — совпадение троек между двумя подгонками. Замена сравнивает чувствительность к
замене ведущей тройки и случайных троек. По этим показателям вариант со сжатием уступил контролю 237.</small>
<details><summary>83 задачи первой панели</summary>{overview("develop")}</details>
<details><summary>25 задач второй панели</summary>{overview("transfer")}</details>
<details><summary>Результаты по 108 задачам</summary>{per_task(all_tasks)}</details>
<h2>Сколько работы осталось у двух путей</h2>
<p>Режим faster удваивает темп. В once и triple значения уточняются за одну или три итерации.
В shrink результат трёх итераций смешивается с исходным значением.
Проверка при фактическом темпе сохраняет поправку только при снижении потери в листе.</p>
{dynamics(runs)}
<small>Шаги и занятые листья просуммированы по итоговым подгонкам двух путей.
Вес — средняя доля уточнения до проверки. Снижение — средняя экономия суммарной
обучающей потери на занятый лист. Граница ограничивает погрешность локальной оптимизации
на лист до смешивания. CPU — среднее за разрез для двух путей вместе с выбором длины и переобучением.
Время остальных путей, общей коррекции и объяснений сюда не входит.</small>
<div id="demo"></div>
{example()}
<h2>Парные сравнения</h2>
<p>Разность log loss первой и второй модели. На каждую из 108 задач приходится один голос
после усреднения двух разрезов. Все 11 двусторонних t-интервалов с поправкой Бонферрони
при семейном уровне 0,05 включают ноль. В / Н / П — победы, ничьи и поражения первой модели.</p>
{comparisons()}
</main><footer>BoostPaths · 238 · Бинарная классификация. Все источники уже использовались.
Результаты библиотек взяты из архива, время CPU не уравнивалось.
Повторение описано в research/refit238/reproduce.md. Пример работает без сети.</footer></body></html>
""".encode()


if __name__=="__main__":
    path = OUT/"Refit.html"
    page = render()
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as file:
            file.write(page)
    elif sys.argv[1:] or path.read_bytes()!=page:
        raise ValueError("Archived HTML differs")
    print("238 verified Refit.html",len(page),"bytes")
