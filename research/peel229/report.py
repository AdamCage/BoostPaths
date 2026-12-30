"""Rebuild the self-contained Russian report from the audited tables."""
from csv import DictReader
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[2]/"results/229"
NAMES = dict(residual="ResidualRouteBoost", exclude="Только исключение",
             original="CompetingRouteBoost", scaled="ScalePathBoost",
             catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost")
NOTES = dict(
    dominant=("Один сильный признак", "Восстановлены все шесть полей",
              "Из поиска убран один признак с сильным собственным эффектом. Деревья по-прежнему "
              "могут его использовать. Прежняя версия пропустила нужную пару во всех 24 случаях.",
              "Выигрыш относительно пяти основных соперников есть по обеим метрикам. "
              "Дополнительная польза от вычитания по сравнению с одним исключением не установлена."),
    mixed=("Без доминирования", "Правило не вмешалось в удачный поиск",
           "При восьми одинаковых слабых добавках оба нужных эксперта и так выходят на первые места. "
           "Исключений не было. Во всех трёх вариантах с переключателем выбраны правильные поля.",
           "Совпадение прогнозов в этом контроле ожидаемо. Оно проверено по отдельным подгонкам."),
    twins=("Два сильных", "Два лидера скрыли нужную пару",
           "У двух признаков одинаково сильные собственные эффекты. Отношение их оценок мало, "
           "исключений нет. На разногласиях этих признаков сигнал о скрытом выборе исчезает.",
           "Получен отрицательный контроль. Ошибка вкладов у CatBoost ниже. "
           "Истинное правило не восстановлено ни в одном из 24 запусков."),
    real=("Реальные задачи", "На 108 задачах улучшение не подтверждено",
          "Правило сработало в 25 из 216 подгонок на 13 задачах. По сравнению с CompetingRouteBoost "
          "потеря ниже на 7 задачах, выше на 5, ещё на 96 различий в пределах допуска нет.",
          "По средней потере лидирует ScalePathBoost, по ROC AUC и Brier — CatBoost. "
          "Все шесть интервалов для разности потерь включают ноль.")
)


def table(name):
    with (OUT/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        return list(DictReader(stream))


def num(value, digits=6, sign=False):
    v = float(value)
    return (f"{v:+.{digits}f}" if sign and v else f"{v:.{digits}f}").replace(".",",").replace("-","−")


def plot(items):
    limit = max(abs(float(r[k])) for r in items for k in ("low","high"))
    def pos(r, k):
        return 50+48*float(r[k])/limit
    rows = []
    for r in items:
        low, high, mid = (pos(r,k) for k in ("low","high","delta"))
        color = "yes" if high<50 else "no" if low>50 else "na"
        a,b,d = (num(r[k],5,True) for k in ("low","high","delta"))
        rows.append(f"""<div class="row {color}"><span>{NAMES[r['rival']]}</span>
          <div class="axis"><b style="left:{low:.4f}%;width:{high-low:.4f}%"></b>
          <i style="left:{mid:.4f}%"></i></div><code>{d} &nbsp;[{a} … {b}]</code></div>""")
    return f"""<div class="box"><h3>Разность потерь с каждым соперником</h3>
    <p>Из потери ResidualRouteBoost вычтена потеря указанного метода.</p>
    <div class="row scale"><span></span><div><span>Лучше ←</span><strong>0</strong><span>→ Хуже</span></div>
    <span>Среднее и интервал</span></div>{''.join(rows)}</div>"""


def section(key):
    real = key=="real"
    tab,title,intro,note = NOTES[key]
    summary = {r["model"]:r for r in table("real_means" if real else "means")
               if (r.get("panel")=="all" if real else r["case"]==key)}
    metric = "logloss" if real else "risk"
    eff = [r for r in table("real_effects" if real else "effects")
           if r["metric"]==metric and (r.get("panel")=="all" if real else r["case"]==key)]
    fields = [metric,"auc","brier","fraction90","top3","mask_win"] if real else [
              metric,"observed","error","exact","found","cpu"]
    labels = ["Log loss ↓","AUC ↑","Brier ↓","Доля 90 % ↓","Топ-3 ↑","Маска ↑"] if real else [
              "Риск ↓","По меткам ↓","Ошибка ↓","Точная* ↓","Поля ↑","CPU, с"]
    info = ("Обе ранее открытые панели, 83 и 25 задач. Среднее по источникам. Парные 95 % интервалы "
            "без поправок. Сравнение разведочное. Без срабатывания использованы данные 227, с полным "
            "контрольным повтором каждой десятой задачи." if real else
            "24 общих семени. Парные t-интервалы с поправкой Бонферрони на 12 сравнений внутри закона. "
            + ("Основной сценарий задан до расчётов." if key=="dominant" else "Дополнительный сценарий."))
    foot = ("Доля признаков для набора 90 % суммы абсолютных вкладов, совпадение троек и результат "
            "маскирования характеризуют объяснения косвенно. Истинные вклады неизвестны."
            if real else "Риск вычислен по истинным вероятностям. Ошибка вкладов на шкале логита "
            "использует 16 общих перестановок. *В столбце «Точная» те же эталонные вклады сравниваются "
            "с точными вкладами собственной модели. Прочерк означает отсутствие оценки. Поля — число "
            "полных восстановлений набора из шести переменных, без требования точного совпадения порогов.")
    cells = []
    for model in sorted(NAMES,key=lambda m:float(summary[m][metric])):
        r = summary[model]
        data = []
        for k in fields:
            v = r[k]
            value = "—" if not v else (f"{round(24*float(v))}/24" if k=="found" else
                    num(v,6 if k in ("risk","logloss") else 2 if k=="cpu" else 4))
            data.append(f"<td>{value}</td>")
        cells.append(f'<tr class="{model}"><th>{NAMES[model]}</th>{"".join(data)}</tr>')
    badge = {"dominant":"24 / 24","mixed":"24 / 24","twins":"0 / 24","real":"7 / 108"}[key]
    label = "задач с улучшением против 227" if real else "полных восстановлений"
    prefix = "Разведочная проверка" if real else ("Основной сценарий" if key=="dominant" else "Контроль")
    return f"""<section class="{key}"><div class="hero"><div><small>{prefix} · {tab}</small>
    <h2>{title}</h2><p>{intro}</p></div><aside><em>{badge}</em>{label}</aside></div>
    {plot(eff)}<p class="hint">{info}</p><div class="box scroll"><table><thead><tr><th>Модель</th>
    {''.join(f'<th>{x}</th>' for x in labels)}</tr></thead><tbody>{''.join(cells)}</tbody></table></div>
    <p class="hint">{foot}</p><p class="note">{note}</p></section>"""


CSS = """
*{box-sizing:border-box}body{margin:0;color:#163043;background:#f0f3f2;font:16px/1.45 'Segoe UI',sans-serif}
header{background:#123245;color:#fff;border-top:5px solid #52c5aa}header div,main{max-width:1080px;margin:auto;padding:21px 30px}
small{font-size:12px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:#136b63}
header small{color:#8edfc8}h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,34px);line-height:1.3;margin-top:3px}
input{position:absolute;opacity:0;width:1px;height:1px}nav{display:flex;flex-wrap:wrap;gap:6px}
label{cursor:pointer;border:1px solid #bdcecc;border-radius:20px;padding:7px 17px;font-weight:600;background:white;font-size:15px}
label:hover{border-color:#136b63}section{display:none}.hero{display:flex;gap:45px;padding:22px 0;align-items:center}
h2{font-size:clamp(22px,3vw,28px);line-height:1.18;margin:5px 0 9px}aside{min-width:215px;text-align:center;color:#136b63;
font-size:14px;border-left:1px solid #baccce;padding-left:22px}
em{display:block;font:600 43px/1.2 'Segoe UI',sans-serif;letter-spacing:-1px}.twins aside{color:#ac4724}
.box{padding:16px 21px;background:white;border-radius:10px;border:1px solid #d5dfdf}
.box p,.hint,.scale{color:#456070;font-size:14px}.hint{margin:9px 1px 15px}
.row{display:grid;grid-template-columns:186px 1fr 293px;gap:14px;align-items:center;min-height:31px;font-size:15px}
.row code{text-align:right;font:14px Consolas,monospace;white-space:nowrap}.axis{position:relative;height:100%;
background:linear-gradient(to right,#f1f8f6 50%,#f8f6f2 50%)}
.axis:before{content:'';position:absolute;left:50%;height:100%;border-left:1px dashed #829597}
.row b,.row i{position:absolute;top:50%;background:#687980;height:3px;transform:translateY(-50%)}
.row i{width:11px;height:11px;border-radius:100%;transform:translate(-50%,-50%);box-shadow:0 0 0 1px white}
.yes b,.yes i{background:#007566}.no b,.no i{background:#bd4a26}
.scale{font-size:13px;margin:4px 0;text-align:right}.scale div{display:flex;justify-content:space-between}
.scale strong{position:absolute;left:50%;transform:translateX(-50%)}.scale div{position:relative}
table{width:100%;font-size:15px;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:5px 9px;text-align:right;border-bottom:1px solid #e6eaeb}th:first-child{text-align:left}
thead{color:#456070;font-size:14px}.scroll{overflow:auto;padding:7px 10px}.residual{background:#e2f5ee;color:#005f53;font-weight:700}
.note{padding:14px 20px;background:#dce7ea;border-left:4px solid #214760;font-weight:600}
footer{font-size:13px;color:#496575;margin-top:18px}
@media(max-width:860px){.hero{display:block}.row{grid-template-columns:1fr;gap:1px;margin:9px 0;font-weight:600}
aside{border:0;text-align:left;padding:10px 0 0}em{font-size:28px;display:inline;margin-right:10px}
.axis{height:20px}.scale>span{display:none}.scale{margin-bottom:0}.row code{text-align:left;font-size:13px}
main,header div{padding:15px}.box{padding:11px}.row.scale{min-height:16px}
label{font-size:14px;padding:6px 10px}.hero{padding:18px 0}body{font-size:15px}}
@media print{body{background:white;print-color-adjust:exact}header,nav,footer{display:none}
section{display:block;break-after:page}main{padding:0}table{font-size:12px}thead{font-size:11px}
.row{grid-template-columns:152px 1fr 245px;font-size:13px;gap:6px}.row code{font-size:11px}}
"""


def render():
    css, radio, nav, sections = CSS, "", "", ""
    for k,(label,*_) in NOTES.items():
        css += f"#{k}:checked~section.{k}{{display:block}}"
        css += f"#{k}:checked~nav .{k}{{background:#136b63;color:white;border-color:#136b63}}"
        css += f"#{k}:focus-visible~nav .{k}{{outline:3px solid #d79a2e}}"
        radio += f'<input id="{k}" type="radio" name="case" {"checked" if k=="dominant" else ""}>'
        nav += f'<label for="{k}" class="{k}">{label}</label>'
        sections += section(k)
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BoostPaths · 229 · Поиск скрытого правила</title><style>{css}</style></head>
<body><header><div><small>BoostPaths &nbsp; / &nbsp; Эксперимент 229</small>
<h1>Когда сильный признак мешает найти скрытое правило</h1></div></header>
<main>{radio}<nav aria-label="Сценарий">{nav}</nav>{sections}
<footer>BoostPaths · 229 &nbsp; / &nbsp; Бинарная классификация · 6 траекторий или настроек ·
128 раундов на синтетике, 768 на реальных данных. Время CPU не уравнивалось.
Таблицы и протокол входят в архив исследования.</footer></main></body></html>
""".encode()


if __name__=="__main__":
    target = OUT/"Residual.html"
    if sys.argv[1:]==["--write"]:
        target.write_bytes(render())
    if target.read_bytes()!=render():
        raise ValueError("Stale report")
    print("229 self-contained report matched.")
