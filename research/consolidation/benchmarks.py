"""Make the numerical pages directly from public fold summaries and receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import median
import math

import numpy as np

from . import statistics as stats
from .engine import OUT, HERE, read_json, atomic
from .registry import read_csv
from .score import csv_blob, read_lines

RIVALS = ("catboost","lightgbm","xgboost")


def dec(n,k=6,signed=False):
    if n in (None,""):
        return "—"
    return format(float(n), ("+" if signed else "")+f".{k}f").replace(".",",").replace("-","−")


def signed(x):
    return dec(x,signed=True)


def md(header,rows):
    return "\n".join("| "+" | ".join(str(cell) for cell in row)+" |"
                     for row in [header,["---"]*len(header),*rows])


def table(panel,file,mode="budget"):
    rows=read_csv(OUT/panel/(file+".csv"))
    return [r for r in rows if r.get("mode",mode)==mode]


def quality(panel,mode="budget",subset=None):
    ranking=table(panel,"ranking",mode)
    return md(["Процедура","Потеря","Ранг","AUC","Brier","CPU, с","p95, мс","Отказы"],[
        [r["method"],dec(r["loss"]),dec(r["rank"],2),dec(r["auc"],4),dec(r["brier"],4),
         dec(r["cpu"],2),dec(r["p95"],3),f"{r['failures']}/{r['folds']}"]
        for r in sorted(ranking,key=lambda r:float(r["loss"])) if subset is None or r["method"] in subset])


def contrast(panel,winner,refs=RIVALS):
    pairs=table(panel,"pairs")
    return md(["Контроль","Δ","Медиана","95% парный","Верхняя¹","В/Н/П","Худшее семейство","Δ без любых двух"],[
        [r["reference"],signed(r["mean"]),signed(r["median"]),f'{signed(r["low"])} … {signed(r["high"])}',
         signed(r["upper"]) if panel!="D" else "—",f'{r["wins"]}/{r["ties"]}/{r["losses"]}',
         r["worst_family"]+" "+signed(r["worst"]),f'{signed(r["without2_low"])} … {signed(r["without2_high"])}']
        for r in sorted(pairs,key=lambda r:r["reference"]) if r["candidate"]==winner and r["reference"] in refs])


def individual(panel,winner):
    values=defaultdict(dict)
    for r in table(panel,"families"):
        values[r["family"]][r["method"]]=float(r["loss"])
    return md(["Семейство",winner,*["Δ к "+m for m in RIVALS]],[
        [name,dec(r[winner]),*[signed(r[winner]-r[m]) for m in RIVALS]] for name,r in sorted(values.items())])


def attempts(panel):
    rows=[]
    for lock in read_lines(OUT/f"{panel}.locks.jsonl"):
        j=lock["job"]
        for mode,d in lock["decisions"].items():
            limit={"budget":1,"short":.25,"long":4}.get(mode)
            if not limit:
                continue
            b=limit*j["B"]
            rows.append(dict(panel=panel,task=j["task"],fold=j["fold"],method=j["method"],mode=mode,
                budget=b,chosen=",".join(map(str,d["chosen"])),status=d["status"],models=d["models"],
                attempts=sum(a["status"]!="not_started_over_budget" for a in lock["attempts"]),
                affordable=sum(a["status"]=="ok" and a["cumulative"]<=b for a in lock["attempts"]),
                paid_cpu=d["cpu"],usable_cpu=d["usable_cpu"],overshoot=max(0.,d["cpu"]-b),
                full_run_cpu=lock["attempts"][-1]["cumulative"]))
    atomic(OUT/panel/"budgets.csv",csv_blob(rows))
    return rows


def efficiency(panel):
    rows=table(panel,"inference")
    report=[]
    for name in sorted({r["method"] for r in rows}):
        rr=[r for r in rows if r["method"]==name and r["status"]=="ok"]
        if not rr:
            continue
        def med(k):
            return median([float(r[k]) for r in rr])
        report.append([name,len(rr),dec(max(float(r["rss"]) for r in rr),1),
                       dec(med("serialized_bytes")/1024,1),dec(med("dictionary_bytes")/1024,1),
                       dec(med("trees"),1),dec(med("nodes"),1),dec(med("input_p95"),3),
                       dec(med("p50"),3),dec(med("p95"),3),dec(med("rows_s"),0)])
    return md(["Процедура","n","Пик, МиБ","Файл, КиБ","Словари, КиБ","Деревья","Узлы","Вход p95","p50","p95","Строк/с"],report)


def sensitivity():
    out=OUT/"H"
    choice=read_json(out/"decision.json")["winner"]
    rows=read_csv(out/"folds.csv")
    if {"frdnb","frdg"}.issubset({r["task"] for r in rows}):
        joined=[dict(r,family="fr_admin") if r["task"] in ("frdnb","frdg") else r for r in rows]
        stats.summarize(joined,"H",out/"administration")
        return contrast("H/administration",choice)
    return "Пара французских административных архивов не вошла в полном составе."


def report(panels):
    c=read_json(OUT/"D/C.json")
    u=read_json(OUT/"D/U.json")
    selection=c["budget"]
    lines=["# Сводные таблицы прямых проверок","",
           "Новые измерения запуска c01. Все строки с резервным прогнозом входят в основной итог. "
           "Сначала усреднены строки, затем внешние разбиения каждой задачи, задачи одной семьи и первичные семьи. "
           "CPU и задержка в основных таблицах усреднены в том же порядке. Время CPU включает последнюю попытку, "
           "которая могла выйти за лимит. Процедура может завершиться раньше при исчерпании профилей.","",
           "Δ равна потере выбранного метода минус потери контроля. В/Н/П считаются по семействам при допуске 10⁻¹². "
           "Ранг 1 лучший. Парные двусторонние интервалы 95% описательные, 50 000 выборок целых семейств. "
           "¹ Односторонняя граница 98,33% относится к трём сравнениям H. На S при U = C все границы описательные. "
           "Никакого поправочного переноса вывода с D. Сводки по малым панелям чувствительны к составу.",""]
    for panel in panels:
        d=OUT/panel
        if panel=="D":
            winner=selection
        else:
            winner=read_json(d/"decision.json")["winner"]
        subset=table(panel,"ranking")
        first=subset[0]
        cost=[r for r in attempts(panel) if r["mode"]=="budget"]
        over=sum(r["overshoot"]>0 for r in cost)
        lines.extend([f"## {panel} · {winner}","",
            f'Число семейств — {first["families"]}, задач — {first["tasks"]}, разбиений на процедуру — {first["folds"]}. '
            f'Число поисков, в которых оплачена и исключена из отбора просроченная попытка, — {over} из {len(cost)}.',"",
            quality(panel),"",contrast(panel,winner,(*RIVALS,selection,u["u"])),"",
            f"[Все фолды]({panel}/folds.csv) · [Ранги и ресурсы]({panel}/ranking.csv) · "
            f"[Общее успешное подмножество]({panel}/coverage.csv) · [Полные контрасты]({panel}/pairs.csv) · "
            f"[Бюджет]({panel}/budgets.csv) · [Срезы]({panel}/slices.csv)",""])
        if panel=="D":
            eligible={r["id"] for r in read_json(HERE/"candidates.json")["candidates"] if r["eligible"]}
            choices=[]
            for mode in ("short","budget","long","fixed"):
                ranked=table(panel,"ranking",mode)
                best=min((r for r in ranked if r["method"] in eligible and int(r["failures"])==0),
                         key=lambda r:float(r["loss"]),default=None)
                pool=[r for r in ranked if r["method"] in eligible and int(r["failures"])==0 and best
                      and float(r["loss"])<=float(best["loss"])+stats.RULES["D"]["within"]]
                choices.append([mode,best["method"] if best else "—", dec(best["loss"] if best else None),
                               ", ".join(r["method"] for r in pool) or "—",c[mode] or "—"])
            lines.extend(["### Чувствительность выбора на D","",
              md(["Режим","Мин. без отказов","Потеря","Окрестность 0,0005","По правилу"],choices),"",
              "[Достижение того же качества при трёх лимитах CPU](D/frontier.csv). "
              "Кривые используют допустимые префиксы одной гонки. Пустая ячейка означает недостижимость в этих точках. "
              "Фронты по времени обучения и одиночному прогнозу размечены в ranking.csv.",""])
            if u["c"]!=u["u"]:
                lines.extend(["### Изменение на D","",contrast("transfer",u["u"],[selection]),""])
        else:
            lines.extend(["### Ресурсы при успешном обучении","",
              "Медианы по фолдам без резервов. Память — максимальный рабочий набор процесса. "
              "Задержки в миллисекундах, 5 серий по 41 вызову. Пакет из 1024 строк. "
              "Размер контейнера зависит от формата. Расширенные симметричные деревья считаются с повторами порогов. "
              "Словари оценены отдельно и уже входят в файл модели.","",efficiency(panel),"",
              f"[Замеры каждого фолда]({panel}/inference.csv).","","### Где меняется знак","",individual(panel,winner),""])
        if panel=="H":
            plan=read_json(OUT/"H.protocol.json")["power"]
            n=int(first["families"])
            lines.extend(["### Проспективная точность и чувствительность","",
                md(["Контроль","s на D","Требуется семей","Чувствительность при фактическом n"],[
                  [m,dec(s["sd"]),s["required"],dec(plan["z"]*s["sd"]/math.sqrt(n))]
                  for m,s in plan["comparisons"].items()]),"",
                "Совместное требование — максимум трёх расчётных размеров. "
                "Нормальное приближение задаёт ориентир для мощности 80% на эффект 0,001.","",
                "### Сведение двух французских административных архивов в один голос","",sensitivity(),""])
    atomic(OUT/"TABLES.md",("\n".join(lines)+"\n").encode(),immutable=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panels",nargs="+",choices=["D","S","H"])
    report(p.parse_args().panels)
