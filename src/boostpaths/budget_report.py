"""Recreate the fourth-cycle figures and verify the saved paired comparisons."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .cli import sha

R = Path("results")
INK, GRAY = "#162F49", "#4A6073"
TEAL, BLUE, ORANGE = "#00766D", "#3A5897", "#B54424"
GRID = "#DDE6EE"
MECHANISMS = {"clean":"Без инверсий", "symmetric":"Случайные", "asymmetric":"Зависят от класса",
              "localized":"Зависят от признака"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evidence():
    root = R/"013"
    m = read(root/"manifest.json")
    receipt = read(root/"episteme-receipt.json")
    details = receipt["details"]
    if (receipt["verify"] != "matched" or not receipt["export_verified"]
            or m["protocol_sha256"] != details["protocol_sha256"]
            or any(sha(root/p) != h for p,h in details["files"].items())):
        raise ValueError("Check 013 audit")
    for mechanism, fields in details["differences"].items():
        for key, v in fields.items():
            value = m["outcome"]["comparisons"][mechanism][key]["expected"]["mean"]
            if abs(v-value) > 1e-14:
                raise ValueError("EpistemeOS differs")
    for ident in ("013","014"):
        path = R/ident
        manifest = read(path/"manifest.json")
        if any(sha(path/k) != h for k,h in manifest["files"].items()):
            raise ValueError("Unexpected file hash")
        with (path/"metrics.csv").open(encoding="utf-8", newline="") as file:
            scores = defaultdict(list)
            for row in csv.DictReader(file):
                if ident == "013":
                    keys = row["mechanism"], row["calibrator"]+"_"+row["budget"]
                    col = "expected"
                else:
                    keys = row["noise"], row["budget"]
                    col = "log_loss"
                scores[(*keys,row["method"])].append(float(row[col]))
            for (mechanism, mode, method), vals in scores.items():
                group = manifest["outcome"]["comparisons"][mechanism][mode]
                source = group["expected"] if ident=="013" else group["means"]
                if len(vals) != 96 or abs(np.mean(vals)-source[method])>1e-14:
                    raise ValueError("Method mean differs from CSV")
    return m["outcome"]["comparisons"], read(R/"014/manifest.json")["outcome"]["comparisons"]


def num(x, n):
    return f"{x:.{n}f}".replace(".",",").replace("-","−")


def style(ax, axis):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID)
    ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=GRAY)


def costs(synthetic, public, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.9,5.25))
    fig.subplots_adjust(left=.077,right=.965,top=.69,bottom=.235,wspace=.25)
    fig.text(.028,.90,"Как меняется качество с числом меток для калибровки",
             weight="bold",color=INK,fontsize=17)
    fig.text(.029,.815,"Инвертировано 20% меток в обучении. Меньше Log Loss — лучше. "
             "При нуле показаны исходные прогнозы.",fontsize=11,color=GRAY)
    for i, ax in enumerate(axes):
        style(ax, "y")
        budgets = [0,9,25,50,100,300,1000] if not i else [0,9,25,50,100,150]
        title = ("Симуляция   /   ошибки зависят от признака" if not i
                 else "Четыре таблицы UCI   /   случайные ошибки")
        ax.set_title(title, fontsize=11.4, weight="bold", color=INK, loc="left", pad=13)
        ax.axvspan(.70,1.30,color="#fff0e9")
        for method, color, marker in (("standard", BLUE, "o"), ("length", TEAL, "s")):
            if not i:
                y = [synthetic["localized"]["raw_0" if not n else f"platt_{n}"]["expected"][method]
                     for n in budgets]
            else:
                y = [public["symmetric"][str(n)]["means"][method] for n in budgets]
            ax.plot(range(len(y)), y, color=color, marker=marker, lw=2.2, ms=6 if not i else 5.7,
                    markerfacecolor="white" if method=="length" else color, markeredgewidth=1.6)
        ax.set_xticks(range(len(budgets)), [str(n) for n in budgets])
        ax.get_xticklabels()[1].set_color(ORANGE)
        ax.get_xticklabels()[1].set_weight("bold")
        ax.set_ylim((.478,.549) if not i else (.38,.51))
        ax.set_yticks([.48,.5,.52,.54] if not i else [.38,.41,.44,.47,.5])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _:num(x,2)))
        ax.set_ylabel("Ожидаемый Log Loss" if not i else "Тестовый Log Loss", color=GRAY, fontsize=10)
        ax.set_xlabel("Дополнительные метки", color=GRAY, labelpad=5)
    fig.text(.029,.085,"●  Обычный бустинг",color=BLUE,weight="bold",fontsize=10.4)
    fig.text(.248,.085,"□  Штраф за длину",color=TEAL,weight="bold",fontsize=10.4)
    fig.text(.48,.085,"9 меток   /   средние потери выросли у обоих методов",color=ORANGE,fontsize=10.4)
    fig.text(.029,.028,"По 96 пар в каждой точке. Для подбора каждой модели использовано ещё 150 строк валидации. "
             "Шаги по оси X показывают проверенные бюджеты.",color=GRAY,fontsize=9.1)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def differences(synthetic,path):
    fig,ax=plt.subplots(figsize=(11.7,5.6))
    fig.subplots_adjust(left=.23,right=.79,top=.755,bottom=.24)
    style(ax, "x")
    fig.text(.028,.91,"При каких ошибках помогает штраф за длину",color=INK,weight="bold",fontsize=18)
    fig.text(.029,.832,"Разница ожидаемого Log Loss между вариантом A и обычным бустингом. "
             "Отрицательные значения в пользу A.",color=GRAY,fontsize=11)
    ax.axvline(0,color=INK,lw=1)
    for i, (mech, label) in enumerate(MECHANISMS.items()):
        for j,(group, color, marker) in enumerate((("raw_0",BLUE,"o"),("platt_50",TEAL,"D"))):
            point=synthetic[mech][group]["expected"]
            v=point["mean"]
            ax.errorbar(v,i-.14+.28*j,xerr=[[v-point["low"]],[point["high"]-v]],fmt=marker,
                        color=color,ms=6.5,capsize=4,lw=1.8)
            ax.text(1.02+j*.148,i,("+" if v>0 else "")+num(v,4),color=color,
                    size=10.5,va="center",weight="bold" if mech=="localized" else "normal",
                    transform=ax.get_yaxis_transform())
    for j,(name,color) in enumerate((("До",BLUE),("После",TEAL))):
        ax.text(1.02+j*.148,1.035,name,transform=ax.transAxes,color=color,size=10,weight="bold")
    ax.set_yticks(range(4),list(MECHANISMS.values()))
    ax.set_xlim(-.031,.006)
    ax.set_ylim(3.55,-.58)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _:num(x,3)))
    fig.text(.03,.105,"●   До калибровки",color=BLUE,weight="bold",fontsize=10.6)
    fig.text(.275,.105,"◆   После калибровки на 50 дополнительных метках",color=TEAL,weight="bold",fontsize=10.6)
    fig.text(.03,.035,"В трёх режимах с ошибками инвертированы 110 из 550 меток. Отрезки показывают 95%-е интервалы "
             "по повторам внутри каждого из трёх миров.",color=GRAY,fontsize=9.4)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    synthetic, public = evidence()
    costs(synthetic, public, R/"013"/"budgets.png")
    differences(synthetic, R/"013"/"effects.png")
