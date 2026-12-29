"""Plot measured paired effects. Run after analysis062.py and dev_models.py."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analysis062 import HERE, read
from matplotlib.ticker import FuncFormatter

INK = "#16324b"
TEAL = "#007968"
RUST = "#b64629"
GRAY = "#50697c"
LINE = "#d8e2e8"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "text.color": INK,
        "axes.titlecolor": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.formatter.useoffset": False,
    }
)


def decimal(x, _):
    return f"{x:g}".replace(".", ",").replace("-", "−")


def save(fig, name):
    fig.savefig(
        HERE / (name + ".png"),
        dpi=170,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.24,
    )
    plt.close(fig)


def effect():
    e = read("effects.csv")
    f, axes = plt.subplots(1, 2, figsize=(12, 5.25), sharey=True)
    f.subplots_adjust(top=0.74, bottom=0.22, wspace=0.10)
    f.text(
        0.09,
        0.935,
        "Когда продолжение поиска улучшает прогноз",
        fontsize=19,
        weight="bold",
    )
    f.text(
        0.09,
        0.86,
        "Разность Log Loss × 1 000, Gate минус ранняя остановка. Ниже нуля лучше Gate.",
        color=GRAY,
        fontsize=12,
    )
    for ax, h, title in zip(
        axes,
        ["sign", "linear"],
        ["Ступенчатый сигнал", "Линейный сигнал"],
        strict=True,
    ):
        for y, c, mark, name in (
            ("raw", RUST, "s", "До калибровки"),
            ("cal", TEAL, "o", "После калибровки"),
        ):
            z = e[
                (e["shape"] == h)
                & (e.term == "simple")
                & (e.norm == "natural")
                & (e.rival == "early")
                & (e.metric == y)
            ]
            z = z.sort_values("theta")
            m = z["mean"] * 1000
            ax.fill_between(
                z.theta, z.low * 1000, z.high * 1000, color=c, alpha=0.14, linewidth=0
            )
            ax.plot(z.theta, m, marker=mark, color=c, lw=2.3, ms=6, label=name)
            ax.text(
                0.52,
                m.iloc[-1],
                f"{m.iloc[-1]:+.2f}".replace(".", ",").replace("-", "−"),
                va="center",
                color=c,
                weight="bold",
            )
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(title, fontsize=14)
        ax.set_xlim(-0.02, 0.632)
        ax.set_ylim(-9, 23)
        ax.set_yticks([-5, 0, 5, 10, 15, 20])
        ax.set_xticks([0, 0.1, 0.25, 0.4, 0.5])
        ax.xaxis.set_major_formatter(FuncFormatter(decimal))
        ax.yaxis.set_major_formatter(FuncFormatter(decimal))
        ax.grid(axis="y", color=LINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Вероятность смены знака θ", labelpad=9)
    handles, labels = axes[0].get_legend_handles_labels()
    f.legend(
        handles,
        labels,
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.075, 0.072),
        loc="center left",
    )
    f.text(
        0.92,
        0.064,
        "Полосы — парные 95% интервалы по 128 историям",
        ha="right",
        color=GRAY,
        fontsize=10,
    )
    save(f, "effect")


def local():
    s = read("steps.csv")
    f, axes = plt.subplots(2, 1, figsize=(11.9, 6.65), sharex=True)
    f.subplots_adjust(top=0.75, bottom=0.14, hspace=0.46, left=0.285, right=0.9)
    f.text(
        0.04,
        0.94,
        "Редкая полезная пара и цена остальных восстановлений",
        fontsize=18,
        weight="bold",
    )
    f.text(
        0.04,
        0.875,
        "Вклад в среднюю разность потерь одного шага, Gate минус ранняя остановка, × 1 000 000.",
        fontsize=11.4,
        color=GRAY,
    )
    f.text(
        0.04,
        0.826,
        "Чистое взаимодействие. Общие состояния Gate, по 12 288 наблюдений на каждый закон.",
        color=GRAY,
    )
    for ax, h, title in zip(
        axes, ["sign", "linear"], ["Ступенчатый сигнал", "Линейный сигнал"], strict=True
    ):
        ax.axvline(0, color=INK, lw=1.1)
        ax.grid(axis="x", color=LINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=13.2, pad=8)
        ax.set_yticks(
            [2, 1, 0], ["Есть оба признака", "Нет полной пары", "Итого по всем шагам"]
        )
        ax.set_ylim(-0.5, 2.52)
        ax.set_xlim(-91, 103)
        ax.xaxis.set_major_formatter(FuncFormatter(decimal))
        for j, k in enumerate(("pair", "other", "all")):
            z = s[
                (s["shape"] == h)
                & (s.theta == 0.5)
                & (s.metric == "early_raw")
                & (s.group == k)
            ].iloc[0]
            m = z.contribution * 1e6
            c = INK if k == "all" else (TEAL if m < 0 else RUST)
            ax.barh(2 - j, m, color=c, height=0.56)
            ax.text(
                m + np.sign(m) * 2,
                2 - j,
                f"{m:+.2f}".replace(".", ",").replace("-", "−"),
                va="center",
                ha="left" if m > 0 else "right",
                weight="bold",
                color=c,
            )
    f.text(
        0.04,
        0.035,
        "Без восстановления шаги совпадают. Отрицательный вклад уменьшает потерю. Оценка до калибровки.",
        color=GRAY,
        fontsize=10.5,
    )
    save(f, "mechanism")


def tasks():
    data = pd.read_csv(HERE / "dev_models.csv")
    wide = data.groupby(["task", "model"]).loss.mean().unstack()
    delta = ((wide.Gate - wide.Early) * 1000).sort_values()
    f, ax = plt.subplots(figsize=(10.5, 9.3))
    f.subplots_adjust(top=0.873, bottom=0.09, left=0.22, right=0.94)
    f.text(
        0.025,
        0.96,
        "На 42 задачах разработки единого преимущества нет",
        fontsize=17,
        weight="bold",
    )
    f.text(
        0.025,
        0.916,
        "Gate минус ранняя остановка, калиброванная Log Loss × 1 000. По четыре разбиения.",
        color=GRAY,
    )
    ax.set_yticks(np.arange(len(delta)), list(delta.index), fontsize=9)
    ax.invert_yaxis()
    ax.set_ylim(len(delta) - 0.3, -0.7)
    ax.xaxis.set_major_formatter(FuncFormatter(decimal))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE)
    ax.axvline(0, color=INK, lw=1)
    ax.barh(
        np.arange(len(delta)),
        delta,
        color=[TEAL if x < 0 else RUST for x in delta],
        height=0.64,
    )
    ax.set_xlim(-17, 15)
    ax.set_xticks(np.arange(-15, 16, 5))
    f.text(0.22, 0.032, "Лучше Gate", color=TEAL, weight="bold")
    f.text(0.94, 0.032, "Лучше ранняя остановка", color=RUST, weight="bold", ha="right")
    save(f, "tasks")


if __name__ == "__main__":
    effect()
    local()
    tasks()
