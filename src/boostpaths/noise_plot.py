"""Figure for experiment 008, using only the verified interval estimates."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .noise import check, load, sha


def main():
    root = Path("results/008")
    cfg, basis = check("008", root)
    doc = load(root / "manifest.json")
    if doc["protocol_sha256"] != basis["protocol_sha256"] or doc["metrics_sha256"] != sha(root / "metrics.csv"):
        raise ValueError("Check protocol 008")
    levels = doc["outcome"]["levels"]
    doses = np.array(cfg["noise"])*100
    ink, muted = "#172e46", "#465d75"
    panels = [
        ("C", "Абсолютная кривизна C", "#087673", ".3f"),
        ("C_rel", "Кривизна на единицу энергии", "#b63c27", ".2f"),
        ("cosine", "Сходство поправок двух моделей", "#087673", ".2f"),
        ("risk", "Ожидаемый Log Loss", "#b63c27", ".3f"),
    ]
    fig, grid = plt.subplots(2, 2, figsize=(11.5, 6.7))
    fig.subplots_adjust(left=.085, right=.965, top=.78, bottom=.185, hspace=.66, wspace=.23)
    fig.text(.028, .925, "При добавлении шума поправки становятся меньше",
             color=ink, weight="bold", fontsize=18)
    fig.text(.03, .866, "CatBoost   /   100 деревьев   /   три синтетических мира   /   24 независимых повтора в каждом",
             color=muted, fontsize=11)
    for ax, (metric, label, color, fmt) in zip(grid.flat, panels, strict=True):
        stats = [levels[str(v)][metric]["all"] for v in cfg["noise"]]
        y, lo, hi = [np.array([s[k] for s in stats]) for k in ("mean", "low", "high")]
        span = hi.max()-lo.min()
        ax.set_ylim(lo.min()-.16*span, hi.max()+.24*span)
        ax.set_xlim(-2.3, 42.3)
        ax.set_xticks(doses, [f"{d:g}%" for d in doses])
        ax.set_title(label, loc="left", color=ink, fontsize=12, pad=9, weight="bold")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, form=fmt: format(v, form).replace(".", ",")))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=muted, pad=6, labelsize=10)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        ax.errorbar(doses, y, yerr=[y-lo, hi-y], color=color, marker="o", ms=5, lw=2,
                    capsize=4, capthick=1.5)
        for i in [0, -1]:
            ax.text(doses[i], hi[i]+.055*span, format(y[i], fmt).replace(".", ","),
                    ha="center", color=color, fontsize=10, weight="bold")
    fig.text(.5, .091, "Доля инвертированных меток в обучении", ha="center", color=ink, fontsize=11)
    fig.text(.03, .027, "Точки — средние по мирам. Отрезки — 95%-е интервалы для уровней. Сходство — косинус векторов поправок на общих новых данных.",
             color=muted, fontsize=9.6)
    fig.savefig(root / "noise.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
