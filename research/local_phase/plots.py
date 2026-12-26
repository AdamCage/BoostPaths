"""Plot prespecified comparisons from main_effects.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from report import HERE, load


def render():
    df = load("main_effects.csv")
    order = [(k, w) for k in (2, 3, 8, 1)
             for w in ("additive", "interaction", "smooth", "contrast")]
    labels = ["Сумма", "Пары", "Гладкий", "Контраст"] * 4
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 8.6), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.251, right=.965, bottom=.155, top=.818, wspace=.16)
    ink = "#122e45"
    fig.text(.028,.943,"Что меняет индивидуальная граница",weight="bold",size=21,color=ink)
    fig.text(.029,.901,"128 меток   /   128 обучений в каждом условии   /   разность средних потерь с парным 95% интервалом",color=ink,size=11)
    for i, (ax, a, b, title, tint) in enumerate(zip(
            axes, ("hard","local"), ("cv","global"),
            ("Остановка готовой модели", "Изменение обучения и прогноза"),
            ("#007971", "#aa4723"))):
        xy = df.query("a == @a and b == @b and measure == 'risk'").set_index(["k", "world"]).loc[order]
        ax.set_title(title, fontsize=12.8, weight="bold", loc="left", color=ink, pad=13)
        ax.set_ylim(15.65,-.65)
        for block in (0, 2):
            ax.axhspan(4*block-.5, 4*block+3.5, color="#f0f5f8", zorder=-1)
        if i == 0:
            for j, txt in enumerate(("2 класса","3 класса","8 классов","Регрессия")):
                ax.text(-.728, 4*j+1.5, txt, va="center", transform=ax.get_yaxis_transform(),
                        size=11.2, color=ink, weight="bold")
            ax.set_yticks(range(16), labels, fontsize=10.4)
            ax.set_xticks([-.01,-.005,0,.005])
            ax.set_xlim(-.011,.0055)
        else:
            ax.set_yticks([])
            ax.set_xticks([0,.01,.02,.03,.04])
            ax.set_xlim(-.002, max(.044,xy.upper.max()+.002))
            ax.axvline(.01,ls="--",color="#ba842e",lw=1.5)
        ax.spines[:].set_visible(False)
        ax.axvline(0,color=ink,lw=1.05)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".",",")))
        ax.tick_params(length=0,pad=7,colors=ink)
        ax.grid(axis="x",c="#d7e1e9",lw=.7)
        ax.errorbar(xy.delta,range(16),xerr=[xy.delta-xy.lower,xy.upper-xy.delta],
                    fmt="o",color=tint,markersize=5.8,elinewidth=1.65,capsize=2.9)
        ax.set_xlabel(f"{a}  −  {b}", color=tint, weight="bold", labelpad=9, size=11)
    fig.text(.03,.052,"Левее нуля — лучше для индивидуального правила. Справа пунктиром отмечен допуск +0,01. Масштабы осей различаются.", color=ink, size=10)
    fig.text(.03,.024,"Классификация — Log Loss. Регрессия — MSE / дисперсия ответов на обучении. Интервалы показаны без поправки на множественность.", color=ink, size=9.6)
    fig.savefig(HERE/"effects.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    render()
