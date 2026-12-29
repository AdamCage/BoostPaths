"""064. Verify the synthetic policy comparison, then render a 960 px figure."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
KEYS = ["B", "p", "law"]
LAWS = {
    "xor": "XOR",
    "switch": "Смена знака",
    "shift": "Сдвиг порогов",
    "mixed": "Смесь эффектов",
    "rotation": "Поворот",
    "step": "Ступень",
    "linear": "Линейный",
    "noise": "Шум",
}
WIDTH, HEIGHT, DPI = 960, 604, 100


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0.0)


def verify():
    """Reproduce all displayed estimates and both matched counterfactuals."""
    summary = pd.read_csv(ROOT / "ab_sim_summary.csv").set_index(KEYS)
    effects = pd.read_csv(ROOT / "ab_sim_effects.csv").set_index(
        [*KEYS, "target", "other"]
    )
    raw = pd.read_csv(ROOT / "ab_sim.csv.gz")
    hist = [*KEYS, "repeat"]
    assert len(raw) == 1024 * 14 and not raw.duplicated([*hist, "model"]).any()
    assert len(summary) == 32 and summary.n.eq(32).all()
    assert raw.groupby(hist).chosen.nunique().eq(1).all()
    decisions = raw[raw.model == "AutoPair"].set_index(hist).sort_index()
    values = raw.pivot(index=hist, columns="model", values="loss").sort_index()
    allow = decisions.chosen
    assert allow.dtype == bool
    np.testing.assert_array_equal(
        allow,
        decisions.gain
        > 0.5 * decisions.spread + 1e-10 / allow.index.get_level_values("B"),
    )
    q = allow.groupby(level=KEYS).transform("mean")
    cycle = allow.groupby(level=["B", "p"]).transform("mean")
    for prefix, target in (("", "AutoPair"), ("Joint", "JointAuto")):
        base, assigned = values[prefix + "Fresh"], values[prefix + "Always"]
        np.testing.assert_array_equal(values[target], np.where(allow, assigned, base))
        for name, prob in (("Within", q), ("Randomized", cycle)):
            values[prefix + name] = base + prob * (assigned - base)
    values["chosen"] = allow.astype(float)
    hist_rows = []
    for group, frame in values.groupby(level=KEYS):
        assert np.array_equal(
            frame.index.get_level_values("repeat"), np.arange(6400, 6432)
        )
        avg = summary.loc[group]
        close(avg.chosen, frame.chosen.mean())
        delta = frame.Always - frame.Fresh
        hit = (frame.chosen == (delta < 0))[delta.abs() > 1e-12].mean()
        close(avg.correct, hit)
        for prefix, target in (("", "AutoPair"), ("Joint", "JointAuto")):
            chosen = frame.chosen.to_numpy()
            gain = (frame[prefix + "Fresh"] - frame[prefix + "Always"]).to_numpy()
            contrast = (frame[prefix + "Within"] - frame[target]).mean()
            close(contrast, np.mean((chosen - chosen.mean()) * gain))
            close(avg[target], frame[target].mean())
            for other in (
                "Fresh",
                "Always",
                "Global",
                "Signal",
                "Within",
                "Randomized",
            ):
                opponent = prefix + other
                close(avg[opponent], frame[opponent].mean())
                d = frame[target] - frame[opponent]
                margin = t.ppf(0.975, 31) * d.std(ddof=1) / np.sqrt(32)
                info = effects.loc[(*group, target, opponent)]
                assert info.n == 32 and info.level == 0.95
                close(
                    [info.estimate, info.lo, info.hi],
                    [d.mean(), d.mean() - margin, d.mean() + margin],
                )
            if group[1] == 128 and group[2] in ("xor", "switch", "shift"):
                # Post-hoc sensitivity: refit q when resampling histories.
                # Identical indices across budgets, laws and forecast types.
                samples = np.random.default_rng(641927).integers(32, size=(40000, 32))
                active = chosen[samples]
                centered = active - active.mean(axis=1, keepdims=True)
                boot = np.mean(centered * gain[samples], axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                hist_rows.append([group[0], group[2], target, contrast, lo, hi])
    print(
        pd.DataFrame(
            hist_rows,
            columns=["B", "law", "target", "Within-Auto", "boot_low", "boot_high"],
        )
        .round(6)
        .to_string(index=False)
    )
    return summary, effects


def figure(summary, effects):
    """Use one common loss scale in both forest plots. Positive favors AutoPair."""
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    ink, sub, rule = "#112D43", "#445E70", "#D8E2E9"
    colors = ("#AA5315", "#124C98")
    ramp = LinearSegmentedColormap.from_list(
        "counts", ["#F2F7F7", "#A9DCD7", "#408F8C", "#06504D"]
    )

    def label(x, y, s, size=13, color=ink, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            family="DejaVu Sans",
            color=color,
            fontsize=size * 72 / DPI,
            fontweight="bold" if bold else "normal",
            zorder=5,
        )

    def bar(x0, y0, x1, y1, color=rule, width=1):
        ax.plot(
            [x0, x1],
            [y0, y1],
            linewidth=width * 72 / DPI,
            color=color,
            solid_capstyle="butt",
            zorder=2,
        )

    def dot(x, y, idx):
        ax.plot(
            x,
            y,
            marker=("o", "D")[idx],
            markersize=(6.8, 6.1)[idx] * 72 / DPI,
            markerfacecolor=colors[idx],
            markeredgewidth=0,
            zorder=4,
        )

    label(22, 28, "Когда AutoPair разрешает повтор пары", 24, bold=True)
    label(
        23,
        58,
        "Полная модель с Gate и ядром  ·  32 истории на условие  ·  два парных пути по 128 деревьев",
        14,
        sub,
    )
    bar(22, 80, 938, 80)
    label(22, 104, "Разрешений из 32", 16, bold=True)
    label(383, 104, "Выгода AutoPair при 128 признаках", 16, bold=True)
    for idx, b in enumerate((64, 128)):
        x = 735 + idx * 103
        dot(x, 103, idx)
        label(x + 11, 104, f"{b} меток", 12.5, colors[idx], True)
    xs = (177, 219, 273, 315)
    label(22, 132, "Признаки", 12, sub)
    for middle, p in ((198, 12), (294, 128)):
        label(middle, 132, str(p), 13, ink, True, "center")
        bar(middle - 39, 143, middle + 39, 143)
    for j, x in enumerate(xs):
        label(x, 154, ("64", "128")[j % 2], 12, colors[j % 2], True, "center")
    label(22, 154, "Метки", 12, sub)
    layouts = [("Global", 505), ("Within", 812)]
    centers = [191 + i * 42 for i in range(len(LAWS))]
    bottom = centers[-1] + 20
    scale = 6.05
    for other, middle in layouts:
        label(middle, 131, other + " − AutoPair", 14, bold=True, align="center")
        for tick in (-20, -10, 0, 10, 20):
            x = middle + tick * scale
            label(
                x,
                154,
                str(tick).replace("-", "−") if tick <= 0 else f"+{tick}",
                12,
                sub,
                align="center",
            )
            bar(
                x,
                171,
                x,
                bottom,
                "#899EAF" if tick == 0 else "#E7EEF1",
                1.3 if tick == 0 else 0.8,
            )
    bar(357, 92, 357, bottom)
    bar(658, 122, 658, bottom)
    for row, (law, name) in enumerate(LAWS.items()):
        y = centers[row]
        label(22, y, name, 14, bold=row < 3)
        if row in (3, 5):
            bar(22, y - 21, 938, y - 21)
        for j, x in enumerate(xs):
            key = ((64, 128)[j % 2], (12, 128)[j // 2], law)
            count = round(32 * summary.loc[key, "chosen"])
            ax.add_patch(
                Rectangle((x - 19.5, y - 17), 39, 34, fc=ramp(count / 32), lw=0)
            )
            label(x, y, str(count), 14, "white" if count >= 18 else ink, True, "center")
        for other, middle in layouts:
            for idx, b in enumerate((64, 128)):
                point = effects.loc[(b, 128, law, "AutoPair", other)]
                left, center, right = middle - scale * 1000 * np.array(
                    [point.hi, point.estimate, point.lo]
                )
                assert left >= middle - 20 * scale and right <= middle + 20 * scale
                h = y + (-7 if idx == 0 else 7)
                bar(left, h, right, h, colors[idx], 1.7)
                dot(center, h, idx)
    bar(22, 515, 938, 515)
    label(22, 536, "Справа от нуля лучше AutoPair.", 14, bold=True)
    label(
        294,
        536,
        "Шкала в тысячных Log Loss. Отрезки показывают номинальные 95% интервалы.",
        13,
        sub,
    )
    label(
        22,
        560,
        "Global решает после каждого дерева. Within перемешивает решения между историями того же условия.",
        13,
        sub,
    )
    label(
        22,
        583,
        "Для Within показано среднее по перестановкам. Интервал рассчитан при фиксированной частоте разрешений.",
        13,
        sub,
    )
    stream = BytesIO()
    canvas.print_png(stream, metadata={"Software": "boostpaths 064"})
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="verify the PNG with this Matplotlib build"
    )
    result = figure(*verify())
    file = ROOT / "mechanism.png"
    if parser.parse_args().check:
        assert file.read_bytes() == result
    else:
        file.write_bytes(result)
