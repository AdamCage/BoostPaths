"""Rebuild descriptive figures and tables from verified experiments."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .cli import dump
from .metrics import evaluate, recall, summarize


INK = "#162f48"
BLUE = "#2667aa"
TEAL = "#007d70"
RUST = "#b14e28"
MUTED = "#546982"
METHODS_RU = {
    "score": "Финальный прогноз", "distance": "Расстояния",
    "tail": "Последняя четверть", "bag": "Вклады без порядка",
    "order": "Форма траектории", "shuffle": "Перемешанный путь",
    "leaves": "Поддержка в листьях", "combined": "Всё, кроме формы пути",
    "full": "Все блоки", "permuted": "Все блоки с перестановкой",
    "shap": "Финальный SHAP",
}


def _style(ax, axis):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e0e6ea", linewidth=.8)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=INK)


def _save(fig, path):
    fig.savefig(path, facecolor="white", dpi=155, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def _rankplot(recalls, path, title, caption):
    entries = sorted(recalls, key=recalls.get)
    fig, ax = plt.subplots(figsize=(8, 4.65))
    _style(ax, "x")
    for y, k in enumerate(entries):
        x = recalls[k]
        color = TEAL if k == "combined" else BLUE if k == "full" else MUTED
        ax.hlines(y, 0, x, lw=2, color=color, alpha=.42)
        ax.scatter(x, y, color=color, s=48, clip_on=False, zorder=3)
        ax.annotate(f"{100*x:.1f}%".replace(".", ","), (x, y), xytext=(9, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(entries)), [METHODS_RU[k] for k in entries])
    ax.set_xlim(0, max(recalls.values()) * 1.22)
    ax.set_ylim(-.6, len(entries) - .4)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axvline(.1, color=RUST, lw=1.1, linestyle="--")
    ax.set_xlabel("Доля найденных объектов среди 10% наиболее нестабильных",
                  labelpad=10, color=INK)
    fig.text(-.16, .995, title, color=INK, fontsize=15, weight="bold")
    fig.text(-.16, .935, caption, color=MUTED, fontsize=10)
    _save(fig, path)


def _first(config, out):
    from .instability import panels
    details = evaluate(config, out / "scores.csv")
    summary = summarize(config, details)
    dump(out / "summary.json", summary)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=details[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    # Post-hoc diagnostic. Two half-size references are noisy, not upper bounds.
    overlap = []
    for world, n, rep in panels(config):
        with np.load(out / "panels" / f"{world}-{n}-{rep}.npz") as archive:
            left, right = np.array_split(archive["ref_b"], 2)
            overlap.append(recall(left.std(axis=0, ddof=1), right.std(axis=0, ddof=1)))
    dump(out / "reference_check.json", {
        "post_hoc": True, "refits_per_half": len(left),
        "mean_top_decile_overlap": float(np.mean(overlap)), "overlap_by_panel": overlap,
    })
    _rankplot(summary["recall"], out / "retrieval.png",
              "Какие признаки помогают найти нестабильные прогнозы?",
              "Три синтетических мира  ·  48 тестовых выборок  ·  Пунктир — случайный отбор")


def _credit_case(config, out):
    from catboost import CatBoostClassifier
    from scipy.special import expit
    from .worlds import generate, scenario
    from .paths import extract_path

    with (out / "credit_rows.csv").open(encoding="utf-8") as file:
        case = next((r for r in csv.DictReader(file)
                     if int(r["n_high"]) == 9 and int(r["reverse"]) == 1), None)
    if not case:
        return
    rep, row = int(case["replicate"]), int(case["row"])
    seq = np.random.SeedSequence(config["seed"]).spawn(config["replicates"] + 1)
    fit_seed, query_seed, model_seed = seq[rep].generate_state(9).tolist()[4:7]
    train = generate("credit", config["n_train"], fit_seed, n_high=9)
    query = generate("credit", config["queries"], query_seed, segment="high")
    grid = [scenario(query, a) for a in config["amounts"]]
    clf = CatBoostClassifier(**config["model"], random_seed=model_seed, thread_count=1,
                             verbose=False, allow_writing_files=False).fit(train.X, train.y)
    trace = extract_path(clf, np.stack([s.X[row] for s in grid]))
    amounts = config["amounts"]
    q, p = expit(trace.raw[:, -1]), np.asarray([s.p[row] for s in grid])
    for tag, vector in (("q", q), ("p", p)):
        np.testing.assert_allclose(vector, [float(case[f"{tag}{a}"]) for a in amounts],
                                   atol=1e-12, rtol=0)
    diff = trace.increments[-1] - trace.increments[0]
    support = np.flatnonzero(diff)
    if len(support) != int(case["active"]):
        raise ValueError("Unexpected active leaves")
    dump(out / "case.json", {
        "selection": "first reverse in n_high=9, post hoc",
        "replicate": rep, "row": row, "amounts": amounts, "probabilities": q.tolist(),
        "true_probabilities": p.tolist(), "logit_difference": float(diff.sum()),
        "tree_changes": {str(t + 1): float(diff[t]) for t in support},
        "support": {str(a): int((train.X[:, 0] >= s.X[row, 0]).sum())
                    for a, s in zip(amounts, grid, strict=True)},
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.65), gridspec_kw={"wspace": .32})
    for ax in (a, b):
        _style(ax, "y")
    a.plot(amounts, p, color=TEAL, lw=2, marker="o", label="Истинная вероятность")
    a.plot(amounts, q, color=BLUE, lw=2, marker="s", label="Прогноз CatBoost")
    a.set_xticks(amounts)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_xlabel("Сумма заявки, млн", color=INK, labelpad=8)
    a.legend(frameon=False, loc="center", fontsize=9)
    a.set_title("Вероятность события", loc="left", color=INK, fontsize=12, pad=14)
    x = np.arange(len(diff) + 1)
    series = np.r_[0, np.cumsum(diff)]
    b.step(x, series, where="post", color=BLUE, lw=2)
    b.scatter(support+1, series[support+1], color=RUST, s=35, zorder=3)
    b.set_xlim(0, len(diff))
    b.margins(y=.18)
    for t in support[:4]:
        b.annotate(f"№ {t+1}", (t+1, series[t+1]), xytext=(0, 10 if diff[t] > 0 else -16),
                   textcoords="offset points", ha="center", color=RUST, fontsize=9)
    b.set_title("Разница логитов при 50 и 25 млн", loc="left", color=INK, fontsize=12, pad=14)
    b.set_xlabel("Число деревьев", color=INK, labelpad=8)
    fig.text(.115, 1.11, "Как сформировался обратный отклик на рост суммы", color=INK,
             fontsize=15, weight="bold")
    fig.text(.115, 1.03, f"Синтетическая компания  ·  Повтор {rep}, строка {row}  ·  "
                         "9 повышенных сумм в обучении", color=MUTED, fontsize=10)
    _save(fig, out / "case.png")


def render(identifier, config, out):
    if identifier == "001":
        _first(config, out)
    elif identifier == "002":
        _credit_case(config, out)
    elif identifier == "003":
        values = json.loads((out / "manifest.json").read_bytes())["outcome"]["recall"]
        _rankplot(values, out / "retrieval.png",
                  "Отбор нестабильных прогнозов на South German Credit",
                  "Восемь разбиений одной таблицы  ·  Пунктир — случайный отбор")
    else:
        print(json.dumps(json.loads((out / "manifest.json").read_bytes())["outcome"], indent=2))
