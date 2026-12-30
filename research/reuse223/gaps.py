"""Descriptive validation-only audit of existing 223, 212 and 218 journals."""
import json
from math import isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import mean, quantiles


RESULTS = Path(__file__).resolve().parents[2] / "results"


def _journal(tag, n):
    path = RESULTS / str(tag) / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != n:
        raise ValueError((tag, "incomplete journal"))
    return rows


def _signature(p):
    # Sort expert IDs. Exchanging the two experts reverses the orientation
    # of the selector. The product of its signs is invariant to their order.
    left, right = p["left"], p["right"]
    experts = tuple(sorted((w["column"], w["direction"], w["cut"]) for w in (left, right)))
    selector = tuple(sorted(zip(p["columns"], p["cuts"], strict=True)))
    sign = p["orientation"] * (1 if experts[0][0] == left["column"] else -1)
    a, b = tuple(z[0] for z in experts), tuple(z[0] for z in selector)
    return a, b, (a, b), experts, selector, (experts, selector, sign)


def _records():
    base = {}
    for panel, source in (
            ("develop", [v["records"]["scaled"] for v in _journal(212, 166)]),
            ("transfer", [v for v in _journal(218, 250) if v["model"] == "scaled"])):
        for r in source:
            key = r["task"], r["seed"]
            if key in base or r["model"] != "scaled":
                raise ValueError((key, "duplicate or wrong reference"))
            base[key] = panel, r
    pairs, passed = {}, []
    for row in _journal(223, 216):
        t, s = key = row["task"], row["seed"]
        panel, ref = base.pop(key)
        info = row["info"]
        losses, n = ref["path_losses"], ref["n_valid"]
        if (row["panel"] != panel or row["training_hash"] != ref["training_hash"]
                or len(losses) != 6 or not all(isfinite(x) and x >= 0 for x in losses) or n <= 0):
            raise ValueError((key, "different design or invalid losses"))
        sig, ok, selected = None, False, False
        if info["proposal"] is not None:
            sig = _signature(info["proposal"])
            q = info["norm"]
            threshold = sqrt(2*q*log(100.))
            if not isclose(threshold, info["threshold"], rel_tol=1e-12):
                raise ValueError((key, "threshold"))
            ok = q > 0 and info["statistic"] > threshold
            if ok:
                tree, best = info["loss"], min(losses)
                if not isfinite(tree) or tree < 0:
                    raise ValueError((key, "invalid tree loss"))
                selected = tree + 1/n < best
                passed.append((t, s, n, tree-best, n*(tree-best)))
        if ok != info["passed"] or selected != info["selected"]:
            raise ValueError((key, "decision"))
        pairs.setdefault(t, []).append((s, sig, ok, ref["split_hash"], ref["data_hash"],
                                        ref["training_hash"]))
    if base or len(pairs) != 108:
        raise ValueError("unmatched tasks")
    for t, pair in pairs.items():
        pair.sort(key=lambda r: r[0])
        if len(pair) != 2 or pair[0][0] % 1000 != 11 or pair[1][0] != pair[0][0] + 3:
            raise ValueError((t, "unexpected seed pair"))
    return list(pairs.values()), passed


def _number(x, digits=6):
    return f"{x:+.{digits}f}".replace(".", ",").replace("-", "−")


def gaps():
    """Return a Markdown summary. No test score enters these calculations."""
    pairs, good = _records()
    wins = sum(r[3] < 0 for r in good)
    picked = sum(r[4] < -1 for r in good)
    proposals = sum(v[1] is not None for pair in pairs for v in pair)
    strata = {j: [pair for pair in pairs if sum(r[2] for r in pair) == j] for j in range(3)}
    both = strata[2]
    if not good or not both:
        raise ValueError("No paired passes")
    fixed = sum(a[3] == b[3] for a, b in both)
    if any(a[4] != b[4] or a[5] == b[5] for a, b in both):
        raise ValueError("unexpected external data or training pairing")
    out = [
        "# 223. Валидационная потеря после условного теста",
        "",
        f"На 108 знакомых задачах алгоритм предложил прямое дерево в {proposals} из 216 подгонок. "
        f"Условный тест прошло {len(good)} предложение. Ещё до требования выигрыша на один нат "
        f"число побед над лучшей из шести траекторий `scaled` составило **{wins} из {len(good)}**. "
        f"Число фактических замен — {picked}.",
        "",
        "Чтобы получить Δ, из средней валидационной потери дерева вычитаем минимум шести потерь. "
        "Суммарная Δ равна произведению разности на размер валидации. Для выбора "
        "требовалась суммарная Δ строго ниже −1. Все прошедшие подгонки имеют равный вес. "
        "Квартили получены линейной интерполяцией между порядковыми статистиками.",
        "",
        "| Δ | Минимум | Q1 | Медиана | Q3 | Максимум | Среднее |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, i, precision in (("Нат на строку", 3, 6), ("Нат суммарно", 4, 3)):
        v = [r[i] for r in good]
        values = [min(v), *quantiles(v, n=4, method="inclusive"), max(v), mean(v)]
        out.append(f"| {label} | " + " | ".join(_number(x, precision) for x in values) + " |")
    # Include the three smallest gaps by each unit, taking their union.
    closest = {r for i in (3, 4) for r in sorted(good, key=lambda x: x[i])[:3]}
    out += [
        "", "Три наименьших разрыва по каждой шкале, без повторного включения одной подгонки.",
        "", "| Задача | Семя | Строк валидации | Δ на строку | Δ суммарно |",
        "|---|---:|---:|---:|---:|",
    ]
    for t, s, n, d, total in sorted(closest, key=lambda x: (x[4], x[0], x[1])):
        out.append(f"| `{t}` | {s} | {n} | {_number(d)} | {_number(total, 3)} |")
    out += [
        "", "## Повторяемость на двух семенах",
        "", "| Семена | Задач | Прошли на первом | На втором | На обоих |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed in [*sorted({p[0][0] for p in pairs}), None]:
        group = [p for p in pairs if seed is None or seed == p[0][0]]
        label = "Все" if seed is None else f"{seed} / {seed+3}"
        counts = [sum(p[j][2] for p in group) for j in (0, 1)]
        out.append(f"| {label} | {len(group)} | {counts[0]} | {counts[1]} | "
                   f"{sum(x[2] and y[2] for x, y in group)} |")
    out += [
        "",
        f"Порог преодолён на {len(both)+len(strata[1])} задачах хотя бы раз, "
        f"на {len(strata[1])} ровно один раз. Ниже указано число задач с совпадением "
        "на двух семенах. Срезы вложены.",
        "",
        "| Срез | Задач | Столбцы экспертов | Столбцы селектора | Оба набора | "
        "Эксперты с границами и знаками | Селектор с границами | Всё правило |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in (("Есть два предложения", pairs), ("Прошли хотя бы раз", strata[1]+both),
                         ("Прошли оба раза", both)):
        complete = [(x[1], y[1]) for x, y in group if x[1] and y[1]]
        counts = [sum(a[i] == b[i] for a, b in complete) for i in range(6)]
        out.append(f"| {label} | {len(complete)} | " + " | ".join(map(str, counts)) + " |")
    out += [
        "",
        "Сопоставлены закодированные столбцы предложений до переобучения. Перестановка экспертов "
        "учтена сменой ориентации. Весь набор условий включает ориентацию селектора. "
        "Номер границы в сетке не гарантирует совпадения исходного значения. "
        f"На {fixed} из {len(both)} задач с двумя прохождениями исходное внутреннее разбиение "
        "на обучение и валидацию оставалось тем же. Валидационные строки повторялись, "
        "хотя часть обучающих профилей исключали заново. Внешний тест оставался общим "
        "на всех этих задачах. Повторы зависимы.",
        "",
        "Даже ближайшее по суммарной потере дерево уступило лучшей траектории на "
        f"{_number(min(r[4] for r in good), 3).lstrip('+')} ната. Условный сигнал сам по себе "
        "не обеспечил выигрыша у лучшего из шести путей по критерию отбора. "
        "Аудит проведён после опыта только по валидации. "
        "Он не оценивает качество на внешнем тесте.",
        "",
        "Воспроизведение из корня проекта через `python -BS research/reuse223/gaps.py`. "
        "Использованы только журналы 212, 218 и 223.",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(gaps(), end="")
