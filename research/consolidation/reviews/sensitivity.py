"""Post hoc D diagnostics built solely from published fold and aggregate CSV tables.

No training, predictions, external cohorts, candidate ranking or model decisions.
Run once with no arguments to create sensitivity.csv and sensitivity.md, then --check.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
D = HERE.parents[2] / "results/consolidation/c01/D"
WEAVE, STRAND, TREE, BARE = "weave262", "strand261", "tree261", "bare262"
LIBS = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
REGIMES = ("short", "budget", "long", "fixed", "uncalibrated", "numeric")
FOUR = ("musk", "circor", "gas", "mice")
EXTERNAL263 = FOUR + ("parkinson", "toronto_2024", "icu", "trans")
METRICS = ("loss", "brier", "ece", "tail")
EPS = 1e-12


def read(name):
    with (D / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            if record["panel"] != "D":
                raise ValueError(f"Unexpected panel in {name}")
            yield record


def contrasts():
    for mode in REGIMES:
        controls = [*LIBS, BARE, "axis252"]
        if mode != "numeric":
            controls += [STRAND, TREE]
            for ref in (*LIBS, TREE):
                yield STRAND, mode, ref, mode
        for ref in controls:
            yield WEAVE, mode, ref, mode
    for m in (WEAVE, STRAND, BARE, TREE, *LIBS):
        yield m, "fixed", m, "uncalibrated"
        yield m, "budget", m, "fixed"
    for m in (WEAVE, STRAND):
        for ref in LIBS:
            yield m, "fixed", ref, "six"


def load():
    groups = defaultdict(dict)
    for row in read("folds"):
        bucket = groups[row["method"], row["mode"]]
        key = row["family"], row["task"], int(row["fold"])
        if key in bucket:
            raise ValueError(f"Duplicate fold {key}")
        bucket[key] = row
    expected = groups[WEAVE, "budget"]
    counts = Counter()
    for (family, _, _), row in expected.items():
        counts[family] += int(row["n"])
    if (len(expected), len({t for f, t, i in expected}), len(counts)) != (99, 35, 34):
        raise ValueError("Incomplete D roster")
    for method, mode in sorted({c[k:k+2] for c in contrasts() for k in (0, 2)}):
        rows = groups[method, mode]
        if rows.keys() != expected.keys():
            raise ValueError(f"Coverage mismatch {method} {mode}")
        for key, r in rows.items():
            if (r["n"] != expected[key]["n"] or len(r["sha256"]) != 64 or
                    r["status"] not in ("ok", "over_budget") or
                    any(not math.isfinite(float(r[s])) for s in METRICS)):
                raise ValueError(f"Invalid record {method} {mode} {key}")
    families = {(r["method"], r["mode"], r["family"]): float(r["loss"]) for r in read("families")}
    pairs = {(r["candidate"], r["mode"], r["reference"], r["mode"]): r for r in read("pairs")}
    return groups, counts, families, pairs


def aggregate(rows):
    # Equal weight per fold within task, then equal weight per task within family.
    tasks, families = defaultdict(list), defaultdict(list)
    for (family, task, _), vals in rows:
        tasks[family, task].append(vals)
    for (family, _), values in tasks.items():
        families[family].append(tuple(map(fmean, zip(*values))))
    return {f: tuple(map(fmean, zip(*values))) for f, values in families.items()}


def sign(x):
    return int(x > EPS) - int(x < -EPS)


def deletion_counts(deltas):
    n, total = len(deltas), math.fsum(deltas)
    result = {}
    for k in (1, 2):
        remaining = [(total - math.fsum(removed)) / (n-k)
                     for removed in combinations(deltas, k)]
        result.update({f"omit{k}_min": min(remaining), f"omit{k}_max": max(remaining),
                       f"omit{k}_flips": sum(sign(x) * sign(total/n) == -1 for x in remaining),
                       f"omit{k}_within": sum(abs(x) <= .0005 for x in remaining)})
    return result


def compare(pair, groups, counts, families, pairs):
    a, ma, b, mb = pair
    left, right = groups[a, ma], groups[b, mb]
    keys = sorted(left)

    def vals(key):
        x, y = left[key], right[key]
        return (float(x["loss"]), float(y["loss"]),
                *(float(x[m])-float(y[m]) for m in METRICS[1:]))

    both = [k for k in keys if left[k]["status"] == right[k]["status"] == "ok"]
    if not both:
        raise ValueError(f"No successful folds in common for {pair}")
    combined = aggregate((k, vals(k)) for k in keys)
    for f, item in combined.items():
        if abs(item[0] - families[a, ma, f]) > EPS or abs(item[1] - families[b, mb, f]) > EPS:
            raise ValueError(f"Family loss mismatch {pair} {f}")
    delta = {f: v[0] - v[1] for f, v in combined.items()}
    effect = sorted(delta, key=lambda f: (-abs(delta[f]), f))
    ranked = sorted(delta, key=delta.get)
    size = sorted(counts, key=lambda f: (-counts[f], f))
    trim = len(ranked) // 10
    masks = {"full": (), "both_ok": (), "omit_musk_circor": FOUR[:2], "omit_four": FOUR,
             "omit_263": EXTERNAL263, "trim10": ranked[:trim] + ranked[-trim:]}
    for k in (1, 2, 5):
        masks[f"omit_size{k}"] = size[:k]
        masks[f"omit_abs{k}"] = effect[:k]
    for f in ("whisky", "coupon", "parkinson"):
        masks[f"omit_{f}"] = (f,)
    for name, exclude in masks.items():
        if not set(exclude) <= combined.keys():
            raise ValueError(f"Unknown family in {name}")
        subset = both if name == "both_ok" else [k for k in keys if k[0] not in exclude]
        metrics = (aggregate((k, vals(k)) for k in both) if name == "both_ok" else
                   {f: v for f, v in combined.items() if f not in exclude})
        diff = [u-v for u, v, *_ in metrics.values()]
        loss_a, loss_b, brier, ece, tail = map(fmean, zip(*metrics.values()))
        signs = Counter(map(sign, diff))
        removed = sorted(combined.keys() - metrics.keys())
        row = dict(left=a, left_mode=ma, right=b, right_mode=mb, check=name,
                   removed="|".join(removed), families=len(metrics),
                   tasks=len({k[1] for k in subset}), folds=len(subset),
                   test_rows=sum(int(left[k]["n"]) for k in subset),
                   left_failures=sum(left[k]["status"] != "ok" for k in subset),
                   right_failures=sum(right[k]["status"] != "ok" for k in subset),
                   same_sha=sum(left[k]["sha256"] == right[k]["sha256"] for k in subset),
                   left_loss=loss_a, right_loss=loss_b, mean=fmean(diff), median=median(diff),
                   wins=signs[-1], ties=signs[0], losses=signs[1],
                   delta_brier=brier, delta_ece=ece, delta_tail=tail)
        if name == "full":
            row.update(deletion_counts(diff))
            row.update(top1=effect[0], delta1=delta[effect[0]], top2=effect[1], delta2=delta[effect[1]])
            if ma == mb:
                src = pairs[pair]
                for key in ("mean", "median", "wins", "ties", "losses", "families", "tasks"):
                    if abs(row[key] - float(src[key])) > EPS:
                        raise ValueError(f"Mismatch in pairs.csv {pair} {key}")
                for k, s in (("min", "low"), ("max", "high")):
                    for j in (1, 2):
                        if abs(row[f"omit{j}_{k}"] - float(src[f"without{j}_{s}"])) > EPS:
                            raise ValueError(f"Deletion bounds mismatch {pair}")
        yield row


def number(x):
    return f"{x:+.6f}".replace(".", ",").replace("-", "−")


def table(head, body):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(head), line(["---"]+["---:"]*(len(head)-1)), *map(line, body)])


def report(rows, counts):
    index = {(r["left"], r["left_mode"], r["right"], r["right_mode"], r["check"]): r
             for r in rows}

    def pair(method, ref, mode="budget", check="full", other=None):
        return index[method, mode, ref, other or mode, check]

    def cal(method, check="full"):
        return pair(method, method, "fixed", check, "uncalibrated")

    def change(method):
        return pair(method, method, "budget", "full", "fixed")["mean"]

    def grid(mode, check="full", left=WEAVE, other=None):
        return [number(pair(left, lib, mode, check, other)["mean"]) for lib in LIBS]

    def outcome(r):
        return f'{r["wins"]}/{r["ties"]}/{r["losses"]}'

    def calibration():
        for m in (*LIBS, WEAVE, STRAND, BARE, TREE):
            r = cal(m)
            yield [LIBS.get(m, m), f'{r["same_sha"]}/{r["folds"]}', number(r["mean"]),
                   number(r["median"]), outcome(r), number(r["delta_ece"]), number(r["delta_brier"])]

    def decompose():
        for m, label in LIBS.items():
            raw = pair(WEAVE, m, "uncalibrated")["mean"]
            adjust = cal(WEAVE)["mean"] - cal(m)["mean"]
            shift = change(WEAVE) - change(m)
            budget = pair(WEAVE, m)["mean"]
            if abs(raw + adjust + shift - budget) > EPS:
                raise ValueError("Non-additive decomposition")
            yield [label, *map(number, (raw, adjust, shift, budget))]

    def fallback():
        for mode in ("short", "budget"):
            for m in (*LIBS, "axis252"):
                r = pair(WEAVE, m, mode)
                ok = pair(WEAVE, m, mode, "both_ok")
                yield [mode + " · " + LIBS.get(m, m), f'{r["left_failures"]}/{r["right_failures"]}',
                       number(r["mean"]), ok["folds"], ok["families"], number(ok["mean"])]

    def outliers():
        for mode in ("budget", "fixed", "uncalibrated"):
            for m, label in LIBS.items():
                r = pair(WEAVE, m, mode)
                yield [mode + " · " + label, number(r["mean"]), number(r["median"]), outcome(r),
                       r["top1"] + ", " + r["top2"], number(pair(WEAVE, m, mode, "omit_abs2")["mean"]),
                       number(pair(WEAVE, m, mode, "trim10")["mean"])]

    def deletions():
        for m in (STRAND, BARE, TREE, "axis252", *LIBS):
            r = pair(WEAVE, m)
            yield [LIBS.get(m, m), number(r["mean"]), number(r["median"]), outcome(r),
                   number(r["omit1_min"]), number(r["omit1_max"]), r["omit1_flips"], r["omit2_flips"]]

    sizes = ", ".join(f"{f} ({n})" for f, n in counts.most_common(5))
    lib_head = ["Сравнение", *LIBS.values()]
    w_s, w_b = pair(WEAVE, STRAND), pair(WEAVE, BARE)
    w_cat = pair(WEAVE, "catboost")
    weakest = pair(WEAVE, "catboost", "uncalibrated", "omit_abs2")

    reduced = [
        ("Все 34", "full"), ("Без 5 самых больших по n", "omit_size5"),
        ("Без musk и circor", "omit_musk_circor"), ("Без четырёх", "omit_four"),
        ("Без восьми из 263", "omit_263"),
    ]
    regime_rows = [["262 · " + mode, *grid(mode)] for mode in REGIMES]
    regime_rows.append(["262 · fixed против six", *grid("fixed", other="six")])
    regime_rows.extend(["261 · " + mode, *grid(mode, left=STRAND)]
                       for mode in ("short", "budget", "long", "fixed", "uncalibrated"))
    influence = [[label, *[number(cal(m, check)["mean"]) for m in LIBS]]
                 for label, check in reduced]
    removed = [[mode + " · " + label.lower(), *grid(mode, check)]
               for mode in ("budget", "uncalibrated") for label, check in reduced]
    return f"""# Насколько результат Weave зависит от режима и состава D

На 34 семействах D при штатном бюджете Weave имеет меньший средний log loss, чем каждая из трёх библиотек. Знак сохраняется при удалении любых двух семейств. **Величина разрыва зависит от внешней калибровки и нескольких крупных ошибок.** В коротком режиме средний результат хуже LightGBM и XGBoost. Внутри BoostPaths разница Weave и Strand мала, и знак среднего меняется уже при удалении одного семейства.

Это описательная проверка после раскрытия D. Наборы исключаемых семейств выбраны после просмотра результатов, в том числе по величине разностей. Эти проверки показывают чувствительность. Использовать их как основание для исключения задач из основного сравнения нельзя. Все исходные задачи и решения по [зарегистрированному правилу](../decision_rule.yaml) сохранены.

## Как читать сравнения

Δ — log loss левой процедуры минус log loss правой, отрицательная величина благоприятна для левой. Сначала усреднены строки внутри фолда, затем фолды внутри задачи, задачи внутри семейства и 34 семейства поровну. Всего 35 задач и 99 фолдов. В `toronto_2024` задачи `ttc` и `shelter` получают по половине веса семейства. В/Н/П — числа выигрышей, ничьих при |Δ| ≤ 10⁻¹² и проигрышей по семействам.

В строках 262 и 261 слева соответственно `weave262` и `strand261`. Справа — библиотека из заголовка столбца. Внутри строк режим одинаков у обеих сторон, кроме специально отмеченного сравнения с `six`.

{table(lib_head, regime_rows)}

- В `short`, `budget` и `long` лимиты процессорного времени равны ¼B, B и 4B. [Базовый лимит B в секундах](../design.py#L18-L19) зависит от числа обучающих строк и исходных полей. Из завершённых в лимит профилей выбирается лучший по валидации. Полная цена начатой попытки может превысить лимит. При отсутствии допустимого профиля учитывается константа Джеффриса с обучающей части.
- В `fixed` используется первый профиль. У библиотек это одна модель до 512 итераций, у Weave и Strand ансамбль из шести путей до 256 итераций на путь. В `numeric` используется первый профиль с общим численным представлением вместо нативных категорий. В `six` усредняются логиты шести профилей библиотеки. Равное число компонентов в последней проверке не гарантирует равных трудозатрат.
- См. [состав профилей](../design.py#L39-L53), [выбор и резерв](../engine.py#L170-L224), [преобразование данных](../adapters.py#L292-L309).

## Что действительно меняет отключение калибровки

Здесь левая процедура — `fixed`, правая — `uncalibrated` того же метода. Обе используют одну и ту же подгонку первого профиля. [При прогнозе](../engine.py#L227-L232) для внешнего преобразования логита устанавливаются наклон 1 и сдвиг 0. У библиотек эта [регуляризованная аффинная поправка](../adapters.py#L258-L272) обучается отдельно от ранней остановки. Столбец SHA показывает число одинаковых SHA-256 у [файлов логитов](../engine.py#L265-L275). Для ECE использовано десять интервалов [по вероятности](../score.py#L31-L43).

{table(["Метод", "SHA", "Средняя Δ", "Медиана Δ", "В/Н/П", "Δ ECE", "Δ Brier"], calibration())}

У 261 и 262 [пропускается внешняя поправка](../adapters.py#L297-L308). Сохраняются встроенные веса и сдвиг, скомпилированные в предиктор. На обычных задачах [две половины валидации меняются ролями](../../../src/boostpaths/strand_paths/model.py#L81-L125), на временных [работает одно направление](../adapters.py#L63-L101). Поэтому `uncalibrated` даёт сравнение полной процедуры 261/262 с первым профилем библиотек без внешней поправки. Вклад собственной калибровки Weave и Strand по этим двум режимам выделить нельзя. Эффект поправки для других профилей или иных способов калибровки также неизвестен.

**Разложение разницы Weave с библиотекой.** К Δ в `uncalibrated` прибавляются две разности между режимами. Первая равна Δ(fixed) − Δ(uncalibrated), вторая — Δ(budget) − Δ(fixed). Их сумма с исходной разностью даёт Δ(budget) до округления. Последний переход включает и выбор профиля, и бюджетные отказы. Поэтому его нельзя трактовать как чистый эффект дополнительного обучения.

{table(["Библиотека", "Δ без внешней", "До fixed", "От fixed до B", "Δ при B"], decompose())}

## Влияние крупных семейств и крупных ошибок

Размер измерен числом тестовых строк в [сводке фолдов](../../../results/consolidation/c01/D/folds.csv), каждый фолд учтён один раз. Пять самых больших семейств — {sizes}. Этот размер учитывает повторные строки одного объекта. Удаление этих семейств увеличивает по модулю средний разрыв Weave с каждой библиотекой и при B, и без внешней калибровки.

Крупные **разности ошибок** оказались в других семействах. Пара `musk` и `circor` выделяется в сравнении внешней поправки. В срезе «без четырёх» дополнительно исключены `gas` и `mice`. В срезе «без восьми» исключена целиком [панель исследования 263](../../external263/registry.json), включая также `parkinson`, `toronto_2024`, `icu` и `trans`. У этих задач разные механизмы формирования наблюдений. Ни один срез сам по себе не определяет, какая задача репрезентативнее.

**Внешняя поправка у библиотек, Δ = fixed − uncalibrated.** На `musk` поправка увеличила log loss LightGBM на {number(cal('lightgbm')['delta1'])[1:]}, на `circor` — на {number(cal('lightgbm')['delta2'])[1:]}. После исключения `musk` и `circor` у LightGBM среднее меняет знак, а у XGBoost становится близким к нулю.

{table(lib_head, influence)}

**Weave минус библиотека при одном и том же составе семейств.**

{table(lib_head, removed)}

**Проверка с индивидуальным удалением для каждой пары.** В столбце «Без двух» исключены семейства с двумя наибольшими |Δ|. Отдельно рассчитано усечённое среднее после удаления трёх наименьших и трёх наибольших Δ. При усечении остаётся 28 семейств. Оба расчёта начинаются с полной выборки, их исключения не суммируются.

{table(["Режим и библиотека", "Средняя Δ", "Медиана Δ", "В/Н/П", "Два по модулю", "Без двух", "Усечённая Δ"], outliers())}

Особенно заметно сокращение разрыва с CatBoost без внешней калибровки. При удалении `musk` и `mice` средняя Δ меняется с {number(pair(WEAVE, "catboost", "uncalibrated")["mean"])} до {number(weakest["mean"])}. При удалении уже пяти наибольших |Δ| в этой паре остаётся {number(pair(WEAVE, "catboost", "uncalibrated", "omit_abs5")["mean"])}. Эти числа получены на D после отбора и не измеряют ожидаемый выигрыш на новых данных.

## Что меняют отказы

Все отказы показанных процедур в этих режимах связаны с превышением бюджета. Первая Δ включает резерв, вторая оставляет только фолды, где у обоих методов стоит `ok`. Для второй Δ заново рассчитаны средние по сохранившимся фолдам, задачам и семействам. Состав меняется от строки к строке. Это условная диагностика со смещением отбора, она не заменяет полную Δ.

{table(["Режим и контроль", "Отказы 262/контроль", "Полная Δ", "Фолдов ok", "Семейств ok", "Δ на общих ok"], fallback())}

При B оба отказа CatBoost приходятся на `coupon`. Без всего этого семейства Δ меняется с {number(w_cat["mean"])} на {number(pair(WEAVE, "catboost", "budget", "omit_coupon")["mean"])}. При ¼B исключение отказов меняет направление сравнений с LightGBM и XGBoost. Для практического решения с жёстким лимитом существенна полная ошибка, включая резерв.

## Насколько устойчив порядок внутри BoostPaths

При B для каждой пары перебраны все 34 удаления одного семейства и 561 удаление двух. Диапазон приведён для удаления одного. «Смены» считают только переходы в строго противоположный знак. Эти пересекающиеся варианты не являются независимыми испытаниями.

{table(["Контроль", "Средняя Δ", "Медиана Δ", "В/Н/П", "Мин. без 1", "Макс. без 1", "Смены / 34", "Смены / 561"], deletions())}

- У Weave относительно Strand без `whisky` средняя Δ становится {number(pair(WEAVE, STRAND, "budget", "omit_whisky")["mean"])}. Во всех {w_s["omit1_within"]} одиночных и {w_s["omit2_within"]} двойных удалениях их абсолютная разность остаётся в пределах 0,0005. Данный допуск применяется [при выборе C](../statistics.py#L340-L365). Попадание в него само по себе не доказывает эквивалентность.
- У Weave относительно `bare262` исходная абсолютная разница превышает допуск всего на {number(abs(w_b["mean"]) - .0005)[1:]}. Без `parkinson` Δ равна {number(pair(WEAVE, BARE, "budget", "omit_parkinson")["mean"])}. В {w_b["omit1_within"]} из 34 одиночных удалений абсолютная разница укладывается в 0,0005. Выбор кандидата по изменённым выборкам здесь не проводился.
- При штатном бюджете результаты D поддерживают обе процедуры 261–262. Эти данные слабо различают Weave и Strand и не позволяют приписать всю разницу с библиотеками одному алгоритмическому компоненту.

## Воспроизведение

[Генератор](sensitivity.py) читает исключительно CSV из каталога D. Из [folds.csv](../../../results/consolidation/c01/D/folds.csv) восстановлены средние с проверкой против [families.csv](../../../results/consolidation/c01/D/families.csv). Внутри каждого режима дополнительно сверены средняя, медиана, числа исходов, охват и границы после удаления одного и двух семейств с [pairs.csv](../../../results/consolidation/c01/D/pairs.csv). Допуск для численной сверки — 10⁻¹².

В [sensitivity.csv](sensitivity.csv) {len(rows)} строк. Ключ — `left, left_mode, right, right_mode, check`. `removed` перечисляет полностью удалённые семейства. `both_ok` может удалять также часть фолдов. `omit_sizeK` и `omit_absK` удаляют K семейств по числу строк и по |Δ| соответственно. `trim10` удаляет по 3 с каждого края. В строках `full` приведены две наибольшие по модулю разности, а также экстремумы, числа смен знака и попаданий в допуск при всех удалениях одного и двух семейств. `delta_tail` измеряет разницу log loss на верхней по уверенности десятой доле каждого фолда, у каждого метода она своя.

Проверка из корня репозитория не требует библиотек машинного обучения.

~~~sh
python -X utf8 -BS research/consolidation/reviews/sensitivity.py --check
~~~

Та же команда без `--check` заново создаёт обе сводки.
"""


def build():
    args = load()
    rows = [r for p in contrasts() for r in compare(p, *args)]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(x, ".14g") if isinstance(x, float) else x
                         for k, x in r.items()})
    return {"csv": buf.getvalue(), "md": report(rows, args[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare generated files without writing")
    args = parser.parse_args()
    for ext, text in build().items():
        target = HERE / ("sensitivity." + ext)
        if args.check:
            if target.read_text(encoding="utf-8") != text:
                raise ValueError(f"Stale {target.name}")
        else:
            target.write_bytes(text.encode("utf-8"))
        print("Verified" if args.check else "Generated", target.name)


if __name__ == "__main__":
    main()
