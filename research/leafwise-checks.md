# Численные проверки к научной рецензии

[Постановка и выводы](leafwise-agenda.md) · [Рецензия на опыты 001–020](peer-review-001-020.md)

Три независимых фрагмента Python. Каждый можно выполнить из корня проекта в окружении [env/transfer](../env/transfer/pyproject.toml). При проверке использованы CPython 3.13.1 и LightGBM 4.7.0 на CPU. Фрагменты работают в памяти, не меняют архив экспериментов и не подбирают параметры на тесте. Это дополнительные проверки после просмотра результатов.

## 1. Восстановление контрольной кривизны в 010

В [диагностике](../src/boostpaths/intervention.py) кривизна и энергия рассчитаны на тестовых входах. В 010 исходный логит равен нулю. Поэтому среднее квадрата итогового логита из [архивов](../results/010/panels) можно объединить со средней энергией из [таблицы](../results/010/metrics.csv). Каждая строка вывода содержит Train Log Loss, Test Log Loss, их разрыв (тест минус обучение), кривизну, её перестановочное ожидание и разность последних двух величин. Первые шесть строк дают средние по семи источникам с равными весами. Оставшиеся семь дают разности между штрафом C и исходным алгоритмом по источникам.

```python
import csv, json
from pathlib import Path
import numpy as np
from collections import defaultdict

root = Path("results/010")
methods = json.loads(Path("experiments/010.json").read_text())["methods"]
x = defaultdict(lambda: defaultdict(list))
with (root / "metrics.csv").open() as f:
    for r in csv.DictReader(f):
        if float(r["noise"]) or not r["C"]:
            continue
        name, j = r["dataset"], methods.index(r["method"])
        with np.load(root / "panels" / f"{name}-{r['replicate']}-0.npz") as p:
            z = p["predictions"][j, 0]
        c = float(r["C"])
        c_random = 2 * (float(r["energy"]) - np.mean(z**2) / int(r["rounds"]))
        train, test = float(r["train_loss"]), float(r["log_loss"])
        x[r["method"]][name].append([train, test, test-train, c, c_random, c-c_random])
for method, groups in x.items():
    assert len(groups) == 7 and sum(map(len, groups.values())) == 80
    print(method, np.mean([np.mean(rows, 0) for rows in groups.values()], 0).round(6))

base = x["standard"]
penalty = x["curvature"]
for name in sorted(base):
    delta = np.array(penalty[name]) - np.array(base[name])
    print(name, delta.mean(0).round(6))
    assert delta.mean(0)[1] > 0 and delta.mean(0)[5] < 0
```

| Источник | Изменение тестового Log Loss | Изменение кривизны за вычетом перестановочного ожидания |
|---|---:|---:|
| bank | +0,002336 | −0,060778 |
| banknote | +0,002533 | −0,495119 |
| credit | +0,007082 | −0,095138 |
| german | +0,002435 | −0,003663 |
| interaction | +0,004638 | −0,059825 |
| linear | +0,009432 | −0,113950 |
| wine | +0,010948 | −0,077460 |

Направление разности совпало во всех источниках, величина сильно зависит от таблицы. Вклад banknote в среднее снижение особенно велик. Группы и порядок повторов в файле 010 заданы общей процедурой [сбора результатов](../src/boostpaths/trial_metrics.py). Здесь сравниваются средние по каждому источнику.

## 2. Сверка шага C с LightGBM 4.7.0

В каждой из шести моделей 12 раундов. Для двух скоростей обучения проверяются нулевой штраф, сжатие к нулю и притяжение к последней фактической поправке. Суммы градиентов, кривизны Log Loss и предыдущих шагов восстановлены обходом дерева на исходных строках. Выполнена отдельная проверка режима нулевого штрафа по встроенной бинарной функции потерь.

```python
import lightgbm as lgb
import numpy as np
from scipy.special import expit

rng = np.random.default_rng(2160)
X = rng.normal(size=(512, 6))
y = rng.binomial(1, expit(X[:, 0] + X[:, 1] * X[:, 2]))
errors, gains, parity = [], [], []

def check(eta, lam, use_history):
    prev = None
    def objective(z, train):
        nonlocal prev
        p = expit(z)
        k = 0. if prev is None else lam
        d = np.zeros_like(z) if prev is None or not use_history else z - prev
        prev = z.copy()
        return p - train.get_label() - k*d, p*(1-p) + eta*k

    alpha, gamma = .15, 2.
    params = dict(num_leaves=7, min_data_in_leaf=5, learning_rate=eta,
                  lambda_l1=alpha, lambda_l2=gamma, max_bin=31, verbosity=-1,
                  num_threads=1, force_col_wise=True, boost_from_average=False)
    def fit(obj):
        return lgb.train(dict(params, objective=obj), lgb.Dataset(X, y), 12)
    model = fit(objective)
    def raw(b):
        return b.predict(X, raw_score=True, num_threads=1)
    if lam == 0:
        parity.append(np.max(abs(raw(model)-raw(fit("binary")))))
    z, d = np.zeros(len(y)), np.zeros(len(y))
    trees = model.dump_model()["tree_info"]
    assert len(trees) == 12
    for t, tree in enumerate(trees):
        k, p, step = lam if t else 0., expit(z), np.empty_like(z)
        def walk(node, idx):
            g = (p[idx] - y[idx]).sum()
            h = (p[idx]*(1-p[idx])).sum()
            u = d[idx].sum() if use_history else 0.
            a = (h + gamma)/eta + k*len(idx)
            q = -g + k*u
            v = np.sign(q)*max(abs(q)-alpha, 0.)/a
            improvement = .5*a*v*v
            if "leaf_value" in node:
                errors.append(abs(v-node["leaf_value"]))
                step[idx] = node["leaf_value"]
            else:
                left = X[idx, node["split_feature"]] <= node["threshold"]
                gain = (walk(node["left_child"], idx[left])
                        + walk(node["right_child"], idx[~left]) - improvement)
                gains.append(abs(2*gain/eta-node["split_gain"]))
            return improvement
        walk(tree["tree_structure"], np.arange(len(y)))
        z += step
        d = step
    assert np.allclose(z, raw(model), atol=1e-10, rtol=0)

for rate in (.07, .2):
    for strength, history in ((0., False), (.5, False), (.5, True)):
        check(rate, strength, history)
print(lgb.__version__, len(errors), len(gains), max(errors), max(gains), max(parity))
assert max(errors) < 1e-6 and max(gains) < 1e-4 and max(parity) < 1e-6
```

Получены **504 листа и 432 принятых разбиения**. Максимальные абсолютные расхождения составили 8,80 × 10⁻⁹ для значений листьев и 5,02 × 10⁻⁵ для выгоды разбиений в единицах LightGBM. При нулевом штрафе максимальная разница итоговых логитов со встроенной бинарной моделью равна нулю. Допуски проверяют выгруженные числа на этой задаче.

Проверка охватывает принятые разбиения. Для проверки оптимальности выбора среди всех конкурентов нужен отдельный перебор по тем же бинам и правилам допустимости. В примере нет пропусков, категориальных столбцов, повторного запуска с сохранённой модели, DART, весов наблюдений, подвыборки или ранней остановки. Новый вызов обучения получает собственное состояние. Для перекрёстной проверки нельзя разделять историю между фолдами.

## 3. Алгебра порядка и штрафа за разбиение

Первая проверка перебирает все 720 перестановок шести вкладов. Вторая использует 5 000 случайных пар дочерних узлов. Здесь `d` содержит средние прошлые поправки по детям. Достаточно средних, поскольку квадраты прошлых поправок в разности стоимости сокращаются при единичных весах. Проверяются специальные условия из [вывода](leafwise-agenda.md) с одинаковой второй производной для каждой строки и нулевыми L1, L2.

```python
from itertools import permutations
import numpy as np

v = np.array([-.31, .12, 0., .05, -.13, .52])
c = np.mean([np.sum(np.diff(order)**2) for order in permutations(v)])
assert abs(c-2*(v@v-v.sum()**2/len(v))) < 1e-12

rng = np.random.default_rng(2160)
eta, lam = .1, .5
worst = 0.
for _ in range(5000):
    n = rng.integers(1, 200, size=2)
    h = rng.uniform(.03, .25)
    g = rng.normal(size=2) * np.sqrt(n)
    d = rng.normal(size=2)
    step = -eta*g/(h*n)
    parent = -eta*g.sum()/(h*n.sum())
    gain = (h/(2*eta)) * np.sum(n*(step-parent)**2)
    energy = np.sum(n*(step**2-parent**2))
    change = np.sum(n*((step-d)**2-(parent-d)**2))
    k = np.prod(n)/n.sum()
    contrast = (k*((step[0]-step[1])**2
                   - 2*(step[0]-step[1])*(d[0]-d[1])))
    worst = max(worst, abs(change-contrast), abs(energy-2*eta*gain/h))
    adjusted = gain-lam/2*max(change, 0.)
    assert adjusted <= gain
print(len(list(permutations(v))), worst)
assert worst < 1e-10

# Разбиения по a и b в численном примере.
a = np.repeat([1, 1, -1, -1], 10)
b = np.repeat([1, -1, 1, -1], 10)
y = np.concatenate([np.arange(10) < m for m in (7, 6, 5, 2)])
d = -.08*a + .025*b
rows = []
for feature in (a, b):
    v = np.where(feature > 0, eta*(y[feature > 0].mean()-.5)/.25,
                 eta*(y[feature < 0].mean()-.5)/.25)
    B = -np.sum((.5-y)*v + .25*v*v/(2*eta))
    delta = np.sum((v-d)**2-d**2)
    rows.append([B, delta, B-lam/2*max(0., delta)])
assert np.allclose(rows, [[.18, .528, .048], [.08, -.016, .08]])
```

Максимальная абсолютная ошибка в двух тождествах для пар узлов составила 4,55 × 10⁻¹³. Это тест формул. Обучение предлагаемым критерием разбиений и сравнение обобщающей способности пока не проводились.
