# Воспроизведение 127–142

[Основной отчёт](../../results/131/Benchmark.html) · [Рукопись](manuscript.md) · [Описание](method.md) · [Предыдущие серии](../joint115/reproduce.md)

## Сверка готового архива

В корне проекта без сети, обучения и внешних зависимостей. Использован Python 3.13.1. Скрипт проверяет [манифест](../../results/142/manifest.json), покрытие серий, первичные интервалы и решения, соответствие исходных и повторно обученных моделей, сопоставимость разрезов и опор. Для каждого из трёх разрезов последнее сравнение заново вычисляет компактность, пересечение троек и долю побед по журналам. Расчёт квантилей Стьюдента использует интегрирование из [проверки 115–126](../joint115/verify.py). Хеши позволяют обнаружить изменения. Они не удостоверяют дату или приоритет.

~~~powershell
python research/joint115/verify.py
python research/adaptive127/verify.py
~~~

## Среда и данные

Windows и Core i7-14700KF, фиксированные зависимости [regularization](../../env/regularization/uv.lock). Первая команда создаёт среду с помощью uv при доступном кэше или сети. Проверка сценариев отчёта требует Node.js. Для обучения нужны исходные данные в локальном кэше или доступ к [источникам 100](../holdout100/sources.md), [102](../large102/panel.py), [118](../holdout118/sources.md) и [131](../holdout131/sources.md). Сырые таблицы в пакет не включены. Хеши числовых массивов могут зависеть от оборудования и окружения.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
~~~

## Пример на househeat

Код рассчитан на `& $py` из корня проекта в указанной среде. На первом разрезе получилось 0,6181304732 и матрица вкладов 8 × 14. Группы объединяют столбцы индикаторов, отдельные индексы внутренней проверки сохраняют целостность одинаковых профилей.

~~~python
import numpy as np
from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.concentrated import ConcentratedTableBoost
from research.holdout131 import bench

task, seed = "househeat", 131011
meta, data, _ = bench.prepare(task, seed, True)
X, y, test, yt, tr, val, groups, _ = data
model = AdaptiveTableBoost(random_state=seed).fit(X, y, validation_indices=val)
print(bench.previous.metrics(model.decision_function(test), yt)["logloss"])
base, phi = model.explain(test[:8], reference=X[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(test[:8]), atol=1e-10, rtol=0)
print(phi.shape, model.weights_[2])
compact = ConcentratedTableBoost(random_state=seed)
splits = [bench.previous.split(X, y, s)[1] for s in compact.seeds()]
compact.fit(X, y, groups=groups, validation_splits=splits)
base, phi = compact.explain(test[:8], reference=X[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(axis=1), compact.decision_function(test[:8]), atol=1e-10, rtol=0)
print(compact.field_retention_.round(3))
~~~

Для новых данных создайте обучающую и внешнюю тестовую части заранее. Передавайте в обучение только конечную числовую матрицу и бинарные метки. Блоки индикаторов создавайте по словарю обучения. При связанных объектах явно задавайте допустимые внутренние разбиения. Для запросов используйте `predict_proba(X)[:, 1]`. Для фиксированного опорного логита используйте `explain(X, reference=..., groups=...)`. Номера полей идут подряд с нуля. Концентрированная модель использует группировку и при подгонке. Сохраните её, чтобы воспроизвести ту же игру в объяснениях.

## Сценарии

Для побайтовой проверки сводок по журналам после установки среды. Запуск без параметров в модулях обучения сравнивает результаты и подписи. Скрипт 140 дополнительно сопоставляется с 139, затем общий расчёт сводит все повторы в 142.

~~~powershell
$modules = @('adaptive127.run','blend128.run','tables129.run','regimes130.run',
             'holdout131.bench','audit132.run','transfer133.run','aggregation134.run',
             'scale135.run','factor136.run','match137.run','concentrate139.run',
             'repeat140.run','concentrate141.run','repeat142.run')
foreach ($module in $modules) {
    & $py -m "research.$module"
    if ($LASTEXITCODE -ne 0) { throw $module }
}
& $py -m research.holdout131.dashboard --check
& $py -m research.robust138.run --check
& $py -m research.concentrate139.comparison
& $py -m research.concentrate141.combined --check
& $py -m research.concentrate141.report --check
& $py -m pytest -q
~~~

Для переобучения по существующим протоколам каждому модулю из `$modules` передайте `--replay --workers 6`, кроме `regimes130.run`, где нужен только `--replay`. Для 135 использовались три процесса. При полном повторе сравниваются числовые поля и хеши за исключением времени и памяти. 138 и обе итоговые сводки не требуют обучения. Увеличение числа процессов увеличивает пиковую память. Полные проверки исходных таблиц в тестах включаются переменными `BOOSTPATHS_NNN_AUDIT=1` для NNN из 071, 072, 074, 078, 088, 092, 100, 102, 107, 118 и 131.

Для создания архива с нуля используйте отдельную копию проекта с сохранёнными результатами до 126, без файлов результатов 127–142. Порядок зависимостей следующий.

1. В модулях обучения выполняйте в отдельных процессах `--freeze`, затем `--build --workers 6` в порядке номеров. Для 130 используйте `--build` без числа процессов. Для 131 и 132 сначала зарегистрируйте оба протокола по порядку и только затем запускайте обучение 131 и далее 132. Внешняя регистрация не выполняется.
2. У 135 используйте `--build --workers 3`. Для 138 вместо двух фаз используйте `python -m research.robust138.run --build`.
3. После 132 запустите `python -m research.holdout131.dashboard --build`. После 140 выполните `python -m research.concentrate139.comparison --build`. После 142 выполните `python -m research.concentrate141.combined --build` и `python -m research.concentrate141.report --build`. Скрипты сверяют числа задач, разрезов, групп и сетки счётчиков.
4. Новый журнал содержит новые значения времени. Так как следующие протоколы включают хеши журналов, новый манифест будет отличаться. Для собственной копии после проверки расчётов можно выполнить `python research/adaptive127/verify.py --seal`. Команда не перезаписывает существующий манифест.

## Карта серии

| Что проверяется | Материалы |
|---|---|
| Многомерный разрез и перенос разности | [127](../127.md), [133](../133.md), [доказательство](../transfer133/theory.md) |
| Выбор конфигурации и дисперсия весов | [128](../128.md), [134](../134.md) |
| Знакомые данные | [129](../129.md), [130](../130.md), [135](../135.md) |
| Новые для выбора модели задачи | [131](../131.md), [132](../132.md) |
| Разделение эффектов и чувствительность | [136](../136.md), [137](../137.md), [138](../138.md) |
| Компактность и равные повторы | [139](../139.md), [140](../140.md), [141](../141.md), [142](../142.md) |
