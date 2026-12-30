# Как проверить серии 115–126

[Обзор исследования](manuscript.md) · [Алгоритм](method.md) · [Литература](related.md) · [Предыдущие серии](../geometry110/reproduce.md) · [Деревья](../../results/115/PredicateSearch.html) · [Реальные данные](../../results/118/Benchmark.html)

## Архив без сети и обучения

Из корня проекта в PowerShell. Достаточно стандартной библиотеки Python 3.13. Последняя команда сверяет [манифест](../../results/126/manifest.json), покрытие серий, связи между повторными подгонками, средние по задачам, знаки разностей, парные интервалы, границы ухудшения, размеры подвыборок и критерии выбора пар. Квантили Стьюдента вычисляются отдельно от SciPy через интеграл степени косинуса. Предыдущие четыре команды проверяют исторические архивы.

~~~powershell
python research/time073/verify.py
python research/fast076/verify.py
python research/compact085/verify.py
python research/geometry110/verify.py
python research/joint115/verify.py
~~~

Контрольные суммы связывают артефакты и позволяют обнаружить изменения. Они не удостоверяют приоритет и дату. Для Python, Markdown, HTML и распакованного JSONL перед общей сверкой переводы строк приводятся к LF. Остальные файлы проверяются побайтно. Интерактивные отчёты открываются локально без отправки данных.

## Окружение

Использованы Windows, Core i7-14700KF, Python 3.13.1 и [окружение с фиксированными версиями](../../env/regularization/uv.lock). Первая команда создаёт его с использованием кэша uv или сети. Для контрольных расчётов JavaScript используется Node.js. Для повторного обучения на внешних таблицах нужны исходные данные в локальном кэше или доступ к источникам [100](../holdout100/sources.md), [102](../large102/sources.md) и [118](../holdout118/sources.md). Сырые таблицы в архив не входят. При переносе между аппаратными платформами побитовое совпадение не гарантируется.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
~~~

## Запуск модели

Синтетический пример без загрузки данных. На указанном семени ожидаемая потеря 0,454739. Для вычисления риска используем известные вероятности. Проверяем восстановление логита из вкладов первых восьми строк.

~~~python
import numpy as np
from research.joint115.run import design, estimator

X, y, test, probability, cols = design(100, 115011, 0.08)
model = estimator("joint", 115011).fit(X, y)
f = model.decision_function(test)
print(np.mean(np.logaddexp(0., f) - probability*f))
print(model.proposals_)
base, phi = model.explain(test[:8], reference=test[-1])
np.testing.assert_allclose(base + phi.sum(axis=1), f[:8], atol=1e-10, rtol=0.)
~~~

Для одной задачи из 118 продолжите в том же окружении. Возвращаемые вклады относятся к логиту класса `classes_[1]`. Для индикаторов категорий используйте группировку по исходным полям. Обе приведённые подгонки воспроизводят хеши всех тестовых логитов из журналов.

~~~python
from boostpaths.paired import PairedTableBoost
from research.holdout118.panel import load_design
from research.validation078.bench import split

seed = 118011
d = load_design("solder", seed)
_, val = split(d.x, d.y, seed)
m = PairedTableBoost(random_state=seed).fit(d.x, d.y, validation_indices=val)
proba = m.predict_proba(d.test)[:, 1]
base, phi = m.explain(d.test[:8], reference=d.x[0], groups=d.groups)
np.testing.assert_allclose(base + phi.sum(1), m.decision_function(d.test[:8]),
                           atol=1e-10, rtol=0.)
~~~

Оба класса принимают конечную числовую матрицу и метки двух классов. Шестипутевая модель без явных индексов выделит проверку сама. Если нужно держать объекты или времена вместе, передайте соответствующие индексы. У [SplitAveragedBoost](../../src/boostpaths/averaged.py) аргумент `validation_splits` принимает один набор индексов для каждой подгонки. [RacingTableBoost](../../src/boostpaths/racing.py) допускает локальную поправку. При её активации готовая модель содержит обучающие координаты и производные от меток, с ней следует обращаться как с обучающими данными.

## Пересчёт и повторение

Все модули без ключей пересчитывают таблицы по имеющимся журналам, за исключением 125, где повторяется сам аналитический расчёт. Проверка 115/116 в HTML также восстанавливает девять моделей и сравнивает вычисления в Python и JavaScript. Команды не перезаписывают запечатанные результаты.

~~~powershell
$modules = @(
    'joint115.run','six116.run','paired117.run','holdout118.bench',
    'audit119.run','certify120.run','race121.run','comparison122.run',
    'average123.run','matched124.run','coverage125.run','backfit126.run'
)
foreach ($module in $modules) {
    & $py -m "research.$module"
    if ($LASTEXITCODE -ne 0) { throw $module }
}
& $py -m research.joint115.report --check
& $py -m research.holdout118.dashboard --check
~~~

Полное повторение использует текущие архивы для сверки. Запускайте по одной серии. Расход времени зависит от доступной памяти и числа ядер. Подбор, прогноз и объяснения остаются однопоточными внутри подгонки. Число рабочих процессов можно уменьшить.

~~~powershell
foreach ($module in $modules) {
    if ($module -eq 'coverage125.run') {
        & $py -m "research.$module" --replay
    } else {
        $workers = if ($module -eq 'race121.run') { 6 } else { 12 }
        & $py -m "research.$module" --replay --workers $workers
    }
    if ($LASTEXITCODE -ne 0) { throw $module }
}
~~~

Для создания отдельного исследования в чистой копии используют `--freeze` до обучения и `--build` после фиксации плана. В 118 и 119 порядок особый. Сначала фиксируют протокол 118, сразу после этого 119, и только потом обучают 118 и 119 именно в таком порядке. Для воспроизведения существующего исследования предпочтителен `--replay`. Повторная сборка с другими измерениями времени меняет хеши зависимых архивов. История исправления аналитической проверки 120 описана [отдельно](../certify120/amendment.md).

| Опыт | Предмет проверки |
|---|---|
| [115](../115.md) | Когда пара условий преодолевает границу риска |
| [116](../116.md) | Где разместить новый путь и как сглаживать листья |
| [117](../117.md) | Вклад третьей траектории на знакомых данных |
| [118](../118.md) | Проверка качества на 24 новых задачах |
| [119](../119.md) | Групповые вклады, маскирование и устойчивость |
| [120](../120.md) | Условная вероятность правильной номинации |
| [121](../121.md) | Ранний отбор и локальная поправка на крупных таблицах |
| [122](../122.md) | Ретроспективное исключение многомерных условий и совместного поиска |
| [123](../123.md) | Усреднение четырёх независимых подгонок |
| [124](../124.md) | Сравнение при одинаковом числе повторов у библиотек |
| [125](../125.md) | Вероятность предложить обе нужные четвёрки |
| [126](../126.md) | Покоординатный и совместный поиск при одном и том же словаре |
