# Воспроизведение ForkTableBoost и исследований 165–176

[Английская рукопись](manuscript.md) · [Литература и ограничения новизны](related.md) · [Интерактивное дерево](../../results/171/Fork.html) · [Указатель публикаций](publication.md)

## Пример на собственном числовом массиве

Из корня проекта в окружении `env/regularization`. Двоичная классификация. Все значения должны быть конечными числами. Категории и пропуски обрабатывает вызывающий код. Группу для каждого числового столбца указывают целым числом от нуля без пропусков. Столбцы одной группы при замене меняются одновременно. Положительные вклады повышают логарифм шансов класса `model.classes_[1]`.

~~~python
import numpy as np
from boostpaths.ladder_fork import LadderForkBoost
from boostpaths.compiled_fork import CompiledFork

rng = np.random.default_rng(42)
X = rng.standard_normal((2400, 6))
y = (X[:, 0] * X[:, 1] + 0.4 * X[:, 2] + rng.normal(size=len(X)) * 0.2 > 0).astype(int)
groups = np.array([0, 1, 2, 2, 3, 4])
model = LadderForkBoost(n_estimators=48, random_state=42)
model.fit(X[:2200], y[:2200], validation_indices=np.arange(1800, 2200))
test = X[2200:]
logit = model.decision_function(test)
probability = model.predict_proba(test)[:, 1]
bias, phi = model.explain(test, reference=X[0], groups=groups)
np.testing.assert_allclose(bias + phi.sum(axis=1), logit, rtol=0, atol=1e-10)
packed = CompiledFork().capture(model)
np.testing.assert_array_equal(packed.decision_function(test), logit)
print(phi.shape, model.rounds_, model.weights_)
~~~

Это сокращённый пример с 48 итерациями. В [173](../173.md) используется стандартное значение 768. Модель переобучается на всех переданных строках после выбора длительности на валидации. Не передавайте тест в `fit`. Опора по умолчанию — средняя строка обучения. Для категориальных столбцов лучше взять реальную строку или усреднить результаты по нескольким опорам. Снимок `CompiledFork` создаётся после обучения и не меняется вместе с исходной моделью. Разовые объяснения малого пакета быстрее выполнять без упаковки. Варианты для исследований доступны в `boostpaths.fork_table`, `boostpaths.calibrated_fork` и `boostpaths.anchored_fork`.

## Что проверяет архив

Из корня проекта без установки научных библиотек выполняется сверка контрольных сумм, протоколов, разрезов, частот, оценок и интервалов по журналам. Скрипту нужен Python 3.13 и файлы проекта. Проверка не требует сети. Контрольные суммы выявляют изменения после сборки и не являются доказательством времени регистрации. Пересчёт по журналам не подменяет повторное обучение.

~~~powershell
python -BS research/fork165/verify.py
python -BS research/duo157/verify.py
python -BS research/confirm143/verify.py
~~~

| Серия | Предмет | Код | Основная таблица |
|---|---|---|---|
| [165](../165.md) | Выбор условий по родителям | [run](run.py) | [средние](../../results/165/means.csv) |
| [166](../166.md) | Упаковка Duo | [run](../compiled166/run.py) | [время](../../results/166/timing.csv) |
| [167](../167.md) | Факторная проверка геометрии и выбора по ветвям | [run](../routes167/run.py) | [условия](../../results/167/routes.csv) |
| [168](../168.md) | Согласование и амплитуда вкладов | [run](../consensus168/run.py) | [выбор](../../results/168/means.csv) |
| [169](../169.md) | 14 новых прикладных задач и 5 симуляций | [run](../suite169/run.py) | [эффекты](../../results/169/effects.csv) |
| [170](../170.md) | Упаковка Fork | [run](../compiled170/run.py) | [время](../../results/170/timing.csv) |
| [171](../171.md) | Свободный корень и предел риска | [run](../depth171/run.py) | [покрытие](../../results/171/coverage.csv) |
| [172](../172.md) | Удлинение до 768 шагов | [run](../horizon172/run.py) | [средние](../../results/172/means.csv) |
| [173](../173.md) | LadderForkBoost | [run](../ladder173/run.py) | [сильные контроли](../../results/173/paired.csv) |
| [174](../174.md) | Фиксированные параметры CatBoost | [run](../cat174/run.py) | [эффекты](../../results/174/effects.csv) |
| [175](../175.md) | Чувствительность к данным и семени | [run](../anchor175/run.py) | [средние](../../results/175/means.csv) |
| [176](../176.md) | Перенос на 34 прежние задачи | [run](../transfer176/run.py) | [средние](../../results/176/means.csv) |

## Повторное обучение

Окружение фиксировано в [uv.lock](../../env/regularization/uv.lock). Здесь Python 3.13.1. Источники и кэширование [161](../duo157/reproduce.md), [143](../confirm143/reproduce.md), [OpenML 169](../suite169/standard.md) и [других источников 169](../suite169/extra.md). На машине расчёта исходники сохранены под `outputs`. Папки с исходными таблицами не включены в Git. Отдельно важны `outputs/suite169/extra/v1/planets.csv`, `seismic.csv` и `crossings.csv`. Публичные API изменяются, при несовпадении хешей нужен соответствующий локальный снимок. Файлы тренировок и вычисления вкладов могут зависеть от процессора и сборки пакетов.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.external161.run
if ($LASTEXITCODE) { throw 'external161' }
foreach ($study in 'fork165','compiled166','routes167','consensus168','suite169','compiled170','depth171','horizon172','ladder173','cat174','anchor175','transfer176') {
    & $py -m "research.$study.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $study }
}
& $py -m research.depth171.demo --check --js
& $py -BS research/ladder173/sensitivity.py
~~~

Запуск 161 восстанавливает промежуточные массивы для 166 и 170. Повтор 169 также собирает массивы для 172–175. Команда с `--js` проверяет расчёты страницы в Node.js. При отсутствии Node.js можно выполнить только `--check`. Файлы 165–176 уже содержат планы и журналы. В режиме повтора все нетехнические поля журналов и сводки должны совпасть. Из сравнения исключаются время и пиковое потребление памяти. Для изучения чистой сборки в отдельной копии нужны `--freeze` перед `--build`. Изменение протоколов и времён в журналах при чистой сборке потребует формирования новых последующих протоколов.

## Тесты

~~~powershell
& $py -m pytest -q tests/test_fork165.py tests/test_compiled166.py tests/test_consensus168.py tests/test_suite169_standard.py tests/test_suite169_extra.py tests/test_compiled170.py tests/test_depth171.py tests/test_ladder173.py tests/test_anchor175.py
~~~

Для полного проекта у модифицированных сборок LightGBM разные ABI. Порядок запуска отдельных групп описан в [руководстве 157–164](../duo157/reproduce.md). Для новых таблиц достаточно библиотек из указанного окружения. Восстановление логита само по себе не проверяет значения Шепли. В тестах дополнительно проверены коалиции полным перебором, включая объединённые группы и пересечение полей между ветвями.
