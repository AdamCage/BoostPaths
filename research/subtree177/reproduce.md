# SubtreeBoost и MixedSubtreeBoost

[Рукопись](manuscript.md) · [Предшественники](related.md) · [Интерактивная проверка](../../results/182/Field.html) · [Исследовательские выводы](publication.md)

## Запуск модели

Из корня репозитория в PowerShell. Версии зависимостей зафиксированы в [uv.lock](../../env/regularization/uv.lock), испытания проведены с Python 3.13.1. Учебный пример работает автономно после установки зависимостей.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.subtree177.demo
~~~

Двоичная классификация. Все значения конечные. Кодирование пропусков и категорий определяйте на обучающей части. Для объяснений группируйте столбцы одного исходного поля общим целым номером. Номера должны составлять последовательность с нуля. Сопоставление передаётся и при проекции, и при объяснении.

~~~python
import numpy as np
from boostpaths.mixed_subtree import MixedSubtreeBoost
from boostpaths.subtree_trace import trace
from research.subtree177.demo import sample

x, y = sample(3200, 187)
z, _ = sample(100, 188)
groups = np.arange(x.shape[1])
m = MixedSubtreeBoost(schedule="half", random_state=17, n_estimators=64)
m.fit(x, y, groups=groups)
p = m.predict_proba(z)[:, 1]
base, phi = m.explain(z, reference=x[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(axis=1), m.decision_function(z), atol=1e-10)
bias, trees = trace(m, z[0])
assert np.isclose(bias + sum(t.contribution for t in trees), m.decision_function(z[:1])[0])
print(p[0], phi[0])
print(max(trees, key=lambda t: abs(t.contribution)))
~~~

Положительный вклад повышает логит второго класса в `m.classes_`, условно на заданной опоре. Общая константа модели и значение на опоре обычно различны. Для сравнения нескольких опор усредняйте их базовые значения и вклады. По умолчанию внутреннее разбиение случайное по классам. Для временных и повторных наблюдений передайте отложенные индексы через `validation_indices`. После выбора длины модель переобучает пути на всех переданных строках. Не включайте внешний тест в вызов `fit`.

Значение `schedule="adaptive"` по умолчанию соответствует 181–183, при `schedule="half"` используется поисковый вариант 185. Для полного бюджета сохраните стандартные 768 итераций. В примере ограничение 64 ускоряет знакомство с методом. Для предсказаний доступна упаковка `CompiledFork().capture(m)` из `boostpaths.compiled_fork`. Трассировка использует исходные таблицы до упаковки.

## Карта исследований

| Этап | Что проверяет | Основной артефакт |
|---|---|---|
| [177](../177.md) | Интегрирование по вложенным обрезкам | [Ядро](../../src/boostpaths/subtree_kernel.py) |
| [178](../178.md) | Перенос на 14 источников | [Результаты](../../results/178/tasks.csv) |
| [179](../179.md) | Веса траекторий и амплитуда полей | [Эффекты](../../results/179/effects.csv) |
| [180](../180.md) | Чётность со слабым предком, шум | [Популяционные потери](../../results/180/means.csv) |
| [181](../181.md) | Фиксация единственного основного варианта | [Хеши и параметры](../../results/181/protocol.json) |
| [182](../182.md) | Новые 25 источников | [Внешнее сравнение](../../results/182/Field.html) |
| [183](../183.md) | Три разреза 34 знакомых источников | [Сводка](../../results/183/means.csv) |
| [184](../184.md) | Независимые параметры листьев | [Сравнения](../../results/184/effects.csv) |
| [185](../185.md) | Единая мощность на 59 источниках | [Чувствительность](../../results/185/robustness.csv) |
| [186](../186.md) | Вес свидетельства и сила штрафа | [Факторы](../../results/186/robustness.csv) |
| [187](../187.md) | Многомерные условия и второй вариант разреза | [Контроли](../../results/187/effects.csv) |

## Автономная проверка без переобучения

Из корня проекта в Python 3.13 без пакетов и сети. Сверяются файлы манифеста, журналы, ключи пар, арифметика сводок и интервалы по источникам. Для 182 доступна и отдельная проверка. Валидация из журнала не восстанавливает несохранённые прогнозы.

~~~powershell
python -BS research/subtree177/verify.py
python -BS research/field182/check.py
python -BS research/field182/report.py
~~~

## Полный повтор

Для предыдущих данных понадобятся снимки [серии 143](../confirm143/reproduce.md) и [169](../fork165/reproduce.md). Подготовка кэша 169 осуществляется запуском `& $py -m research.suite169.run` без аргументов. Данные 182 описаны в [us.md](../field182/us.md), [world.md](../field182/world.md), [nature.md](../field182/nature.md). Снимки под `outputs` не входят в Git. Первое скачивание требует сети. Изменение содержимого внешнего API требует предоставить исходный снимок с зафиксированной контрольной суммой. Подмена хеша нарушит исходный протокол.

После установки окружения и переменных выше выполняйте из корня проекта. Для 177 и 178 исправлены только валидаторы импорта данных прошлых запусков, поэтому используйте именно модули `repair`. Флаги `--freeze` и `--build` не нужны для готового журнала.

~~~powershell
& $py -m research.lock181.run
if ($LASTEXITCODE) { throw '181' }
foreach ($module in 'subtree177.repair','medium178.repair','shrink179.run','branches180.run',
                    'field182.run','transfer183.run','leaf184.run','uniform185.run',
                    'power186.run','geometry187.run') {
    & $py -m "research.$module" --replay --workers 6
    if ($LASTEXITCODE) { throw $module }
}
& $py -m pytest -q tests/test_subtree177.py tests/test_integral177.py tests/test_leaf_mixture184.py tests/test_evidence186.py tests/test_trace187.py tests/test_field182_us.py tests/test_field182_world.py tests/test_field182_nature.py
~~~

Каждый повтор сравнивает содержимое журнала, исключая таймеры и память. Реализация зависит от версии пакетов и численных особенностей CPU. В 179 тренировочные данные используются повторно при расчёте четырёх вариантов выхода. В 180 повторяется генерация меток и расчёт точного риска при заданной карте. Протоколы и действия по их исправлению документированы в соответствующих исследованиях.
