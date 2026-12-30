# Запуск RouteEvidenceBoost и AlignedRouteBoost

[Рукопись](manuscript.md) · [Интерактивная проверка механизмов](../../results/199/Thresholds.html) · [Внешняя панель](../../results/194/Wide.html) · [83 известные задачи](../200.md) · [Научные выводы](publication.md)

## Пример на CPU

Из корня репозитория в PowerShell. Версии пакетов фиксирует [uv.lock](../../env/regularization/uv.lock). Эксперименты проведены в Python 3.13.1. После установки пакетов оба примера работают без сети.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.ratio188.demo
& $py -m research.align198.demo
~~~

Второй пример показывает влияние четырёх столбцов в первом разрезе и локальное продолжение пути. В подгонке 199011 для первой тестовой строки вероятность 0,543795 и логит 0,175629. Сначала выделены столбцы 1, 6, 5 и 14, затем в этой ветви дерево обращается к столбцу 4. Здесь нумерация с нуля. Столбец 4 отсутствует в истинном законе. Это пример различия между описанием выученного пути и восстановлением механизма.

### Применение в Python

~~~python
import numpy as np
from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.route_rules import regions
from boostpaths.subtree_trace import trace
from research.vary199.run import sample

(x, y, test, yt, tr, val, groups), _, _ = sample("varying", 199011)
m = AlignedRouteBoost(n_estimators=128, random_state=199011)
m.fit(x, y, groups=groups, validation_indices=val)
z = test[:5]
p = m.predict_proba(z)[:, 1]
base, phi = m.explain(z, reference=x[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(axis=1), m.decision_function(z), atol=1e-10)
bias, trees = trace(m, z[0])
chosen = max((t for t in trees if t.continues), key=lambda t: abs(t.contribution))
for step in chosen.decisions:
    boxes = regions(m, chosen.path, chosen.tree, step.depth, step.parent)
    box, = [b for b in boxes if b.contains(z[0])]
    assert box.branch == step.branch
    print(step.family, box.describe(), box.branch)
~~~

Условия задаются на входных числовых значениях после подготовки таблицы. В одном узле несколько областей могут вести в одну ветвь. Перечислить их можно с помощью [regions](../../src/boostpaths/route_rules.py). Нижний конец открыт, верхний включён. Точный логит восстанавливается как из суммы весовых вкладов деревьев с начальным сдвигом, так и из суммы вкладов полей с логитом опоры. Это разные разложения. Опора должна иметь смысл для задачи. В классификаторе два класса, положительным считается `classes_[1]`. Входы конечны. Неизвестные значения и словари категорий обрабатывайте по обучающей части, без доступа к тестовым меткам. Для нескольких столбцов одного поля используйте одинаковый целочисленный идентификатор при `fit` и `explain`. Множество идентификаторов должно идти с нуля без пропусков.

`alignment="off"` воспроизводит `estimator("shared")` из [193](../../src/boostpaths/route_profiles.py). У `coarse` фиксированные исходные положения границы. В `refine` активны проходы уточнения. При изменении сетки экспорт в старый `CompiledFork` недоступен. Прямые методы прогноза, объяснение, трассировка и сохранение Python-модели работают с сетками каждого дерева. Дерево видит до пяти столбцов. В одной траектории общий выбор преобразования на уровень сочетается с картами ветвления отдельных родителей. Для полностью разных геометрий внутри одного уровня см. [110](../110.md).

## Карта исследований

| Опыт | Вопрос | Материал |
|---|---|---|
| [188](../188.md) | Повторное использование ответов | [2048 парных испытаний](../../results/188/means.csv) |
| [189](../189.md) | Перенос весов на полную подгонку | [Интервалы](../../results/189/effects.csv) |
| [190](../190.md) | Поиск пар, троек и четвёрок | [Совпадение с известной опорой сигнала](../../results/190/means.csv) |
| [191](../191.md) | Перенос ранжирования | [Сравнения](../../results/191/effects.csv) |
| [192](../192.md) | Два профиля | [Отбор](../../results/192/selection.csv) |
| [193](../193.md) | Фиксация до оценки | [Протокол](../../results/193/protocol.json) |
| [194](../194.md) | Новые источники | [Отчёт](../../results/194/Wide.html) |
| [195](../195.md) | Масштаб | [Время и память](../../results/195/means.csv) |
| [196](../196.md) | Нативные категории | [Контроль](../../results/196/paired.csv) |
| [197](../197.md) | Истинные значения Шепли | [Пять законов](../../results/197/means.csv) |
| [198](../198.md) | Грубый поиск и уточнение | [Контроли](../../results/198/effects.csv) |
| [199](../199.md) | Новые пороги | [Отчёт](../../results/199/Thresholds.html) |
| [200](../200.md) | Перенос уточнения | [Влияние источников](../../results/200/influence.csv) |

## Автономная проверка журналов

Python 3.13 из корня проекта без внешних пакетов и сети. Сверяются манифест, хеши входных файлов, регистрация, полнота пар, арифметика сводок и интервалы. Два последних скрипта пересобирают в памяти автономные отчёты и сверяют их содержимое. Аудит журналов не заменяет обучение на исходных данных.

~~~powershell
python -BS research/subtree177/verify.py
python -BS research/ratio188/verify.py
python -BS research/wide194/report.py
python -BS research/align198/report.py
~~~

## Повторное обучение

Для известных задач нужны [снимки предыдущих серий](../subtree177/reproduce.md) и данные [151](../million151/plan.md). Внешние источники 194 описаны в [america](../wide194/america.md), [globaldata](../wide194/globaldata.md) и [science](../wide194/science.md). Исходные файлы в `outputs` не входят в Git. Первое скачивание требует сети. Обновляемые API могут вернуть другие данные. Для буквального повтора тогда нужны исходные снимки с зарегистрированными хешами. Команда для 194 подготавливает рабочие файлы до обучения 196 и 200. Готовые журналы не требуют `--build` или `--freeze`.

~~~powershell
& $py -m research.lock193.run
if ($LASTEXITCODE) { throw '193' }
foreach ($module in 'ratio188','transfer189','route190','screen191','hedge192',
                    'wide194','million195','native196','truth197','align198','vary199','real200') {
    & $py -m "research.$module.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $module }
}
& $py -BS research/native196/compare.py
& $py -m pytest -q tests/test_ratio188.py tests/test_bit_screen190.py tests/test_route192.py tests/test_wide194_america.py tests/test_wide194_science.py tests/test_wide194_globaldata.py tests/test_native196.py tests/test_truth197.py tests/test_alignment198.py tests/test_aligned_model198.py tests/test_rules200.py
~~~

Для каждого повторного обучения сравнивается журнал без измерений времени и пика памяти. Условия параллелизма и особенности численных библиотек влияют на перенос между машинами. Общий предел шагов задаёт бюджет по длине пути, CPU различается. В отчётах время — процессорные секунды, измеренные в исходных запусках.
