# 236. Воспроизведение поиска с проверкой достижимости

[Модель](../../src/boostpaths/feasible_paths/model.py) · [Критерий](../../src/boostpaths/feasible_paths/score.py) · [Поиск](../../src/boostpaths/feasible_paths/search.py) · [Протокол](plan.md) · [Отчёт](../../results/236/Feasible.html)

## Автономная проверка

Работайте из корня проекта или распакованного архива исследования. Для следующей команды достаточно Python 3.13 со стандартной библиотекой. Она сверяет контрольные суммы, состав и связи записей, агрегированные частоты, решения, оценки критериев, четыре таблицы реальных данных, синтетическую сводку и HTML.

~~~powershell
python -BS research/feasible236/verify.py
~~~

[Проверка реальных задач](check.py) и [проверка синтетики](check_truth.py) опираются на два журнала. По ним нельзя восстановить все рассмотренные разрезы и прогнозы. Для сверки прогнозов по хешам требуется повтор с обучением.

## Сводки и тесты

В среде Windows использованы CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). Подготовьте среду и переменные PowerShell по разделу 2 [инструкции 229](../peel229/reproduce.md). Задайте `$env:NUMBA_NUM_THREADS = '1'` и `$env:PYTHONPATH = (Resolve-Path src).Path`. Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`.

~~~powershell
& $py -m research.feasible236.run
if ($LASTEXITCODE) { throw '236 real tables' }
& $py -m research.feasible236.truth
if ($LASTEXITCODE) { throw '236 synthetic table' }
$tests = (Get-ChildItem -Path 'tests/test_feasible_*236.py' -File).FullName
& $py -m pytest -q @tests
~~~

Первые две команды восстанавливают CSV из архивных записей без обучения. [Тесты критериев](../../tests/test_feasible_score236.py) проверяют достижимость прямым подсчётом, а двойственную задачу — прямой оптимизацией логитов. [Тесты поиска](../../tests/test_feasible_search236.py) включают пересчёт таблиц с нуля на каждом пороге, изоляцию меток, групповую аддитивность и совпадение прогнозов после компиляции.

## Пример

Пример использует другой закон с детерминированными метками и иное зерно. Это демонстрация API вне исследовательской серии.

~~~python
import numpy as np
from boostpaths.feasible_paths import FeasiblePathBoost
from boostpaths.fast_routes import CompiledAligned

rng = np.random.default_rng(945)
x = rng.normal(size=(4096, 128))
y = (np.sign(x[:, :4] - .45).prod(axis=1)>0).astype(int)
m = FeasiblePathBoost(n_estimators=12, random_state=2023)
m.fit(x, y, validation_indices=np.arange(3277, 4096))
s = m.collision_["full"]
print(s["screen"]["fields"], s["screen"]["anchor"], s["conditional"]["passed"])
print(s["wins"], s["after"])
z = rng.normal(size=(25, 128))
fast = CompiledAligned().capture(m)
np.testing.assert_array_equal(m.decision_function(z), fast.decision_function(z))
base, phi = fast.explain(z, reference=x[0])
np.testing.assert_allclose(base + phi.sum(axis=1), m.decision_function(z), atol=1e-10, rtol=0.)
~~~

Для этого примера вывод содержит поля 2, 3, 1, 0 с нумерацией от нуля. `anchor=7` означает старт с 70 % шкалы бинов. Поле `conditional.passed` в диагностике означает прохождение обоих тестов. `wins` содержит числа побед по глубинам начиная с корня. В данном случае условие выиграло 12 раз в корне, за ним во всех 12 случаях выбраны следующие пороги. Вклад каждого столбца относится к исходному входу и выбранной опоре.

## Обучение

Для [синтетики](truth.py) не нужны внешние файлы. Для [реальных задач](run.py) нужен кэш 108 источников согласно разделу 4 [инструкции 229](../peel229/reproduce.md). Запускайте команды по очереди либо в отдельных процессах с одним численным потоком. Можно уменьшить число процессов при ограничениях памяти.

~~~powershell
& $py -m research.feasible236.truth --replay --workers 6
if ($LASTEXITCODE) { throw '236 synthetic replay' }
& $py -m research.feasible236.run --replay --workers 14
if ($LASTEXITCODE) { throw '236 real replay' }
~~~

Повторяются 384 синтетические подгонки и 216 заданий на реальных данных с четырьмя вариантами на задание. На реальных данных пять траекторий общие до пересчёта весов и поправок к листьям. Контроль `conditional` сверяется с журналом 235. Архивные результаты `pure` и трёх библиотек переносятся из [таблицы 235](../../results/235/tasks.csv) с её опубликованной точностью. Исключено из сверки только время CPU синтетики. В таблице сохранены измерения первого запуска. Для готового архива не используйте `--freeze`, `--build` и `--seal`.
