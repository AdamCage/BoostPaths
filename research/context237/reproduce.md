# 237. Проверка и использование ContextPathBoost

[Модель](../../src/boostpaths/context_paths/model.py) · [План](plan.md) · [Расчёт показателей](run.py) · [Отчёт](../../results/237/Context.html) · [Вывод формул](theory.md)

## Проверка готового архива

В корне репозитория или распакованного архива исследования выполните команду с Python 3.13. Дополнительные пакеты не требуются.

~~~powershell
python -BS research/context237/verify.py
~~~

Проверяются контрольные суммы, протокол, совпадение пяти общих траекторий с контрольными записями, арифметические ограничения на дерево, 216 заданий, 1728 фаз, 972 строки по задачам, сводки и 180 сравнений. Для иллюстрации вычисляются все 2048 вкладов перебором коалиций по сохранённой функции. HTML пересобирается в памяти и сравнивается побайтово. По этим проверкам нельзя восстановить исходные предложения разрезов или заново получить прогнозы на тесте.

## Среда, таблицы и тесты

В Windows использованы CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). Настройка PowerShell описана в разделе 2 [инструкции 229](../peel229/reproduce.md). Задайте `$env:NUMBA_NUM_THREADS = '1'` и `$env:PYTHONPATH = (Resolve-Path src).Path`. Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`.

~~~powershell
& $py -m research.context237.run
if ($LASTEXITCODE) { throw '237 tables' }
& $py -m research.context237.demo
if ($LASTEXITCODE) { throw '237 illustration' }
$tests = (Get-ChildItem -Path 'tests/test_context_*237.py' -File).FullName
& $py -m pytest -q @tests
~~~

Первая команда восстанавливает четыре CSV из журнала без обучения. Вторая обучает один шаг на синтетической таблице и сверяет 256 прогнозов и 2048 вкладов с [примером](../../results/237/example.json). Иллюстрация к отчёту подготовлена отдельно после фиксации протокола. Подобран пример, в котором участвуют оба поля первого условия и видны разные наборы в ветвях. Она ничего не оценивает на новых данных.

Тесты охватывают [поиск разбиения](../../tests/test_context_gate237.py), [интегрирование](../../tests/test_context_integral237.py), [хранение ветвей](../../tests/test_context_pack237.py) и [итоговую модель](../../tests/test_context_model237.py). В частности, перебраны 32 767 бинарных разбиений заполненной сетки, 101 структура на маленьких поддеревьях и все коалиции шести групп в итоговых моделях.

## Пример на собственных числовых данных

Матрица должна быть конечной. Подготовку столбцов и заполнение пропусков обучайте на внутреннем обучении. Модель поддерживает два класса. Если несколько столбцов кодируют один исходный признак, задайте общую группу. Используйте номера от нуля без пропусков.

~~~python
import numpy as np
from boostpaths.context_paths import ContextPathBoost
from boostpaths.fast_routes import CompiledAligned

rng = np.random.default_rng(42)
x = rng.normal(size=(1024, 12))
s = (x[:, 0]*x[:, 1] > 0) + .3*x[:, 2] + .3*rng.normal(size=len(x))
y = (s > .5).astype(int)
z = rng.normal(size=(17, 12))
groups = np.arange(x.shape[1])
m = ContextPathBoost(n_estimators=12, random_state=0, mode="joint")
m.fit(x, y, groups=groups)
print(m.context_["full"])
fast = CompiledAligned().capture(m)
np.testing.assert_array_equal(m.decision_function(z), fast.decision_function(z))
base, phi = fast.explain(z, reference=x[5], groups=groups)
np.testing.assert_allclose(base+phi.sum(1), m.decision_function(z), atol=1e-10, rtol=0.)
~~~

`context_["inner"]` описывает обучение при выборе длины, `context_["full"]` — итоговую подгонку. У локальных вариантов `pair` считает выборы парного корня, `distinct` — шаги с разными множествами столбцов в продолжениях, `wide` — шаги с более чем шестью разными столбцами во всём дереве. Ожидаемые числа открытых парных корней и их продолжений в `root_pair` и `continued` могут быть дробными. У режима `global` поле `root_pair` имеет прежний смысл из 231 и относится к четырёхпотомковым переходам. В `rounds_` указано число шагов, у `joint`, `axis` и `shared` неконстантный шаг первого пути хранится двумя таблицами. Для инженерного сравнения размеров считайте таблицы, узлы и значения листьев отдельно.

## Полное повторение реальной серии

Для повторения требуется кэш 108 источников по разделу 4 [инструкции 229](../peel229/reproduce.md). Сырые данные не входят в ZIP.

~~~powershell
& $py -m research.context237.run --replay --workers 16
~~~

Можно уменьшить число процессов при ограничениях памяти. В каждом задании пять общих траекторий обучаются один раз. Первая обучается в четырёх вариантах, заново рассчитываются веса и поправки к листьям. Сверяются записи с хешами прогнозов и вкладов. Контроли `pure`, `multi` и три библиотеки читаются из [таблицы 236](../../results/236/tasks.csv). В готовом архиве не используйте `--freeze`, `--build`, `--write` и `--seal`.
