# 235. Условный допуск в деревьях

[План](plan.md) · [Модель](../../src/boostpaths/conditional_paths/model.py) · [Точная вероятность](../../src/boostpaths/conditional_paths/exact.py) · [Условия применимости](theory.md) · [Граница достижимости](support.md)

## 1. Автономная проверка

Запускайте команды из корня проекта или распакованного архива исследования. Для проверки журналов и просмотра [интерактивного отчёта](../../results/235/Conditional.html) достаточно Python 3.13 со стандартной библиотекой и браузера. Сеть и исходные таблицы не нужны.

~~~powershell
python -BS research/conditional235/verify.py
~~~

[Проверяющий модуль](verify.py) сверяет контрольные суммы, [пересчёт по журналам](check.py), [дополнительную диагностику](support.py) и байты отчёта. Воспроизведение вычислений по архиву не устанавливает происхождение прогнозов, для их повторения нужен раздел 4.

## 2. Проверка сводок и синтетических предложений

Подготовьте среду и переменные PowerShell по разделу 2 [инструкции 229](../peel229/reproduce.md). Использован CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). Задайте `$env:NUMBA_NUM_THREADS = '1'` и `$env:PYTHONPATH = (Resolve-Path src).Path`. Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`.

~~~powershell
& $py -m research.conditional235.run
if ($LASTEXITCODE) { throw '235 tables' }
& $py -m research.conditional235.screens
if ($LASTEXITCODE) { throw '235 synthetic screens' }
$tests = (Get-ChildItem -Path 'tests/test_conditional_*235.py' -File).FullName
& $py -m pytest -q @tests
~~~

Первая команда восстанавливает четыре таблицы по [журналу](../../results/235/runs.jsonl). Вторая повторяет поиск и проверку одного кандидата в каждой из 160 синтетических фаз, сверяет первые решения с [опытом 234](../234.md) и байты новых решений с [архивом](../../results/235/screens.jsonl). Здесь не обучаются ансамбли заново. Тесты сверяют [точные хвосты](../../tests/test_conditional_exact235.py), [поведение модели](../../tests/test_conditional_model235.py) и [границы достижимости](../../tests/test_conditional_support235.py).

## 3. Пример

В численном примере порядок адресов 00, 01, 10, 11. Направление +1 означает большее число успехов на нечётной стороне. В реальной процедуре направление определяется на других строках до просмотра проверочных ответов.

~~~python
import numpy as np
from boostpaths.conditional_paths import ConditionalPathBoost
from boostpaths.conditional_paths.exact import conditional, conditional_mass

n = [4, 4, 4, 4]
z = [0, 4, 4, 0]
num, den, size = conditional_mass(n, z, 1)
assert (num, den, size) == (1, 1810, 5)
assert 200*num <= den
print(conditional(n, z, 1))

rng = np.random.default_rng(9988)
x = rng.integers(2, size=(1240, 14)).astype(float)
y = (x[:, [1, 8, 2]].sum(axis=1) % 2).astype(int)
m = ConditionalPathBoost(n_estimators=7, random_state=33)
m.fit(x[:1200], y[:1200], validation_indices=np.arange(960, 1200))
trace = m.collision_["full"]
print(trace["screen"]["fields"], trace["conditional"]["passed"], trace["selected"])
bias, phi = m.explain(x[1200:], reference=x[0])
np.testing.assert_allclose(bias + phi.sum(axis=1), m.decision_function(x[1200:]),
                           atol=1e-10, rtol=0.)
~~~

На примере предиктор восстановил три поля и использовал комбинацию в семи деревьях итогового четвёртого пути. Номера полей начинаются с нуля. `trace["conditional"]` содержит полную таблицу на проверочных строках, размер условного множества, округлённое значение хвоста и совместное решение. Числитель и знаменатель возвращает `conditional_mass`. Сумма вкладов с логитом опоры восстанавливает логит прогноза.

## 4. Повторное обучение

Требуется кэш всех 108 задач, использованных в [232](../contrast232/reproduce.md). Следуйте разделу 4 [инструкции 229](../peel229/reproduce.md). При работе в распакованном архиве предоставьте кэш в соответствующих относительных путях. Оставьте один поток на каждую численную библиотеку. Число процессов можно уменьшить.

~~~powershell
& $py -m research.conditional235.run --replay --workers 16
~~~

[Исполнитель](../joint115/run.py) сравнивает 216 заданий с архивом. В каждом задании четыре варианта подгонки с общими пятью траекториями. Веса и поправки к листьям пересчитываются отдельно. Запись `pure` сверяется с 232. Результаты трёх библиотек берутся из [опубликованной таблицы](../../results/232/tasks.csv) при её исходной точности. Часы в новых записях не сохраняются. Ожидается строка `Replicated 216 fits, excluding timings and memory`. В готовом архиве не используйте `--freeze`, `--build` и `--seal`.
