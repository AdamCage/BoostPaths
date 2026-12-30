# 240. Проверка и использование

[Результаты](../240.md) · [Протокол до подгонок](plan.md) · [Модель](../../src/boostpaths/cube_paths/model.py) · [Графовое сглаживание](theory.md) · [Распределение опор](references.md)

## Аудит без данных

Из корня проекта или распакованного архива исследования с Python 3.13 выполните

~~~powershell
python -BS research/cube240/verify.py
python -BS research/cube240/moments.py
~~~

Первая команда проверяет хеши, родительские журналы, 233 задания, полное совпадение 466 контрольных подгонок с 238 и 239 без учёта времени, структуру новых вариантов, границы энергии, все пять CSV и два автономных HTML. Число сравнений в итогах включает описательные срезы и дополнительные метрики. Аудит по журналу проверяет суммарные величины. Чтобы восстановить сами структуры и отдельные прогнозы, требуется повтор обучения.

[Вторая команда](moments.py) отдельно повторяет включённую в аудит проверку формул в рациональной арифметике. Её вывод содержит пары значений энергии `4` и `76/25`, сумм вторых моментов вкладов с одной опорой `7/64` и `113/960` и с четырьмя `215/4096` и `19237/307200`. Также проверяются границы для парных опор.

## Среда, таблицы и тесты

В Windows использованы CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). Первая команда нужна для создания среды.

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path src).Path
& $py -m research.cube240.run
if ($LASTEXITCODE) { throw '240 tables' }
$tests = (Get-ChildItem -Path 'tests/test_cube_*240.py' -File).FullName
& $py -m pytest -q @tests
~~~

Без флагов модуль запуска заново собирает таблицы в памяти и проверяет их побайтно. Тесты сопоставляют [ядро](../../tests/test_cube_kernel240.py) с явным графом по расстоянию Хэмминга, проверяют [модель](../../tests/test_cube_model240.py) по листьям и полному перебору коалиций, а также [бинарные опоры](../../tests/test_cube_references240.py) по всем парам для небольшой обученной модели.

## Пример вызова

~~~python
import numpy as np
from boostpaths.cube_paths import CubePathBoost
from boostpaths.fast_routes import CompiledAligned
from research.cube240.binary import explain_uniform_binary

rng = np.random.default_rng(42)
x = rng.integers(2, size=(1024, 8))
y = (x[:, 0] ^ x[:, 1]) | (x[:, 2] & x[:, 3])
m = CubePathBoost(mode="cube", n_estimators=16, random_state=64).fit(x, y)
snapshot = CompiledAligned().capture(m)
t = rng.integers(2, size=(12, 8))
z = m.refinement_["lattice"]["full"]
print(z["energy"], z["after"], z["cost"])
np.testing.assert_array_equal(m.decision_function(t), snapshot.decision_function(t))
b, phi = explain_uniform_binary(snapshot, t, pairs=2, random_state=63)
np.testing.assert_allclose(b + phi.sum(axis=1), snapshot.decision_function(t),
                           rtol=0, atol=1e-10)
~~~

`CubePathBoost` принимает конечные числовые признаки и две метки классов. Параметр `mode` принимает значения `axis`, `shrink`, `lattice`, `diagonal`, `cube`. Это исследовательские варианты. Для явного задания внутренней проверки используйте `validation_indices`, для группировки нескольких столбцов в одно исходное поле — `groups` в `fit` и `explain`. На обычной числовой таблице для точных вкладов относительно исходной опоры используйте `snapshot.explain(t, reference=x[0])`.

[Дополнительная функция](binary.py) в примере предназначена **только для равномерного распределения на всех двоичных комбинациях**. Один столбец — один игрок. Параметр `pairs=2` задаёт четыре игры с двумя независимо нарисованными опорами и их дополнениями. На фиксированном наборе из четырёх опор результат аддитивен в логитах. Среднее по всем возможным опорам обычно отличается от полученного в одной реализации. Для эмпирического распределения с неизвестной симметрией, порядковых признаков и групп индикаторов замена на двоичные дополнения меняет постановку задачи.

## Полный повтор

Подготовьте кэш 108 источников по разделу 4 [инструкции 229](../peel229/reproduce.md) и четыре файла по [инструкции 239](../shift239/reproduce.md). Сырые данные в архив не входят. Дополнительно к имеющемуся кэшу 238 для трёх новых задач достаточно

~~~powershell
& $py -m research.shift239.inputs --download
if ($LASTEXITCODE) { throw '239 inputs' }
& $py -m research.cube240.run --replay --workers 20
~~~

При нехватке ресурсов уменьшите число процессов. В начале идут 17 разрезов трёх задач, затем 216 разрезов старой панели. Все пять вариантов строятся в каждом задании. Допускается общий расчёт четырёх неизменных путей до финальной сборки. В сравнении повтора исключаются затраты CPU. Библиотеки для 240 берутся из уже проверенных таблиц 238 и 239. Их подгонки в 240 не повторяются.

## Иллюстрации и рукопись

[Сглаживание](../../results/240/Cube.html) и [опоры](../../results/240/References.html) работают локально с JavaScript. Команды `python -BS research/cube240/report.py` и `python -BS research/cube240/pairs.py` проверяют соответствие генераторов и HTML. Флаг `--write` предназначен для копии без готового HTML.

Для независимой пересборки [PDF](../../output/pdf/ReferencePairs.pdf) запустите в отдельной среде с `reportlab==5.2.0` команду `python research/cube240/paper.py`. Без флагов она проверит совпадение байтов. В копии проекта флаг `--build` сохранит новый документ. Условия и доказательства изложены также в [текстовой версии](references.md).
