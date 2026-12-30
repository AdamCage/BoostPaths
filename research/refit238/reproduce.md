# 238. Проверка и использование RefitPathBoost

[Модель](../../src/boostpaths/refit_paths/model.py) · [Численное ядро](../../src/boostpaths/refit_paths/kernel.py) · [План](plan.md) · [Отчёт](../../results/238/Refit.html) · [Доказательства](theory.md)

## Без дополнительных пакетов

Выполните из корня проекта или распакованного архива исследования с Python 3.13.

~~~powershell
python -BS research/refit238/verify.py
~~~

Проверяются контрольные суммы, состав групп по исходным записям 235, все 216 реплик `axis` из 237, четыре общих пути остальных вариантов, соответствие агрегатов фаз ограничениям на числа адресов, веса, выигрыш и границу оптимизации. Независимо пересчитываются четыре CSV и HTML. [Аудит](check.py) видит агрегаты, хеши прогнозов и вкладов. Их воспроизведение по строкам данных требует обучения.

## Сводки и тесты

В Windows использованы CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). Настройка PowerShell описана в разделе 2 [инструкции 229](../peel229/reproduce.md). Задайте `$env:NUMBA_NUM_THREADS = '1'` и `$env:PYTHONPATH = (Resolve-Path src).Path`. Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`.

~~~powershell
& $py -m research.refit238.run
if ($LASTEXITCODE) { throw '238 tables' }
$tests = (Get-ChildItem -Path 'tests/test_refit_*238.py' -File).FullName
& $py -m pytest -q @tests
~~~

Первая команда восстанавливает четыре таблицы без обучения и сравнивает байты с оригиналами. [Тесты ядра](../../tests/test_refit_kernel238.py) включают независимую минимизацию скалярной потери, сверку границы, проверку откатов, крайних логитов и пустых листьев. [Тесты модели](../../tests/test_refit_model238.py) проверяют адреса таблиц, потерю в каждом занятом листе на первом шаге, прогнозы внутренней фазы, совпадение с 237, сериализацию, скомпилированный снимок и полный перебор коалиций для шести групп.

## Пример

~~~python
import numpy as np
from boostpaths.refit_paths import RefitPathBoost
from boostpaths.fast_routes import CompiledAligned

rng = np.random.default_rng(451)
x = rng.normal(size=(1024,24))
y = (x[:,0]*x[:,1]+x[:,2]+rng.normal(size=len(x)) > 0).astype(int)
m = RefitPathBoost(n_estimators=12, random_state=33, mode="shrink").fit(x,y)
for path in ("route","lattice"):
    stats = m.refinement_[path]["full"]
    print(path, stats["n"], stats["occupied"], stats["accepted"])
probe = rng.normal(size=(31,24))
fast = CompiledAligned().capture(m)
np.testing.assert_array_equal(m.decision_function(probe), fast.decision_function(probe))
b, phi = fast.explain(probe, reference=x[5])
np.testing.assert_allclose(b+phi.sum(1), m.decision_function(probe), rtol=0., atol=1e-10)
~~~

`mode="shrink"` включает основной исследуемый режим. Для воспроизведения базовой модели 237 укажите `mode="axis"`. Вход — конечные числа, два класса. Опциональные `validation_indices` задают внутреннюю проверку, после выбора длины модель заново обучается на всех переданных строках. Внешний тест в `fit` не передаётся. Если несколько столбцов кодируют один исходный признак, задайте общие номера групп от нуля без пропусков в `fit` и `explain`. Объясняется логит относительно указанной опоры.

В `refinement_` ключи `route` и `lattice` отвечают второму и четвёртому путям, `inner` и `full` — внутренней и полной подгонкам. Число шагов `n` и счётчики `occupied`, `accepted` относятся к данной фазе. Значение `mass` суммирует веса уточнений до проверки, `gain` — снижение штрафованной суммы до смешивания, `bound` — верхние границы оставшейся ошибки локальной минимизации на этой же стадии, `saved` — фактически принятые снижения обучающей потери на логитах соответствующего шага после масштабирования. Для `axis` и `faster` показателей уточнения нет и поля, кроме `n`, заполнены нулями.

## Повторное обучение

Нужны кэши 108 источников по разделу 4 [инструкции 229](../peel229/reproduce.md). Сырые данные в ZIP не входят.

~~~powershell
& $py -m research.refit238.run --replay --workers 18
~~~

Число процессов можно уменьшить. Каждое из 216 заданий включает все пять вариантов с общими четырьмя путями. Сверяются все записи, кроме процессорного времени. Оценки `pure` и трёх библиотек переносятся из [результатов 237](../../results/237/tasks.csv). В готовом архиве не используйте `--freeze`, `--build`, `--write` и `--seal`.
