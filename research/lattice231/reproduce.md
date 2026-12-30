# 231. Воспроизведение LatticePathBoost

[План](plan.md) · [Модель](../../src/boostpaths/lattice_paths/model.py) · [Журнал](../../results/231/runs.jsonl) · [Сравнения](../../results/231/effects.csv)

Запускайте команды из корня проекта. Для автономной сверки готового архива достаточно Python 3.13 со стандартной библиотекой. Исходные таблицы и сеть не нужны.

~~~powershell
python -BS research/lattice231/verify.py
python -BS research/lattice231/summary.py
~~~

[Полная проверка](verify.py) сверяет протокол, журнал, сводки и контрольные суммы файлов. При успехе последняя строка начинается с `231 verified` и заканчивается `file hashes.` [Вторая команда](summary.py) отдельно повторяет проверку показателей объяснений, влияния задач и характеристик четвёртого пути.

## Сверка сводок и тесты

Подготовьте среду и переменные PowerShell по разделу 2 [инструкции 229](../peel229/reproduce.md). Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`. [Основной модуль](run.py) без аргументов восстанавливает четыре CSV из журнала и побайтово сравнивает их с архивом. Повторное обучение для этого не требуется.

~~~powershell
& $py -m research.lattice231.run
$tests = (Get-ChildItem -Path 'tests/test_lattice_*231.py' -File).FullName
& $py -m pytest -q @tests
~~~

В оболочке с автоматическим раскрытием масок команда для тестов короче — `python -m pytest -q tests/test_lattice_*231.py` в активированной среде проекта.

## Пример на синтетических данных

Три индикатора категории образуют группу 1. Для выбора числа шагов выделены последние 100 из 500 обучающих строк. Для окончательной подгонки используются все 500. Восемь новых строк оставлены для объяснения.

~~~python
import numpy as np
from boostpaths.fast_routes import CompiledAligned
from boostpaths.lattice_paths import LatticePathBoost

rng = np.random.default_rng(231021)
x = rng.normal(size=(508, 6))
x[:, [1, 3, 4]] = np.eye(3)[rng.integers(3, size=len(x))]
groups = np.array([0, 1, 2, 1, 1, 3])
train, query = x[:500], x[500:]
signal = 2*train[:, 0]*train[:, 2] - train[:, 1] + .4*train[:, 5]
y = (signal + rng.normal(size=500) > 0).astype(int)
model = LatticePathBoost(n_estimators=6, random_state=231011, mode="joint")
model.fit(train, y, validation_indices=np.arange(400, 500), groups=groups)
fast = CompiledAligned().capture(model)
base, phi = fast.explain(query, reference=train[7], groups=groups)
assert phi.shape == (8, 4)
np.testing.assert_array_equal(fast.predict_proba(query), model.predict_proba(query))
np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(query),
                           rtol=0., atol=1e-12)
~~~

`base` равен логиту опорной строки. Столбцы `phi` содержат точные вклады Шепли для замены целых групп относительно этой опоры. [Тесты](../../tests/test_lattice_search231.py) сверяют каждый вклад с полным перебором коалиций. У `LatticePathBoost` четыре режима четвёртого пути — `chain`, `order`, `pure` и `joint`. Контроль `smooth` в журнале соответствует [MainEffectBoost из 230](../start230/reproduce.md).

## Повторное обучение

Только для этого шага нужен кэш 108 реальных задач. Следуйте разделу 4 [инструкции 229](../peel229/reproduce.md). Оставьте один численный поток на процесс.

~~~powershell
& $py -m research.lattice231.run --replay --workers 18
~~~

Выполняются 216 заданий по двум семенам на задачу. Внутри задания пять путей общие для всех вариантов. Запись контроля `smooth` сверяется с серией 230. [Обработчик](../joint115/run.py) сравнивает записи с архивом и повторно проверяет сводки. При нехватке памяти уменьшите число процессов.

## Английский отчёт

При необходимости пересоберите PDF в отдельной копии проекта и отдельной среде Python с `reportlab==5.2.0`. [Генератор](paper.py) использует готовые сводки. Результат сохраняется в `output/pdf/LatticeStep.pdf`.

~~~powershell
python research/lattice231/paper.py --build
~~~
