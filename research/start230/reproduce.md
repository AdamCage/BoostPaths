# 230. Воспроизведение MainEffectBoost

[План](plan.md) · [Модель](../../src/boostpaths/main_effects/model.py) · [Старт](../../src/boostpaths/main_effects/smooth.py) · [Журнал](../../results/230/runs.jsonl) · [Сравнения](../../results/230/effects.csv)

Запускайте команды из корня проекта. Для автономной сверки архива достаточно Python 3.13 со стандартной библиотекой. Исходные таблицы и сеть не нужны.

~~~powershell
python -BS research/start230/verify.py
~~~

[Проверка](verify.py) сверяет журнал, сводки, показатели оптимизации, автономный отчёт и контрольные суммы файлов. При успехе последняя строка начинается с `230 verified` и заканчивается `file hashes.`

Для остальных команд подготовьте окружение и переменные PowerShell по разделу 2 [инструкции 229](../peel229/reproduce.md). В частности, `$py` указывает на `env/regularization/.venv/Scripts/python.exe`. [Основной модуль](run.py) без аргументов проверяет протокол и побайтово сверяет четыре CSV, восстановленные из архивных записей, без повторного обучения.

~~~powershell
& $py -m research.start230.run
& $py -m pytest -q tests/test_main_tables230.py tests/test_main_smooth230.py tests/test_main_gap230.py
~~~

## Пример на синтетических данных

Три индикатора одной категории образуют группу 1. Последние 100 строк из переданных в `fit` используются для выбора длины. Затем модель заново обучается на всех 500 строках. Ещё восемь строк оставлены для объяснения.

~~~python
import numpy as np
from boostpaths.fast_routes import CompiledAligned
from boostpaths.main_effects import MainEffectBoost

rng = np.random.default_rng(230021)
x = rng.normal(size=(508, 6))
x[:, [1, 3, 4]] = np.eye(3)[rng.integers(3, size=len(x))]
x[:, 5] = -1.
groups = np.array([0, 1, 2, 1, 1, 3])
train, query = x[:500], x[500:]
y = (2*train[:, 0] + train[:, 2]**2 - 3*train[:, 1] + rng.normal(size=500) > .3).astype(int)
model = MainEffectBoost(n_estimators=5, random_state=230011, mode="smooth")
model.fit(train, y, validation_indices=np.arange(400, 500), groups=groups)
fast = CompiledAligned().capture(model)
base, phi = fast.explain(query, reference=train[7], groups=groups)
assert phi.shape == (8, 4)
np.testing.assert_array_equal(fast.predict_proba(query), model.predict_proba(query))
np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(query),
                           rtol=0., atol=1e-12)
~~~

`base` равен логиту опорной строки. Каждый столбец `phi` содержит точный вклад Шепли группы при замене целых групп относительно этой опоры. [Тесты](../../tests/test_main_tables230.py) дополнительно сверяют каждый вклад с полным перебором коалиций. `model.rounds_[4]` считает шаги бустинга пятого пути, а `model.start_["tables"]` показывает число его дополнительных стартовых таблиц.

## Повтор на реальных таблицах

Подготовьте кэш тех же 108 задач по разделу 4 [инструкции 229](../peel229/reproduce.md). Каждому процессу оставьте один численный поток.

~~~powershell
& $py -m research.start230.gap --workers 3
& $py -m research.start230.run --replay --workers 18
~~~

[Первая команда](gap.py) пересчитывает начальные эффекты на внутреннем обучении и двойственные оценки для `ridge` и `smooth`. Она сверяет 432 записи [журнала оптимизации](../../results/230/optimality.jsonl). Разрыв относится к штрафной задаче старта.

Вторая команда повторяет 216 заданий по двум семенам на задачу. В каждом задании пять путей общие, пятый обучается в трёх режимах. Для `plain` дополнительно сверяются прогнозы по хешу, длины, веса, хеш кривых и потери путей с серией 227. [Обработчик](../joint115/run.py) сравнивает записи с архивом и повторно проверяет сводки. При нехватке памяти уменьшите число процессов.
