# 232. Воспроизведение SubspacePathBoost

[План](plan.md) · [Модель](../../src/boostpaths/contrast_paths/model.py) · [Формулы](theory.md) · [Журнал](../../results/232/runs.jsonl) · [Сравнения](../../results/232/effects.csv)

## Автономная проверка

Выполняйте команды из корня проекта. Для проверки архива и работы с [отчётом](../../results/232/Contrast.html) достаточно Python 3.13 со стандартной библиотекой. Исходные таблицы и сеть не нужны.

~~~powershell
python -BS research/contrast232/verify.py
python -BS research/contrast232/report.py
~~~

[Проверка](verify.py) сверяет контрольные суммы, журнал и сводки. [Генератор](report.py) собирает отчёт из архивных данных. Откройте `results/232/Contrast.html` в браузере. В таблице сравнений из метрики `pure` вычитается метрика другого режима. Для log loss отрицательное значение выгодно `pure`.

## Сводки и тесты

Подготовьте среду и переменные PowerShell по разделу 2 [инструкции 229](../peel229/reproduce.md). Переменная `$py` указывает на `env/regularization/.venv/Scripts/python.exe`. [Основной модуль](run.py) без аргументов восстанавливает четыре CSV из журнала и сверяет их с архивом без обучения.

~~~powershell
& $py -m research.contrast232.run
$tests = (Get-ChildItem -Path 'tests/test_contrast_*232.py' -File).FullName
& $py -m pytest -q @tests
~~~

В оболочке с автоматическим раскрытием масок можно выполнить `python -m pytest -q tests/test_contrast_*232.py` в активированной среде проекта. [Независимый тест](../../tests/test_contrast_integral232.py) перебирает все иерархии до глубины три и сравнивает результат с интегрированием многомерной гауссовской модели.

## Пример на синтетических данных

Три индикатора одной категории объединены в группу 1. Для выбора числа шагов выделены последние 100 из 500 обучающих строк. Для окончательной подгонки модель использует все 500. Восемь отдельных строк оставлены для объяснения.

~~~python
import numpy as np
from boostpaths.contrast_paths import SubspacePathBoost
from boostpaths.fast_routes import CompiledAligned

rng = np.random.default_rng(232021)
x = rng.normal(size=(508, 6))
x[:, [1, 3, 4]] = np.eye(3)[rng.integers(3, size=len(x))]
groups = np.array([0, 1, 2, 1, 1, 3])
train, query = x[:500], x[500:]
signal = 2*train[:, 0]*train[:, 2] - train[:, 1] + .4*train[:, 5]
y = (signal + rng.normal(size=500) > 0).astype(int)
model = SubspacePathBoost(n_estimators=6, random_state=232011)
model.fit(train, y, validation_indices=np.arange(400, 500), groups=groups)
fast = CompiledAligned().capture(model)
base, phi = fast.explain(query, reference=train[7], groups=groups)
assert phi.shape == (8, 4)
np.testing.assert_array_equal(fast.predict_proba(query), model.predict_proba(query))
np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(query),
                           rtol=0., atol=1e-12)
~~~

`base` равен логиту опорной строки. Каждый столбец `phi` содержит точный вклад Шепли группы относительно этой опоры. Индикаторы одной группы заменяются вместе.

Параметр `mode` задаёт локальный шаг для четырёх дочерних ячеек на четвёртом пути. По умолчанию `pure` оставляет чистое взаимодействие из [серии 231](../lattice231/reproduce.md). В режиме `bridge` сам переход даёт нулевой шаг, но сохраняет поддеревья. В `main` усредняются два варианта главного эффекта, по строкам или по столбцам. В `full` разрешены все три центрированных направления. В `blend` веса `pure` и `full` пересчитываются отдельно для каждого перехода.

## Повторное обучение

Только здесь нужен кэш 108 реальных задач. Следуйте разделу 4 [инструкции 229](../peel229/reproduce.md). Оставьте один численный поток на процесс.

~~~powershell
& $py -m research.contrast232.run --replay --workers 18
~~~

Выполняются 216 заданий по двум семенам на задачу. Внутри задания пять путей общие до сборки ансамбля. Веса и поправки к листьям вычисляются заново для каждого режима. Результаты и диагностика `pure` сверяются с серией 231. [Обработчик](../joint115/run.py) сравнивает записи с архивом и повторно проверяет сводки. При нехватке памяти уменьшите число процессов.
