# CompetingRouteBoost. Запуск и проверка

[Рукопись](../../output/pdf/HiddenSwitch.pdf) · [Интерактивная иллюстрация первого алгоритма](../../results/221/Switch.html) · [Один шаг 226](../226.md) · [Полный ансамбль 227](../227.md) · [Синтетический контроль 228](../228.md) · [Пример](demo.py)

## Какой класс выбрать

- [ScalePathBoost](../../src/boostpaths/scale_paths/ensemble.py) — исходный ориентир на прикладных таблицах.
- [SwitchRouteBoost](../../src/boostpaths/switch_paths/model.py) проверяет одно прямое дерево перед заменой полной траектории. Для первых опытов см. [221–225](../switch221/reproduce.md).
- [CompetingRouteBoost](../../src/boostpaths/step_switch/model.py) допускает несколько вариантов разреза на каждом шаге второй из шести траекторий. Применяется для изучения того, как полезность одного поля меняется с другими признаками. Успех при заданной искусственной структуре не перенёсся на среднее по 108 реальным задачам относительно ScalePathBoost.

## Запуск

Из корня репозитория в PowerShell. Закреплённая среда использует Python 3.13.1. При первом запуске компилируется код Numba.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.mixed228.demo
~~~

Пример обучает первую модель mixed, сверяет весь журнал её решений, 4096 тестовых прогнозов со снимком модели и архивом, а также сумму точных вкладов на 32 объектах.

~~~python
import numpy as np
from boostpaths.step_switch import CompetingRouteBoost
from boostpaths.fast_routes import CompiledAligned

groups = np.arange(X_train.shape[1])
model = CompetingRouteBoost(n_estimators=128, random_state=42, mode="all")
model.fit(X_train, y_train, validation_indices=valid_idx, groups=groups)
print(model.competition_["refit"])
print(model.competition_["sequence"][:20])
snapshot = CompiledAligned().capture(model)
probability = snapshot.predict_proba(X_test)[:, 1]
base, phi = snapshot.explain(X_test, reference=np.asarray(X_train)[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(1), snapshot.decision_function(X_test),
                           atol=1e-9, rtol=0.)
~~~

Нужна конечная числовая матрица и ровно два класса. Все преобразования, включая кодирование категорий и заполнение пропусков, обучаются внутри обучения. `valid_idx` находится внутри переданной обучающей части. После выбора длины выполняется повторная подгонка на всех переданных строках. Внешний тест передавать на этом этапе нельзя. Для столбцов, полученных из одного поля, используйте один номер в `groups`. Номера идут от нуля без пропусков. Положительный класс находится на второй позиции `model.classes_`.

`mode="plain"` воспроизводит базовые пути. `pair` и `switch` добавляют одного конкурента каждому обычному шагу второго пути. `all` добавляет обоих и проекцию contrast. `competition_["inner"]` — журнал внутреннего поиска, включая раунды после выбранной длины. `sequence` — фактически принятые действия при финальной подгонке. Сами коэффициенты листьев меняются при общей коррекции вкладов. Правила из `refit` используют однобазовые номера порогов в сетке и нулевую нумерацию столбцов. При отсутствии предложения `refit` равно `None`. Порядок знаков и физические границы разобраны в [примере 221](../switch221/demo.py).

Точные вклады Шепли определены для логита относительно заданной строки. Выбор опоры входит в определение игры. Отдельно проверены групповые вклады, точный перебор коалиций и совпадение экспортированного представления. Это не оценка причинного эффекта и не пользовательское исследование понятности.

## Проверка без повторного обучения

Команды используют стандартную библиотеку. Каждая проверяет свою серию, последовательность контрольных сумм связывает архивы.

~~~powershell
python -BS research/switch221/verify.py
python -BS research/step226/check.py
python -BS research/mixed228/verify.py
~~~

Последняя команда проверяет [манифест](../../results/228/manifest.json), сравнения из журналов и [популяционный расчёт](population.md) без загрузки исходных матриц. Числа журналов нельзя считать независимыми повторами на уровне отдельных тестовых строк. Единица анализа в 227 — задача, в 228 — независимо сгенерированная выборка.

## Повторное обучение

Для 226 и 227 нужны исходные снимки данных, как в [212 и 218](../context210/reproduce.md). Для 228 нужны предыдущие протоколы и результаты репозитория, исходные реальные таблицы не нужны. Сначала используйте настройки среды из раздела запуска.

~~~powershell
& $py -m pytest -q tests/test_switch221.py tests/test_switch226.py tests/test_compete227.py tests/test_table227.py
foreach ($study in 'step226','compete227','mixed228') {
    & $py -m "research.$study.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $study }
}
~~~

В архиве 227 для экономии общие траектории разделяются между абляциями. Вычислительная стоимость обычного применения по этому журналу не оценивается. В 228 обучается отдельная полная модель через публичный API. При воспроизведении в исходной численной среде требуется полное совпадение вычисленных результатов, кроме времени и памяти.

## Сборка рукописи

В отдельной среде для [сборщика](paper.py) применяется тот же набор версий, что в [предыдущем отчёте](../context210/reproduce.md). Вызов без параметров проверяет документ побайтово.

~~~powershell
uv venv outputs/paper-env --python 3.13
uv pip install --python outputs/paper-env/Scripts/python.exe reportlab==5.2.0 pillow==13.0.0 charset-normalizer==3.5.3 pypdf==7.4.2
outputs/paper-env/Scripts/python.exe research/mixed228/paper.py
~~~

Флаг `--build` используется только для намеренного пересоздания PDF. Рукопись содержит результаты серий 221–228, ограничения, ссылки на девять первоисточников и команды проверки.
