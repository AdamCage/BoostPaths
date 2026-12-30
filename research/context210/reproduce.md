# Запуск и проверка серий 210–220

[Англоязычная рукопись](../../output/pdf/SharedEffects.pdf) · [Интерактивная панель](../../results/212/Scale.html) · [Выводы для статей](publication.md) · [Код примера](demo.py)

## Что запускать

Обе новые модели реализуют бинарную классификацию числовых таблиц. Нужна конечная матрица признаков, без пропусков. Подготовку категорий и заполнение пропусков следует обучать только на обучающей части. Если поле раскрыто в несколько столбцов, передайте им одинаковый номер в `groups`. Нумерация групп начинается с нуля, без пропусков. Классы упорядочены как в `numpy.unique`, положительный класс второй.

Из корня репозитория в PowerShell, Python 3.13.1 и [замороженное окружение](../../env/regularization/uv.lock). Первый вызов включает компиляцию Numba.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.context210.demo
~~~

Пример воспроизводит обучение двух моделей и проверяет сумму вкладов на 32 объектах. На иллюстративном синтетическом разрезе получены потери 0,498994 и 0,502907. Этот короткий запуск не входит в исследования. Пример для собственной матрицы с одной группой на столбец

~~~python
import numpy as np
from boostpaths.scale_paths import ScalePathBoost
from boostpaths.fast_routes import CompiledAligned

groups = np.arange(X_train.shape[1])
model = ScalePathBoost(random_state=42).fit(
    X_train, y_train, validation_indices=valid_idx, groups=groups
)
snapshot = CompiledAligned().capture(model)
probability = snapshot.predict_proba(X_test)[:, 1]
reference = np.asarray(X_train)[0]
base, effects = snapshot.explain(X_test, reference=reference, groups=groups)
np.testing.assert_allclose(
    base + effects.sum(axis=1), snapshot.decision_function(X_test),
    rtol=0, atol=1e-9
)
~~~

`valid_idx` — индексы внутри обучающей матрицы. Валидация используется для выбора длины каждого пути. Финальная подгонка повторяется на всей переданной матрице. Внешний тест передавать туда нельзя. Временную или групповую валидацию нужно задать явно. Вклады относятся к логиту относительно указанной строки, не к вероятности. Изменение строки отсчёта меняет игру.

- `ScalePathBoost()` реализует scaled. При `strength=4.` включается joint с совместным выбором весов. Фиксированная схема шести путей приведена в [212](../212.md).
- `from boostpaths.projected_paths import ProjectedRouteBoost` даёт экспериментальный projected с прототипом и свободными переходами на одном пути. `share=(1,5)` включает double, `share=()` восстанавливает scaled.
- `from boostpaths.grown_routes import GrowingRouteBoost` и `GrowingRouteBoost(alignment="hybrid")` воспроизводят дополнительный алгоритм из 219. Поиск уточняет пороги и состав взаимодействия. Для этого опыта передайте `n_estimators=128` и нужное семя.
- У пользовательских рецептов ScalePathBoost с нестандартной сеткой фактические размеры хранятся в `estimators_`, унаследованное поле `max_bins` остаётся равным 96. Внутренний `Fitter.assemble(copy=True)` разделяет неизменяемые структуры, независимо копирует значения листьев. Для самостоятельного прогноза используйте снимок после последней подгонки.

## Проверка без обучения

~~~powershell
python -BS research/context210/verify.py
python -BS research/seal201/verify.py
python -BS research/ratio188/verify.py
~~~

Первая команда проверяет текущий манифест, журналы, таблицы и автономный HTML. Для 215 и 217 пересчитываются прогнозы и веса из сохранённых биномиальных счётчиков. В 220 восстанавливаются вмешательства по листьям, массам и адресам. Для 213 при наличии кэша дополнительно проверяются исходные массивы. У остальных журналов по хешам нельзя восстановить сами векторы. Следующие две команды проверяют предыдущие серии, на которые ссылаются протоколы. Флаг `--seal` используется только для первоначального создания отсутствующего манифеста.

## Карта опытов

| Исследование | Что проверяет | Модуль |
|---|---|---|
| [210](../210.md) | Ошибки относительно CatBoost | context210.errors |
| [211](../211.md) | Восемь абляций одного пути | pilot211 |
| [212](../212.md) | Шесть профилей на 83 задачах | scaled212 |
| [213](../213.md) | 1 096 409 строк и два бюджета | scale213 |
| [214](../214.md) | Общий префикс и локальный лес | prefix214 |
| [215](../215.md) | Фиксированные адреса и границы риска | share215 |
| [216](../216.md) | Проекция при разных картах | project216 |
| [217](../217.md) | Обратные переходы на новых выборках | revisit217 |
| [218](../218.md) | Проверка на 25 других источниках | transfer218 |
| [219](../219.md) | Режим из четырёх полей и истинные вклады | conditional219 |
| [220](../220.md) | Реальные маршруты и отключение потомков | diagnose220 |

## Повторное обучение

Для реальных таблиц понадобятся кэши под `outputs`. Инструкции для [169 и 182](../subtree177/reproduce.md), [194 и 195](../ratio188/reproduce.md) и [203](../seal201/reproduce.md) описывают источники и разбиения. Для обновляемых API при расхождении хешей потребуется первоначальный снимок. Синтетические серии 215, 217, 219 и 220 обходятся без скачивания таблиц. Во всех случаях требуются файлы предшествующих протоколов из репозитория.

~~~powershell
foreach ($module in 'pilot211','scaled212','scale213','prefix214','share215','project216','revisit217','transfer218','conditional219','diagnose220') {
    $jobs = if ($module -eq 'scale213') { 12 } else { 6 }
    & $py -m "research.$module.run" --replay --workers $jobs
    if ($LASTEXITCODE) { throw $module }
}
$checks = Get-ChildItem tests/test_*21[0-9]*.py,tests/test_*220*.py -File | ForEach-Object { $_.FullName }
& $py -m pytest -q @checks
~~~

Повтор использует замороженные планы и проверяет результаты подгонок без требования равенства часов и пиков памяти. В 213 12 процессов нужны для раздельных измерений, на компьютере с небольшим объёмом ОЗУ можно уменьшить параллелизм. В процедурах с совместным выполнением профилей CPU складывается из времени реально использованных путей. Повторять `--freeze` или `--build` поверх архивов не нужно.

## Черновик статьи

[Сборщик](paper.py) использует отдельное окружение, как в [201](../seal201/reproduce.md). Без аргументов проверяет PDF побайтово. Флаг `--build` создаёт заново PDF, он не требуется для проверки.

~~~powershell
uv venv outputs/paper-env --python 3.13
uv pip install --python outputs/paper-env/Scripts/python.exe reportlab==5.2.0 pillow==13.0.0 charset-normalizer==3.5.3 pypdf==7.4.2
outputs/paper-env/Scripts/python.exe research/context210/paper.py
~~~
