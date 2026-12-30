# 252. Как проверить CycleBoost и воспроизвести исследование

[План](plan.md) · [Модель](../../src/boostpaths/cycle_paths/model.py) · [Данные](arena.md) · [Сравнение](../../results/252/Review.html) · [Иллюстрация](../../results/252/Cycles.html) · [Рукопись](../../output/pdf/CycleBoost.pdf)

Все команды запускаются из корня проекта в PowerShell. Выберите объём проверки.

| Цель | Необходимые входы |
|---|---|
| Проверить опубликованный выпуск без подгонок | Архив и Python 3.13 со стандартной библиотекой |
| Заново проверить основное сравнение с исходными бюджетами | Архив, окружение регуляризации и массивы 252 |
| Воспроизвести дополнительную проверку на трёх прежних панелях | Архив, то же окружение и массивы 249–251 |
| Повторить весь цикл с собственными замерами CPU | Отдельная копия, результаты предыдущих работ и исходные данные 249–252 |

## Сверка готового выпуска

Сохраните структуру каталогов и исходные байты файлов. [Протокол 252](../../results/252/protocol.json) наследует зависимости из [251](../../results/251/protocol.json). Для проверки всего выпуска нужны код и материалы исследований 243–252, включая [манифест 242](../../results/242/manifest.json). Подготовленные массивы и сеть для этой проверки не требуются.

~~~powershell
python -BS research/gate252/verify.py
if ($LASTEXITCODE) { throw '252 verification' }
~~~

При необходимости отдельно проверьте сводки и иллюстрации.

~~~powershell
foreach ($stage in 'history','transfer','tables','demo','geometry') {
    python -BS -m "research.gate252.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

[Ретроспектива](history.md) использует только журналы и протоколы 249–251. [Проверка переноса](transfer.py) без флагов сверяет сохранённые записи со старыми журналами и проверяет ограничения измерений. Для полного пересчёта прогнозов нужны данные. Страницы `Review.html` и `Cycles.html` открываются в браузере с JavaScript.

## Окружение для численных расчётов

Выпуск подготовлен на Windows x64 с CPython 3.13.1 и [зафиксированными зависимостями](../../env/regularization/uv.lock). Если окружение ещё не подготовлено, установите зависимости через `uv`.

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
if ($LASTEXITCODE) { throw 'Environment setup' }
~~~

Установите переменные в текущем сеансе PowerShell.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$searchWorkers = 18
$runWorkers = 16
$transferWorkers = 8
~~~

При нехватке памяти уменьшите число рабочих процессов. Внутри процесса оставьте один поток. На другой платформе или при смене версий библиотек даже небольшие численные отклонения могут нарушить сверку хешей.

## Небольшой пример

[CycleBoost](../../src/boostpaths/cycle_paths/model.py) сначала ищет общее осевое условие уровня. Допустимая замена использует два порога и выделяет один из четырёх углов либо задаёт XOR. В режиме `cycle` у лучшего предложенного парного условия проверяется выигрыш относительно оси при перераспределении меток, сохраняющем одномерные итоги таблиц двух порогов. [Проверка](../../src/boostpaths/cycle_paths/kernel.py) относится к текущему уровню, выбранным порогам и фиксированным производным. Она не доказывает устойчивость всего ансамбля к произвольной замене данных.

Пример использует только искусственные наблюдения. Два индикатора региона представляют одно поле, поэтому шести столбцам соответствуют пять вкладов. Для демонстрации уменьшены глубина и лимит числа деревьев.

~~~powershell
@'
import numpy as np
from boostpaths.cycle_paths import CycleBoost

rng = np.random.default_rng(252011)
x = rng.normal(size=(2400, 6))
region = rng.integers(3, size=len(x))
x[:, 4] = region == 1
x[:, 5] = region == 2
corner = (x[:, 0] > 0) & (x[:, 1] > 0)
p = .10 + .60 * corner + .12 * (x[:, 2] > 0) + .10 * (region == 1)
y = (rng.random(len(x)) < p).astype(np.int64)
groups = np.array([0, 1, 2, 3, 4, 4], dtype=np.int64)
model = CycleBoost(n_estimators=96, max_depth=5, mode="cycle")
model.fit(x[:1800], y[:1800], eval_set=(x[1800:2200], y[1800:2200]))
assert model.n_estimators_ == 1 + np.argmin(model.validation_curve_)

z, ref = x[2200:2204], x[1]
logit = model.decision_function(z)
prob = model.predict_proba(z)[:, 1]
base, phi = model.explain(z, reference=ref, groups=groups)
assert phi.shape == (4, 5)
np.testing.assert_allclose(base, model.decision_function(ref[None])[0],
                           rtol=0, atol=1e-10)
np.testing.assert_allclose(base + phi.sum(axis=1), logit, rtol=0, atol=1e-10)
np.testing.assert_allclose(prob, 1 / (1 + np.exp(-logit)), rtol=0, atol=1e-10)
print(model.n_estimators_, model.evaluated_)
print(round(float(base), 6), phi[0].round(6), round(float(logit[0]), 6))
print(prob.round(6))
'@ | & $py -
if ($LASTEXITCODE) { throw 'CycleBoost example' }
~~~

В проектном окружении оценены 96 деревьев, из них оставлено 65 до первого минимума на валидации. Для первого объекта логит опоры равен 1,025618, логит объекта −1,845906, вероятность второго класса 0,136354 после округления. Проверки проводятся до округления. Опора задаёт исходный уровень и распределение вкладов Шепли по полям. Проверка аддитивности выполняется на шкале логита.

## Основные данные

[Снимок TabArena-v0.1](arena.md) включает 18 двоичных задач, три официальных фолда первого повтора на задачу. Это 54 разреза. В предыдущих работах использовались как минимум 13 первичных источников. У `shipping` первый тест в точности совпадает с тестом 169. Условия кодирования и удаления совпадающих профилей отличаются от официальной процедуры TabArena.

~~~powershell
& $py -m research.gate252.arena --fetch
if ($LASTEXITCODE) { throw '252 inputs' }
& $py -m research.gate252.data
if ($LASTEXITCODE) { throw '252 arrays' }
~~~

[Загрузчик](arena.py) получает только отсутствующие файлы. При готовом кэше в `outputs/gate252/arena` опустите `--fetch`. Сверяются 38 контрольных сумм. Для первичной загрузки нужна файловая система с поддержкой жёстких ссылок, например NTFS. Если ответ поставщика изменился, потребуется файл из указанного снимка с закреплённой суммой.

[Подготовка](data.py) сохраняет массивы в `outputs/gate252/arrays` и описание в `outputs/gate252/meta.json`. Каждый тест сохраняется полностью, порядок его запросов перемешивается без меток. Модели получают одинаковые числовые входы. Проверяются размеры, обе метки в каждой роли, конечные значения, отсутствие совпадающих полных профилей между ролями после округления до binary32 и, если протокол уже существует, соответствие ему. Каждый номер исходной строки участвует в тесте ровно один раз за три фолда. Обучающие выборки пересекаются.

## Воспроизведение с исходными решениями

В копии выпуска после подготовки данных 252 выполните

~~~powershell
& $py -m research.gate252.search
if ($LASTEXITCODE) { throw '252 search archive' }
& $py -m research.gate252.run
if ($LASTEXITCODE) { throw '252 measurements archive' }
& $py -m research.gate252.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '252 external replay' }
& $py -BS research/gate252/verify.py
if ($LASTEXITCODE) { throw '252 verification' }
~~~

Первые две команды проверяют регистры и журналы. Внешний повтор заново строит траектории со всеми настройками и сверяет поля журнала кроме часов. Он использует исходный [набор решений](../../results/252/decisions.json). Переобучение на прежних панелях для этой операции не требуется.

Для отдельного повторения обоих проходов самого поиска из исходных строк выполните

~~~powershell
& $py -m research.gate252.search --replay --workers $searchWorkers
if ($LASTEXITCODE) { throw '252 validation replay' }
~~~

## Перенос на прежние панели

Различайте два расчёта. [History](history.py) восстанавливает ретроспективную таблицу по уже готовым журналам. [Transfer](transfer.py) повторяет обучение на прежних массивах. В эту дополнительную часть входят 22 задачи [249](../shared249/reproduce.md), 25 задач [250](../common250/reproduce.md) и 31 задача [251](../corner251/reproduce.md). В каждой из них один и тот же тест использован при трёх внутренних разбиениях. В основной панели 252 внешние фолды различны.

Если массивы в `outputs/shared249/arrays`, `outputs/common250/arrays` и `outputs/corner251/arrays` уже подготовлены, пропустите следующий блок.

~~~powershell
foreach ($panel in 'shared249','common250','corner251') {
    foreach ($source in 'uci','bench','extra') {
        & $py -m "research.$panel.$source" --fetch
        if ($LASTEXITCODE) { throw "$panel $source inputs" }
    }
    & $py -m "research.$panel.data"
    if ($LASTEXITCODE) { throw "$panel arrays" }
}
~~~

В готовом выпуске повторите расчёт переноса и сверьте байты [transfer.jsonl](../../results/252/transfer.jsonl).

~~~powershell
& $py -m research.gate252.transfer --replay --workers $transferWorkers
if ($LASTEXITCODE) { throw '252 transfer replay' }
~~~

На 78 × 3 разрезах вычисляются три первые конфигурации, всего 702 подгонки за один проход без прогрева. У `axis` и `common` сверяются длины и хеши кривых, деревьев, валидационных и тестовых логитов с сохранёнными `shared` и `common` соответствующей серии. У `cycle` измеряются качество, структура и объяснения. Задачи этой ретроспективной панели не добавляются к 18 основным.

## Тесты

В копии выпуска после подготовки входов запустите

~~~powershell
$tests = (Get-ChildItem -Path 'tests/test_gate*252*.py' -File).FullName
if (-not $tests) { throw 'No tests found' }
$env:BOOSTPATHS_252_AUDIT = '1'
& $py -m pytest -q $tests
if ($LASTEXITCODE) { throw '252 tests' }
~~~

## Новая сборка со своими часами

Используйте **отдельную копию** с сохранёнными результатами до 251 включительно, без артефактов текущего запуска в `results/252` и без промежуточных замеров в `outputs/gate252`. Подготовьте данные 252 и массивы 249–251 по инструкции выше. Подготовку старых массивов можно отложить до этапа `transfer`. Исторические журналы нужны ещё до регистрации.

~~~powershell
New-Item -ItemType Directory -Force -Path 'results/252' | Out-Null
& $py -BS research/gate252/history.py --build
if ($LASTEXITCODE) { throw '252 history' }
& $py -m research.gate252.search --freeze
if ($LASTEXITCODE) { throw '252 protocol' }
& $py -m research.gate252.search --build --workers $searchWorkers
if ($LASTEXITCODE) { throw '252 double validation' }
& $py -m research.gate252.search --replay --workers $searchWorkers
if ($LASTEXITCODE) { throw '252 validation replay' }
& $py -m research.gate252.run --freeze
if ($LASTEXITCODE) { throw '252 decisions' }
& $py -m research.gate252.run --build --workers $runWorkers
if ($LASTEXITCODE) { throw '252 external measurements' }
& $py -m research.gate252.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '252 external replay' }
& $py -m research.gate252.transfer --build --workers $transferWorkers
if ($LASTEXITCODE) { throw '252 transfer' }
& $py -m research.gate252.transfer --replay --workers $transferWorkers
if ($LASTEXITCODE) { throw '252 transfer replay' }
foreach ($stage in 'tables','demo','geometry') {
    & $py -BS -m "research.gate252.$stage" --build
    if ($LASTEXITCODE) { throw "$stage build" }
    & $py -BS -m "research.gate252.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

Первая команда сборки создаёт [history.csv](../../results/252/history.csv). [Search](search.py) с `--freeze` фиксирует код, историю, задачи и сетки. Один вызов с `--build` проводит **два прохода** поиска и сверяет рассчитанные траектории перед записью [журнала валидации](../../results/252/validation.jsonl). [Run](run.py) с `--freeze` закрепляет решения по этим измерениям. Этап `run --build` создаёт [внешний журнал](../../results/252/evaluations.jsonl). При прерывании до записи основного журнала повторите соответствующую команду `search --build` или `run --build` с прежним числом процессов. Для завершённой стадии предусмотрен `--replay`.

Новые замеры CPU изменяют байты журналов. Даже при точном совпадении всех отдельных прогнозов может измениться число доступных попыток, состав смеси или выбор победителя. Для собственной сборки используйте сверку её журналов, таблиц и страниц. Общая проверка `verify.py`, исходные контрольные суммы и числа из рукописи относятся к опубликованному запуску.

## Как читать сравнение

На каждом разрезе у CycleBoost, CatBoost, LightGBM и XGBoost по шесть настроек в [заданном порядке](search.py). У шести контрольных вариантов по одной. На один проход получается 540 заданий и 1 620 траекторий без прогрева. У бустингов предел 1 536 шагов и ранняя остановка после 50 шагов без строгого улучшения. Берётся первый минимум валидационной Log Loss. Внешняя оценка использует модель с этой длиной, без объединения обучения с валидацией.

[Общий лимит CPU](budget.py) равен максимальной стоимости первых двух попыток среди четырёх основных участников на данном разрезе. Стоимость завершённого префикса — максимум из двух замеров суммарного процессорного времени этого префикса после прогрева. Включены обучение, валидация и получение валидационных прогнозов. Не включены подготовка данных, усреднение, внешние измерения, хеширование и объяснения. Это ретроспективное ограничение по двум замерам. Для него сначала выполняются все шесть попыток, затем каждому участнику засчитывается самый длинный допустимый префикс.

| Основное семейство | Что сравнивается с каждой из трёх библиотек |
|---|---|
| `first` | Первые настройки |
| `mean` | Средние логитов на доступных префиксах |
| `direct` | Среднее логитов CycleBoost в лимите против одной лучшей на валидации настройки библиотеки в лимите |
| `avgfull` | Средние логитов всех шести настроек |

Знак разности потерь берётся для CycleBoost минус соперник. Сначала усредняются потери по тестовым строкам каждого фолда, затем по трём фолдам и поровну по 18 задачам. Один голос даёт одна задача. Для совместного положительного вывода [план](plan.md) требует успеха во всех четырёх семействах. По каждой паре нужны меньшая средняя Log Loss, строгое большинство побед и значение p двустороннего знакового теста после поправки Холма внутри тройки не выше 0,05. Доля полей для 90 % абсолютной массы вкладов должна быть не выше, а доля устойчивых знаковых троек при переносе до 10 % массы с фиксацией среднего опорного логита — не ниже, чем у соперника. Поправка на все 12 сравнений приведена дополнительно. Показатели объяснений описательные.

Контроли помогают различить механизм и цену выбора. `axis` оставляет только оси, `common` использует обычный выбор пары, `veto` меняет только допуск, `clip` меняет только величину скачков, `one` ограничивает бюджет уровня одним обменом. Ключу исследования `double` в публичном API соответствует `CycleBoost(mode="common", interaction=2.)`.

## Рукопись

[PDF CycleBoost](../../output/pdf/CycleBoost.pdf) собирается отдельно из [английской рукописи](theory.md). Для сверки оригинального PDF выполните

~~~powershell
uv run --no-project --python 3.13 --with "matplotlib==3.10.8" --with "reportlab==5.2.0" --with "pypdf==7.4.2" python research/gate252/paper.py
if ($LASTEXITCODE) { throw '252 paper' }
~~~

Для первичной генерации в отдельной копии добавьте `--build` после `paper.py`. Изменение измерений само по себе не обновляет текст рукописи.
