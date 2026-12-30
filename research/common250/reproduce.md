# 250. Применение TemplateBoost и воспроизведение исследования

[План](plan.md) · [Модель](../../src/boostpaths/common_paths/model.py) · [Критерии](checks.md) · [Interaction Forests](forest.md) · [Сравнение](../../results/250/Review.html) · [Иллюстрация](../../results/250/Geometry.html) · [Рукопись](../../output/pdf/TemplateBoost.pdf)

Все команды выполняются в PowerShell из корня проекта. В каждом разделе предполагается, что предыдущая команда завершилась успешно.

| Цель | Что понадобится |
|---|---|
| Проверить журналы и готовые отчёты | Архив выпуска и Python 3.13 со стандартной библиотекой |
| Попробовать TemplateBoost | Окружение проекта и искусственные данные из примера ниже |
| Воспроизвести подгонки с исходными решениями | Окружение, исходные таблицы 250, нативная библиотека леса и архив выпуска |
| Проверить тождество реализаций на исходных строках 249 | Дополнительно массивы 249 |
| Получить собственные замеры CPU и пересчитать решения | Отдельная рабочая копия для новой сборки |

## Архив без обучения

Сохраните структуру каталогов и исходные байты файлов, включая код и материалы 243–250 и [манифест 242](../../results/242/manifest.json). Список входов [регистра 250](../../results/250/protocol.json) наследует зависимости из [регистра 249](../../results/249/protocol.json). Для единой проверки выпуска не требуются сеть, массивы, компилятор или нативная библиотека.

~~~powershell
python -BS research/common250/verify.py
if ($LASTEXITCODE) { throw '250 verification' }
~~~

Для раздельной диагностики доступны отдельные проверки.

~~~powershell
python -BS -m research.common250.identity
if ($LASTEXITCODE) { throw '250 implementation check' }
foreach ($stage in 'tables','demo','geometry') {
    python -BS -m "research.common250.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

[Identity](identity.py) сверяет 66 записей [identity.jsonl](../../results/250/identity.jsonl) с архивом 249 для режима `common`. Проверяются длина выбранной траектории, хеши деревьев, валидационной кривой и логитов на валидации и тесте. Для повторного получения этих чисел из исходных строк есть отдельный шаг ниже. Остальные команды сверяют таблицы и локальные страницы. Для просмотра страниц включите JavaScript в браузере.

## Окружение

Выпуск подготовлен для Windows x64, CPython 3.13.1 и [зафиксированных зависимостей](../../env/regularization/uv.lock). При наличии `uv` выполните

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
if ($LASTEXITCODE) { throw 'Environment setup' }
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
~~~

Сохраните переменные в текущем сеансе для всех следующих этапов. При ограниченной памяти уменьшите число рабочих процессов. Однопоточные настройки внутри каждого процесса оставьте в силе. На другой машине или с другой реализацией численных библиотек возможны отличия в последних битах и контрольных суммах.

## Пример на искусственных данных

Основная гипотеза касается **SharedBoost в режиме `common`** из исследования 249. В этой версии одно общее условие действует на всех разделяемых узлах уровня. Здесь тот же режим доступен в TemplateBoost для сверки. Конструктор `TemplateBoost()` по умолчанию использует режим `template` с ценой локальных изменений `edit_cost=2`. Это отдельный участник исследования.

Пример генерирует шесть числовых столбцов, два последних кодируют одно поле. Выбор числа деревьев происходит на валидации. Точные вклады для одной опоры восстанавливают логит в пространстве пяти исходных полей. Для получения вероятности сигмоида применяется к сумме опорного логита и всех вкладов.

~~~powershell
@'
import numpy as np
from boostpaths.common_paths import TemplateBoost

rng = np.random.default_rng(250011)
x = rng.normal(size=(2700, 6))
region = rng.integers(3, size=len(x))
x[:, 4] = region == 1
x[:, 5] = region == 2
pair = (x[:, 0] > 0) ^ (x[:, 1] > 0)
p = .10 + .55 * pair + .15 * (x[:, 2] > 0) + .10 * (region == 1)
y = (rng.random(len(x)) < p).astype(np.int64)
groups = np.array([0, 1, 2, 3, 4, 4])
z, ref = x[2500:2504], x[1]

for mode in ("common", "template"):
    model = TemplateBoost(mode=mode, n_estimators=96)
    model.fit(x[:2000], y[:2000], eval_set=(x[2000:2500], y[2000:2500]))
    assert model.n_estimators_ == 1 + np.argmin(model.validation_curve_)
    score = model.decision_function(z)
    prob = model.predict_proba(z)[:, 1]
    base, phi = model.explain(z, reference=ref, groups=groups)
    assert phi.shape == (4, 5)
    np.testing.assert_allclose(base, model.decision_function(ref[None])[0],
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(base + phi.sum(axis=1), score, rtol=0, atol=1e-10)
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(-score)), rtol=0, atol=1e-10)
    print(mode, model.n_estimators_, model.evaluated_)
    print(round(base, 6), phi[0].round(6), round(float(score[0]), 6))
    print(prob.round(6))
'@ | & $py -
if ($LASTEXITCODE) { throw 'TemplateBoost example' }
~~~

## Подготовка данных 250

Источники, контрольные суммы и ограничения описаны в карточках [UCI](uci.md), [R и TidyTuesday](bench.md) и [других сборов](extra.md). В панели 25 источников и 75 разрезов. Для каждого источника тестовые наблюдения остаются одинаковыми на трёх разрезах, меняется внутреннее разделение разработки.

~~~powershell
foreach ($source in 'uci','bench','extra') {
    & $py -m "research.common250.$source" --fetch
    if ($LASTEXITCODE) { throw "$source inputs" }
}
& $py -m research.common250.data
if ($LASTEXITCODE) { throw '250 arrays' }
~~~

Загрузчики забирают недостающие файлы и сверяют хеши. При готовом кэше в `outputs/common250/{uci,bench,extra}` опустите `--fetch`. [Подготовка](data.py) записывает массивы в `outputs/common250/arrays` и описание в `outputs/common250/meta.json`. Она проверяет конечные поля, обе метки и минимум 100 строк в каждой роли, отсутствие одинаковых полных профилей между ролями после перевода в binary32, различие внутренних разрезов и совпадение внешнего теста. При наличии протокола метаданные должны совпасть с ним.

## Сборка Interaction Forests

В архиве BoostPaths нет стороннего исходного кода или скомпилированной DLL. Для общего прогона и его повторения нужен C++17. В Windows удобнее запустить x64 Developer PowerShell со средствами Visual Studio для C++ и Windows SDK. Если `cl.exe` не находится в PATH, [загрузчик](native.py) попытается вызвать `pwsh`, найти Visual Studio через `vswhere.exe` и настроить среду x64.

~~~powershell
& $py -BS -m research.common250.native --fetch --build
if ($LASTEXITCODE) { throw 'Interaction Forests build' }
& $py -BS -m research.common250.native
if ($LASTEXITCODE -or -not (Test-Path -LiteralPath 'outputs/common250/native/interaction.dll')) {
    throw 'Interaction Forests DLL'
}
~~~

Скрипт получает [diversityForest 0.6.0 из CRAN](https://cran.r-project.org/src/contrib/Archive/diversityForest/diversityForest_0.6.0.tar.gz), проверяет SHA-256 `b00d9adfa3d0dd01ef8613122983c1755a924416dc13ad05e0f4455982820c64` и компилирует выбранные единицы трансляции вместе с [адаптером](forest.cpp). Установка R не требуется. Готовый архив можно положить в `outputs/common250/native/diversityForest_0.6.0.tar.gz` и убрать `--fetch`. Вне Windows предусмотрен компилятор `c++` и файл `interaction.so`, соответственно измените проверку имени.

Повторный `--build` заменяет библиотеку. Завершите сборку до запуска рабочих процессов. Без флагов модуль сверяет исходный архив и печатает хеш библиотеки, если она существует. Хеш исходников входит в протокол, хеш локальной библиотеки разделяет кэши подгонок. Отличия компилятора или стандартной библиотеки C++ могут повлиять на воспроизведение лесов. [Параметры и ограничения](forest.md) относятся к указанной версии ядра и адаптеру.

## Повтор со старыми решениями

Подготовьте массивы и библиотеку 250 в копии готового выпуска. Для этапа 250 достаточно сохранённого журнала тождества и зависимостей регистра. Повторять обучение на данных 249 для этого не нужно.

~~~powershell
& $py -m research.common250.search
if ($LASTEXITCODE) { throw '250 validation archive' }
& $py -m research.common250.run
if ($LASTEXITCODE) { throw '250 external archive' }
& $py -m research.common250.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '250 external replay' }
& $py -BS research/common250/verify.py
if ($LASTEXITCODE) { throw '250 verification' }
~~~

Первые две команды проверяют регистры и журналы. Внешний повтор заново строит все различные модели, которые выигрывали по валидации хотя бы на одном префиксе сетки. Для каждой сверяется валидационная запись до загрузки теста. Проверяются результаты внешних измерений с исключением показаний часов. Сохраняются исходные решения [decisions.json](../../results/250/decisions.json).

Если нужно воспроизвести **весь** поиск, включая проигравшие настройки и оба прохода, дополнительно выполните

~~~powershell
& $py -m research.common250.search --replay --workers $searchWorkers
if ($LASTEXITCODE) { throw '250 full validation replay' }
~~~

Для тестов с локальными данными, библиотекой и архивами выполните

~~~powershell
$tests = (Get-ChildItem -Path 'tests/test_common*250*.py' -File).FullName
$env:BOOSTPATHS_250_AUDIT = '1'
& $py -m pytest -q $tests
if ($LASTEXITCODE) { throw '250 tests' }
~~~

## Дополнительная сверка на предыдущей панели

Этот этап нужен для независимого восстановления `identity.jsonl` по исходным строкам [исследования 249](../shared249/reproduce.md). При наличии готовых массивов 249 можно сразу перейти к последней команде.

~~~powershell
foreach ($source in 'uci','bench','extra') {
    & $py -m "research.shared249.$source" --fetch
    if ($LASTEXITCODE) { throw "249 $source inputs" }
}
& $py -m research.shared249.data
if ($LASTEXITCODE) { throw '249 arrays' }
& $py -m research.common250.identity --replay
if ($LASTEXITCODE) { throw '250 common identity replay' }
~~~

Скрипт обучает `TemplateBoost(mode="common")` на 22 × 3 разрезах 249 с пулом из десяти процессов. Создаёт отсутствующий журнал или требует совпадения с существующим. Затем сравнивает его с результатами исходного SharedBoost. В оценку по 25 новым источникам эти подгонки не входят.

## Новая сборка со своими часами

Используйте **отдельную копию** с неизменными зависимостями до 249 включительно. В `results/250` оставьте только проверенный `identity.jsonl`. Начните с пустого кэша 250 и заново выполните подготовку данных и сборку библиотеки. Это исключает незаметное использование промежуточных замеров от предыдущего запуска.

~~~powershell
& $py -m research.common250.search --freeze
if ($LASTEXITCODE) { throw '250 protocol' }
& $py -m research.common250.search --build --workers $searchWorkers
if ($LASTEXITCODE) { throw '250 double validation' }
& $py -m research.common250.run --freeze
if ($LASTEXITCODE) { throw '250 decisions' }
& $py -m research.common250.run --build --workers $runWorkers
if ($LASTEXITCODE) { throw '250 external measurements' }
& $py -m research.common250.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '250 external replay' }
foreach ($stage in 'tables','demo','geometry') {
    & $py -BS -m "research.common250.$stage" --build
    if ($LASTEXITCODE) { throw "$stage build" }
    & $py -BS -m "research.common250.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

Первый `--freeze` фиксирует код, входы, настройки и правила. Один вызов [search](search.py) с `--build` проводит **оба прохода** и сверяет траектории. Второй `--freeze` фиксирует [журнал валидации](../../results/250/validation.jsonl), выбор по каждому правилу и файлы внешней оценки. [Run](run.py) записывает [внешние измерения](../../results/250/evaluations.jsonl). Если подгонки прервались до записи соответствующего журнала, повторите прерванную команду `--build`. Для завершённой стадии предусмотрен `--replay`.

Новые замеры меняют байты журналов и последующие хеши. Другая стоимость попыток способна изменить бюджет и итоговый выбор даже при одинаковых прогнозах всех кандидатов. Для своих измерений используйте проверки текущих журналов и сводок. Исходный манифест и числа из рукописи относятся к опубликованному запуску.

## Как читать сравнение

На одном разрезе 11 участников. В каждом проходе у четырёх бустингов по шесть настроек, у `iforest` три, у шести дополнительных контролей по одной. Итого 825 заданий и 2 475 траекторий на проход без учёта прогрева. У бустингов предел 1 536 шагов и ранняя остановка после 50 шагов без улучшения. `iforest` означает Interaction Forests, по 128 деревьев без ранней остановки. Для конечных логитов добавляется по половине голоса на класс.

| Правило | Доступные попытки |
|---|---|
| `first` | Первая настройка каждого участника |
| `cpu` | Общий лимит для `common`, CatBoost, LightGBM и XGBoost |
| `three` | Первые три настройки четырёх бустингов и леса |
| `full` | Все шесть настроек четырёх бустингов |
| `five` | Общий лимит, заново рассчитанный для пяти участников с учётом леса |
| `earlier`, `later` | Диагностика по одному из двух замеров для четырёх бустингов |

Для `cpu` и `five` стоимость префикса равна максимуму двух суммарных замеров `process_time_ns` после прогрева. Лимит на разрезе равен самой высокой стоимости первых двух попыток среди участников правила. Берётся самый длинный доступный префикс, в нём выбирается минимум валидационной Log Loss с приоритетом более ранней попытки. Бюджет применяется ретроспективно. В него входят обучение и валидация. Тестовые прогнозы и объяснения оплачиваются отдельно.

Во всех методах используется общая числовая кодировка. Для бустингов объяснения проверяются на 32 тестовых объектах с двумя наборами по четыре опоры. Для леса измеряются качество и расходы, показателей объяснений нет. Сравнение Log Loss усредняется сначала по строкам теста, затем по трём разрезам и поровну по источникам. Общий тест на трёх разрезах даёт один голос источника. Основное решение требует обеих семей сравнений `first` и `cpu` согласно [плану](plan.md).

## Рукопись

[PDF TemplateBoost](../../output/pdf/TemplateBoost.pdf) собирается отдельно из [английской рукописи](theory.md). Для сверки оригинального PDF в изолированном окружении выполните

~~~powershell
uv run --no-project --python 3.13 --with "matplotlib==3.10.8" --with "reportlab==5.2.0" --with "pypdf==7.4.2" python research/common250/paper.py
if ($LASTEXITCODE) { throw '250 paper' }
~~~

Для первичной генерации в отдельной копии добавьте `--build` после `paper.py`. Новые замеры сами по себе не обновляют текст рукописи.
