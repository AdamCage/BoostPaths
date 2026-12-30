# 251. Применение CornerVote и воспроизведение исследования

[План](plan.md) · [Алгоритм](../../src/boostpaths/corner_paths/ensemble.py) · [Критерии](checks.md) · [Сравнение](../../results/251/Review.html) · [Иллюстрация](../../results/251/Transfer.html) · [Рукопись](../../output/pdf/CornerVote.pdf)

Все команды предназначены для PowerShell из корня проекта. Различайте три варианта воспроизведения.

| Цель | Что понадобится |
|---|---|
| Проверить байты готовых журналов, таблиц и отчётов | Архив выпуска и Python 3.13 со стандартной библиотекой |
| Заново обучить модели и проверить исходные решения | Архив, окружение и данные 251. Массивы 250 нужны только для повторного расчёта тождества |
| Получить собственные замеры CPU и пересчитать решения | Отдельная рабочая копия для новой сборки и заново подготовленные входы 251 |

Для примера CornerVote достаточно окружения и искусственных данных из инструкции.

## Готовый выпуск

Сохраните структуру каталогов и исходные байты, включая материалы 243–251 и [манифест 242](../../results/242/manifest.json). Список входов [регистра 251](../../results/251/protocol.json) наследует зависимости из [регистра 250](../../results/250/protocol.json). Для единой проверки выпуска не требуются сеть и массивы.

~~~powershell
python -BS research/corner251/verify.py
if ($LASTEXITCODE) { throw '251 verification' }
~~~

При необходимости проверьте отдельные части архива.

~~~powershell
python -BS -m research.corner251.identity
if ($LASTEXITCODE) { throw '251 identity' }
foreach ($stage in 'tables','demo','geometry') {
    python -BS -m "research.corner251.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

[Identity](identity.py) сверяет 75 записей [identity.jsonl](../../results/251/identity.jsonl) с архивом 250 для режима `corners`. Проверяются длина выбранной траектории и хеши деревьев, валидационной кривой и логитов на валидации и тесте. Остальные команды сверяют таблицы и локальные страницы. Оба HTML-отчёта можно открыть в браузере с JavaScript.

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

[CornerBoost](../../src/boostpaths/corner_paths/model.py) строит деревья с общей осью или выделением одного из четырёх квадрантов на уровне. [CornerVote](../../src/boostpaths/corner_paths/ensemble.py) обучает заданное число моделей в фиксированном порядке. В каждом случае сохраняется первый минимум валидационной Log Loss. При уже выбранных длинах [процедура интегрирования](../../src/boostpaths/corner_paths/vote.py) перераспределяет вес строк внутри класса и определяет, как часто выигрывает каждый кандидат. Полученные веса применяются к логитам.

Здесь в каждой из частей `fit` присутствуют оба класса, шесть столбцов кодируют пять исходных полей. Два индикатора последнего поля маскируются вместе. Вызов с четырьмя настройками демонстрирует API с фиксированной длиной поиска. Для общего лимита CPU в исследовании используются фактически доступные префиксы.

~~~powershell
@'
import numpy as np
from boostpaths.corner_paths import CornerVote

rng = np.random.default_rng(251011)
x = rng.normal(size=(2700, 6))
region = rng.integers(3, size=len(x))
x[:, 4] = region == 1
x[:, 5] = region == 2
pair = (x[:, 0] > 0) & (x[:, 1] > 0)
p = .10 + .55 * pair + .15 * (x[:, 2] > 0) + .10 * (region == 1)
y = (rng.random(len(x)) < p).astype(np.int64)
groups = np.array([0, 1, 2, 3, 4, 4])
z, ref = x[2500:2504], x[1]

model = CornerVote(trials=4, n_estimators=96, random_state=251011)
model.fit(x[:2000], y[:2000], eval_set=(x[2000:2500], y[2000:2500]))
assert all(m.n_estimators_ == 1 + np.argmin(m.validation_curve_)
           for m in model.models_)
w = model.weights_
assert len(w) == 4 and (w >= 0).all()
np.testing.assert_allclose(w.sum(), 1., rtol=0, atol=1e-10)
score = model.decision_function(z)
prob = model.predict_proba(z)[:, 1]
base, phi = model.explain(z, reference=ref, groups=groups)
assert phi.shape == (4, 5)
np.testing.assert_allclose(base, model.decision_function(ref[None])[0],
                           rtol=0, atol=1e-10)
np.testing.assert_allclose(base + phi.sum(axis=1), score, rtol=0, atol=1e-10)
np.testing.assert_allclose(prob, 1 / (1 + np.exp(-score)), rtol=0, atol=1e-10)
print(w.round(6), model.n_estimators_)
print(round(base, 6), phi[0].round(6), round(float(score[0]), 6))
print(prob.round(6))
'@ | & $py -
if ($LASTEXITCODE) { throw 'CornerVote example' }
~~~

В проектном окружении округлённые веса примера равны `[0.028024, 0.028189, 0.043143, 0.900643]`. Параметр `n_estimators` ограничивает длину каждой траектории. После обучения `n_estimators_` суммирует деревья кандидатов с положительными весами, в примере их 128. Проверяются точное восстановление логита объекта из логита опоры и групповых вкладов с допуском на округление, а также соответствие вероятности сигмоиде. Замена опоры меняет распределение вкладов при том же прогнозе.

## Данные 251

Карточки [первой группы](uci.md), [R и TidyTuesday](bench.md) и [дополнительных коллекций](extra.md) описывают источники, отбор, хеши и ограничения. Всего 31 источник и 93 разреза. У каждого источника один внешний тест, его строки и порядок совпадают во всех трёх разрезах. Меняется внутреннее разделение разработки.

~~~powershell
foreach ($source in 'uci','bench','extra') {
    & $py -m "research.corner251.$source" --fetch
    if ($LASTEXITCODE) { throw "$source inputs" }
}
& $py -m research.corner251.data
if ($LASTEXITCODE) { throw '251 arrays' }
~~~

Загрузчики получают недостающие файлы и сверяют хеши. При готовом кэше в `outputs/corner251/{uci,bench,extra}` опустите `--fetch`. [Подготовка](data.py) записывает массивы в `outputs/corner251/arrays` и описание в `outputs/corner251/meta.json`. Она проверяет конечные поля, обе метки и минимум 100 строк в каждой роли, отсутствие одинаковых полных профилей между ролями после перевода в binary32, различие внутренних разрезов и совпадение внешнего теста. При наличии протокола метаданные должны совпасть с ним.

## Повтор со старыми решениями

Подготовьте массивы 251 в копии готового выпуска. Для этапа 251 достаточно сохранённого журнала тождества и зависимостей регистра. Повторять обучение на данных 250 для этого не нужно.

~~~powershell
& $py -m research.corner251.search
if ($LASTEXITCODE) { throw '251 validation archive' }
& $py -m research.corner251.run
if ($LASTEXITCODE) { throw '251 external archive' }
& $py -m research.corner251.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '251 external replay' }
& $py -BS research/corner251/verify.py
if ($LASTEXITCODE) { throw '251 verification' }
~~~

Первые две команды проверяют регистры и журналы. Внешний повтор заново строит все траектории сетки, включая не получившие веса. Перед загрузкой теста сверяются валидационные записи, отчёты об интегрировании на каждом префиксе и отдельные результаты бутстрепа. Проверяются результаты внешних измерений с исключением показаний часов. Сохраняются исходные решения [decisions.json](../../results/251/decisions.json).

Для повторного выполнения обоих проходов самого поиска из исходных строк дополнительно выполните

~~~powershell
& $py -m research.corner251.search --replay --workers $searchWorkers
if ($LASTEXITCODE) { throw '251 full validation replay' }
~~~

Для тестов с локальными данными и архивами выполните

~~~powershell
$tests = (Get-ChildItem -Path 'tests/test_corner*251*.py' -File).FullName
$env:BOOSTPATHS_251_AUDIT = '1'
& $py -m pytest -q $tests
if ($LASTEXITCODE) { throw '251 tests' }
~~~

## Дополнительная сверка на предыдущей панели

Этот этап нужен для независимого восстановления `identity.jsonl` по исходным строкам [исследования 250](../common250/reproduce.md). При наличии готовых массивов 250 можно сразу перейти к последней команде.

~~~powershell
foreach ($source in 'uci','bench','extra') {
    & $py -m "research.common250.$source" --fetch
    if ($LASTEXITCODE) { throw "250 $source inputs" }
}
& $py -m research.common250.data
if ($LASTEXITCODE) { throw '250 arrays' }
& $py -m research.corner251.identity --replay
if ($LASTEXITCODE) { throw '251 corner identity replay' }
~~~

Скрипт обучает `CornerBoost()` на 25 × 3 разрезах 250 с пулом из десяти процессов. Создаёт отсутствующий журнал или требует совпадения с существующим. Затем сравнивает его с результатами `TemplateBoost(mode="corners")` из 250. В оценку на новой панели эти подгонки не входят.

## Новая сборка со своими часами

Используйте **отдельную копию** с неизменными зависимостями до 250 включительно. В `results/251` оставьте только проверенный `identity.jsonl`. Начните с пустого кэша 251 и заново выполните подготовку данных. Это исключает незаметное использование промежуточных замеров от предыдущего запуска.

~~~powershell
& $py -m research.corner251.search --freeze
if ($LASTEXITCODE) { throw '251 protocol' }
& $py -m research.corner251.search --build --workers $searchWorkers
if ($LASTEXITCODE) { throw '251 double validation' }
& $py -m research.corner251.search --replay --workers $searchWorkers
if ($LASTEXITCODE) { throw '251 validation replay' }
& $py -m research.corner251.run --freeze
if ($LASTEXITCODE) { throw '251 decisions' }
& $py -m research.corner251.run --build --workers $runWorkers
if ($LASTEXITCODE) { throw '251 external measurements' }
& $py -m research.corner251.run --replay --workers $runWorkers
if ($LASTEXITCODE) { throw '251 external replay' }
foreach ($stage in 'tables','demo','geometry') {
    & $py -BS -m "research.corner251.$stage" --build
    if ($LASTEXITCODE) { throw "$stage build" }
    & $py -BS -m "research.corner251.$stage"
    if ($LASTEXITCODE) { throw "$stage check" }
}
~~~

Первый `--freeze` фиксирует код, входы, настройки и правила. Один вызов [search](search.py) с `--build` проводит **оба прохода** и сверяет траектории. Второй `--freeze` фиксирует [журнал валидации](../../results/251/validation.jsonl), выбор по каждому правилу и файлы внешней оценки. [Run](run.py) записывает [внешние измерения](../../results/251/evaluations.jsonl). Если подгонки прервались до записи соответствующего журнала, повторите прерванную команду `--build`. Для завершённой стадии предусмотрен `--replay`.

Новые замеры меняют байты журналов и последующие хеши. Другая стоимость попыток способна изменить бюджет и итоговый выбор даже при одинаковых прогнозах всех кандидатов. Для своих измерений используйте проверки текущих журналов и сводок. Исходный манифест и числа из рукописи относятся к опубликованному запуску.

## Как читать результат

На каждом из 93 разрезов в [сетке](search.py) у CornerBoost, CatBoost, LightGBM и XGBoost по шесть настроек. У пяти контролей `common`, `shared`, `old`, `dry`, `legacy` по одной. Всего 837 заданий и 2 697 траекторий на один проход без учёта прогрева. У бустингов предел 1 536 шагов и ранняя остановка после 50 шагов без строгого улучшения. Валидационные строки используются для остановки и выбора модели. Перед внешней оценкой объединения с обучающими строками нет.

При [общем лимите CPU](budget.py) метод получает самый длинный допустимый префикс своей сетки. Сравнение ретроспективное. Стоимость префикса равна максимуму двух суммарных замеров `process_time_ns` после прогрева. Лимит на разрезе равен самой высокой стоимости первых двух попыток с интегрированием среди четырёх основных участников. В него входят обучение, валидация и получение валидационных прогнозов. У `vote` в стоимость включено вычисление весов после каждой попытки. У `best` этого расхода нет, поэтому доступное число настроек бывает больше. Подготовка данных, тестовые прогнозы, объяснения и диагностика бутстрепа в основной бюджет не входят.

| Семейство основных сравнений | Что проверяется |
|---|---|
| `first` | Первая настройка CornerBoost против первой настройки каждой библиотеки |
| `vote` | CornerVote против каждой библиотеки с тем же интегрированием при общем лимите |
| `direct` | CornerVote против выбора лучшей настройки каждой библиотеки по валидации (`best`) при общем лимите |

Положительный совместный вывод требует прохождения всех трёх семейств по [критериям плана](plan.md). В частности, требуются меньшая средняя Log Loss, строгое большинство побед и значимость знаковых тестов с поправкой Холма внутри каждой тройки. Отдельно проверяются доля полей для 90 % абсолютной массы вкладов и устойчивость состава и знаков тройки при переносе до 10 % массы с сохранением среднего опорного логита. Log Loss усредняется сначала по тестовым строкам, затем по трём разрезам и поровну по источникам. Один голос даёт один источник.

Для исследования механизма выбора сравните `vote` с `matched`, `mean` и `boot`. На одном доступном префиксе это соответственно победитель по исходной валидации, равномерное среднее логитов и частоты побед по 512 стратифицированным перевзвешиваниям. При фиксированных трёх и шести попытках доступны пары `three` и `threevote`, `full` и `fullvote`. Эти проверки дополняют основные сравнения.

## Рукопись

[PDF CornerVote](../../output/pdf/CornerVote.pdf) собирается отдельно из [английской рукописи](theory.md). Для сверки оригинального PDF в изолированном окружении выполните

~~~powershell
uv run --no-project --python 3.13 --with "matplotlib==3.10.8" --with "reportlab==5.2.0" --with "pypdf==7.4.2" python research/corner251/paper.py
if ($LASTEXITCODE) { throw '251 paper' }
~~~

Для первичной генерации в отдельной копии добавьте `--build` после `paper.py`. Новые замеры сами по себе не обновляют текст рукописи.
