# 246. Как применить RelayBoost и воспроизвести сравнение

[Результаты](../246.md) · [План](plan.md) · [Условия оценки](checks.md) · [Рукопись](theory.md) · [PDF](../../output/pdf/RelayBoost.pdf)

Все команды выполняются из корня распакованного проекта. Для просмотра и проверки готового выпуска исходные выборки не нужны. Для повторного обучения сохраните журналы выпуска и загрузите исходные файлы по инструкции ниже. **Новые замеры CPU могут изменить бюджет, число доступных проб и выбранную модель.** Поэтому проверка с сохранёнными временами и новый эксперимент описаны отдельно.

## Прогноз и объяснение без установки библиотек

Откройте [Relay.html](../../results/246/Relay.html) локально в браузере с JavaScript. Страница содержит обученную модель для британских техосмотров MOT, два искусственных профиля и просмотр пути в дереве. В [Budget.html](../../results/246/Budget.html) можно выбрать одну из 11 задач, сдвинуть границу времени, сравнить лидеров и посмотреть все 12 проб. Обе страницы работают без подключения к сети.

Для расчёта из Python 3.13 достаточно стандартной библиотеки и [relay.json.gz](../../results/246/relay.json.gz). В примере `x` — объект, `ref` — опора.

~~~python
from math import exp
from research.capped246.portable import load, portable, explain

model = load()
x, ref = model["x"], model["ref"]
raw, relay, parts = portable(model, x)
assert abs(raw - model["prior"] - sum(parts)) < 1e-10
for score, (base, phi) in zip((raw, relay), explain(model, x, ref), strict=True):
    assert abs(score - base - sum(phi)) < 1e-10
    print(1 / (1 + exp(-score)), base, phi)
~~~

В [порядке входных полей MOT](mot.md) идут возраст в днях, показание счётчика как записано, объём двигателя, индикатор дизеля, день недели осмотра от 0 до 6 и месяц первого использования от 1 до 12. Положительный исход объединяет отказ `F` и исправление на месте `PRS`. Тест охватывает ноябрь и декабрь 2019 года.

`raw` и `relay` — логиты одной модели до и после поправки Relay. Три части `parts` описывают путь до первого парного условия с учётом корней, скачок на этом условии и оставшиеся скачки. `explain` перебирает все 64 коалиции шести полей. Для каждого варианта возвращаются логит опоры и шесть вкладов Шепли. Складываются именно логиты. Смена опоры может изменить вклады при том же прогнозе. Здесь сравниваются две версии победителя по бюджету **Relay**. При том же лимите без расходов на калибровку победителем Flat может оказаться другая конфигурация.

## Проверка готового архива

~~~powershell
python -BS research/capped246/verify.py
~~~

Проверка опирается на [первый регистр](../../results/246/protocol.json), [журнал подбора](../../results/246/search.jsonl), [зафиксированные решения](../../results/246/decisions.json) и [внешние оценки](../../results/246/evaluations.jsonl). На 11 задачах пять методов прошли по 12 проб. Архив хранит 660 кривых с двумя замерами CPU для каждой. По ним восстанавливаются первые минимумы, остановки, расходы и состав 205 заданий внешней оценки. В очередь вошли все разные модели, которые хотя бы раз лидировали по валидации. Для шести процедур на каждой задаче при общем бюджете проверяются также записи об объяснениях.

Можно проверить отдельные части выпуска.

~~~powershell
python -BS research/capped246/tables.py
python -BS research/capped246/labels.py
python -BS research/capped246/portable.py
python -BS research/capped246/demo.py
python -BS research/capped246/predictor.py
~~~

`tables.py` пересчитывает 11 таблиц CSV из журналов и сравнивает байты. `labels.py` отдельно восстанавливает [двенадцатую](../../results/246/labels.csv) по коэффициентам из [leverage.json](../../results/246/leverage.json) и совместным границам. Этот расчёт появился после фиксации плана. `portable.py` восстанавливает контрольную сумму структуры деревьев и проверяет аддитивность вкладов. Два последних скрипта сверяют страницы с их генераторами. Эти проверки подтверждают согласованность материалов. Для сверки прогнозов и вкладов с исходными строками требуется повтор обучения.

## Как читать результаты

- Основное сравнение — Flat против каждой из трёх библиотек CatBoost, LightGBM и XGBoost. Критерий требует меньшей средней внешней Log Loss и не менее 6 побед из 11 против каждой библиотеки. Ничья при абсолютной разности до `1e-12` включительно. У задач одинаковый вес. Для трёх двусторонних знаковых проверок применяется поправка Холма. Jump отключает парные условия. Сравнения с калибровкой, в том числе Relay, дополнительные.
- Одна проба ограничена 1 536 итерациями и 50 шагами без строгого улучшения. Берётся первый минимум валидационной Log Loss до калибровки. При равенстве сохраняется более ранняя проба. Валидация также используется для подгонки поправок. Деревья не переобучаются на объединении двух частей. Тестовая метрика относится к текущему лидеру, поэтому может ухудшаться с увеличением бюджета.
- Бюджет B у каждой задачи свой. Для каждого префикса берут большее из двух накопленных времён CPU процесса. B равен наибольшей цене первых трёх проб среди всех 11 процедур. При смене лидера у калиброванных вариантов включается цена поправки. Используется самый длинный префикс, завершённый к B, включая все совпавшие по времени события. Это ретроспективный срез полного подбора. Подготовка данных, прогрев, тестовые прогнозы и объяснения в лимит не входят.
- Два прохода измеряют один подбор на одном разрезе. Оценки устойчивости тройки признаков используют 32 тестовых объекта, четыре исходные и четыре резервные опоры. [Совместная проверка поправок и опор](joint.md) для Relay использует первые восемь объектов. Подробности численной проверки приведены в [описании сертификата](certificate.md).

## Среда и своя таблица

Для повторения использованы Windows, CPython 3.13.1 и версии из [uv.lock](../../env/regularization/uv.lock). Настройки PowerShell ниже действуют в текущем сеансе. Один рабочий процесс ведёт одну подгонку. Для JavaScript-тестов нужен Node.js, при его отсутствии эти тесты пропускаются.

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
if ($LASTEXITCODE) { throw '246 environment' }
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$tests = (Get-ChildItem -Path 'tests/test_capped*246*.py' -File).FullName
~~~

Пример [публичного класса](../../src/boostpaths/capped_paths/model.py) на искусственных данных с двумя классами. Последние 200 строк остаются вне `fit`.

~~~python
import numpy as np
from boostpaths.capped_paths import RelayBoost

rng = np.random.default_rng(246011)
x = rng.normal(size=(2000, 6))
pair = (x[:, 0] > 0) ^ (x[:, 1] > 0)
y = (rng.random(len(x)) < .15 + .45 * pair + .2 * (x[:, 2] > 0)).astype(int)
clf = RelayBoost(n_estimators=100, trials=3, calibration="relay")
clf.fit(x[:1800], y[:1800], validation_indices=np.arange(1400, 1800))
z = x[1800:1803]
print(clf.choice_ + 1, clf.n_estimators_, clf.predict_proba(z))
offset, parts, weights = clf.decompose(z)
base, phi = clf.explain(z, reference=x[0])
score = clf.decision_function(z)
np.testing.assert_allclose(offset + parts @ weights, score, rtol=0, atol=1e-10)
np.testing.assert_allclose(base + phi.sum(axis=1), score, rtol=0, atol=1e-10)
~~~

Требуются конечные числовые поля. Для временных и групповых данных задайте `validation_indices` относительно массива, переданного в `fit`. Без них разрез случайный. `trials` задаёт число первых конфигураций фиксированной сетки от 1 до 12. Класс не останавливает подбор по часам. Режимы `raw`, `global` и `relay` используют соответственно исходный Flat, общую поправку и поправку с учётом первого парного перехода. В примере лимит итераций уменьшен для быстрого запуска.

## Повтор из исходных данных с сохранёнными часами

Контрольные суммы, фильтры, разрезы и ограничения описаны в трёх карточках.

| Источники | Задачи | Каталог относительно `outputs/capped246/` |
|---|---|---|
| [Техосмотры DfT](mot.md) | `mot` | в корне, архив 2019 года около 1,11 ГБ плюс справочники |
| [Пять задач UCI](uci.md) | `fanrpm`, `metropt`, `pgcb`, `i94flow`, `ndvi` | `uci/` |
| [LIBSVM и три временных ряда](extra.md) | `ijcnn1`, `svmguide1`, `nba`, `txhousing`, `clarklake` | `extra/` |

Для первой загрузки нужен доступ к источникам. Уже имеющиеся файлы проверяются по SHA-256. При несовпадении проверьте версию у поставщика. Сырые строки в архив выпуска не входят.

~~~powershell
foreach ($source in 'mot','uci','extra') {
    & $py -m "research.capped246.$source" --fetch
    if ($LASTEXITCODE) { throw $source }
}
& $py -m research.capped246.data
if ($LASTEXITCODE) { throw '246 arrays' }
$env:BOOSTPATHS_246_AUDIT = '1'
& $py -m pytest -q @tests
if ($LASTEXITCODE) { throw '246 tests' }
~~~

`data` формирует массивы в `outputs/capped246/panels/`, проверяет разделение полных профилей даже после приведения к `float32` и сверяет хеши с протоколом. Тесты с `BOOSTPATHS_246_AUDIT=1` запускайте после загрузки архивов и подготовки массивов. В частности, [проверка публичного API](../../tests/test_capped_runner246.py) повторяет решения для `svmguide1`, `pgcb` и `nba`. При уже заполненном кэше можно пропустить цикл загрузки.

~~~powershell
$workers = 18
& $py -m research.capped246.search --replay --workers $workers
if ($LASTEXITCODE) { throw '246 search replay' }
& $py -m research.capped246.run --replay --workers $workers
if ($LASTEXITCODE) { throw '246 scoring replay' }
& $py -m research.capped246.labels --refit
if ($LASTEXITCODE) { throw '246 label geometry replay' }
& $py -m research.capped246.portable --refit
if ($LASTEXITCODE) { throw '246 MOT refit' }
python -BS research/capped246/verify.py
~~~

Число рабочих процессов можно уменьшить. У MOT более миллиона обучающих строк, одновременные подгонки требуют значительного объёма памяти. В [search](search.py) режим `--replay` выполняет один новый проход по 660 пробам и требует совпадения записей за исключением времени. В [run](run.py) он заново обучает 205 зафиксированных моделей и сверяет записи внешнего расчёта. `portable --refit` заново строит экспорт MOT, сверяет распакованную структуру и хеш прогноза на тесте, сопоставляет вклады модели и экспорта на искусственном примере. Численные расхождения из-за платформы или версий библиотек могут нарушить строгую проверку.

## Новый замер и первичная сборка

Выполняйте этот сценарий **в отдельной копии** с пустым `results/246/` и свежим `outputs/capped246/`. Оставьте предшествующие материалы проекта, включая `results/245/manifest.json`. Используйте настройку среды и цикл загрузки из предыдущих разделов. Для первичной регистрации нужны подготовленные массивы и `meta.json`. Однострочная команда ниже создаёт и то и другое.

~~~powershell
New-Item -ItemType Directory -Force -Path results/246 | Out-Null
& $py -c "from research.capped246 import data, ledger as l; l.save(l.CACHE/'meta.json', l.encode(data.materialize()))"
if ($LASTEXITCODE) { throw '246 initial arrays' }
$workers = 18
foreach ($stage in 'search','run') {
    & $py -m "research.capped246.$stage" --freeze
    if ($LASTEXITCODE) { throw "$stage freeze" }
    & $py -m "research.capped246.$stage" --build --workers $workers
    if ($LASTEXITCODE) { throw "$stage build" }
}
& $py -m research.capped246.run --replay --workers $workers
if ($LASTEXITCODE) { throw '246 scoring replay' }
& $py -m research.capped246.labels --geometry
if ($LASTEXITCODE) { throw '246 geometry' }
& $py -m research.capped246.labels --build
if ($LASTEXITCODE) { throw '246 label budgets' }
& $py -m research.capped246.portable --build
if ($LASTEXITCODE) { throw '246 MOT export' }
& $py -m research.capped246.labels --refit
if ($LASTEXITCODE) { throw '246 label geometry replay' }
& $py -m research.capped246.portable --refit
if ($LASTEXITCODE) { throw '246 MOT refit' }
foreach ($stage in 'tables','demo','predictor') {
    & $py -BS "research/capped246/$stage.py" --build
    if ($LASTEXITCODE) { throw "$stage build" }
}
~~~

**Один** вызов `search --build` выполняет оба прохода по 660 пробам. При возобновлении он использует кэш, привязанный к хешу протокола. `run --freeze` фиксирует решения до первой внешней оценки. В исходном запуске он зарегистрировал 205 заданий. Число лидировавших конфигураций определяется валидационными кривыми. Изменение только часов может изменить набор моделей для подробных объяснений и сравнения при B, сохранив прежний список всех лидеров. Для проверки новых результатов используйте команды без флагов тех же модулей. Контрольные суммы опубликованного выпуска к новому замеру не применяются.

## Рукопись

[Исходный текст](theory.md) и [генератор](paper.py) находятся в этой же папке. Для отдельной сверки [RelayBoost.pdf](../../output/pdf/RelayBoost.pdf) используйте изолированное окружение из корня проекта.

~~~powershell
uv run --no-project --python 3.13 --with "matplotlib==3.10.8" --with "reportlab==5.2.0" --with "pypdf==7.4.2" python research/capped246/paper.py
~~~

Для первичной сборки PDF добавьте `--build` в конец команды.
