# CompactBoost. Воспроизведение 085–095

[Интерактивная сводка](../../results/090/CompactBoostSix.html) · [Первичная проверка 088](../../results/088/CompactBoost.html) · [Открытый код модели](../../src/boostpaths/compact_six.py) · [Черновик статьи](manuscript.md)

## Без сети и обучения

Из корня репозитория запустите в PowerShell. Три проверки используют только стандартную библиотеку Python 3.13 и материалы репозитория.

~~~powershell
python research/time073/verify.py
python research/fast076/verify.py
python research/compact085/verify.py
~~~

Последняя команда проверяет [контрольные суммы](../../results/095/manifest.json), результат подбора 085, соответствие пар данных 086, парность и число попыток 088, совпадение исходных путей с 090 и парные разности, пороги 091, соответствие 092 и 094 и выводы об объяснениях. Текстовые исходники, Markdown, HTML и неупакованные журналы для этой общей проверки нормализуются к LF. CSV и JSON в results сохраняют исходные байты. Контрольные суммы позволяют заметить изменения. Они не удостоверяют время записи или приоритет идеи.

## Окружение и пересчёт готовых таблиц

На машине эксперимента использованы Windows, Intel Core i7-14700KF, Python 3.13.1 и версии из [файла фиксации](../../env/regularization/uv.lock). Для создания окружения нужна сеть или заполненный кэш uv. Если окружение уже готово, первую команду можно пропустить. Установка в отдельное окружение не меняет зависимости прежних опытов.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'

& $py -m research.compact085.pilot
& $py -m research.compact085.pilot --follow
& $py -m research.compact085.pilot --threshold
& $py -m research.components086.run
& $py -m research.compact087.run
& $py -m research.holdout088.bench
& $py -m research.holdout088.report --check
& $py -m research.threshold089.run
& $py -m research.search090.run
& $py -m research.usage090.robustness
& $py -m research.usage090.report --check
& $py -m research.recovery091.run
& $py -m research.large092.run
& $py -m research.compact093.run
& $py -m research.full094.run
& $py -m research.matched095.run
~~~

Эти вызовы не обучают модели. В [086](../086.md) уточнён перечень зависимостей после добавления шестипутевого класса в 090. В 091 расчёт короткий и повторяет эксперимент на дискретных данных. [094](../094.md) содержит отдельный [протокол исправления порядка колонок CSV](../../results/094/report-fix.json) без изменения оценок. Общая проверка по опубликованным различиям восстанавливает обе версии исходников 086 и 094 до исправления и сверяет с исходными контрольными суммами.

## Повторное обучение

Понадобятся исходные публичные данные или локальный кэш в outputs. Реестры [071](../hybrid071/sources.md), [072](../sparse072/panel.py), [074](../external074/panel.py), [078](../validation078/panel.py), [088](../holdout088/sources.md) и [092](../large092/plan_data.md) описывают входы. Первая загрузка зависит от доступности исходных серверов. Использованные профили, уровни категорий, некоторые повторные наблюдения и выборки по источникам ограничены по правилам соответствующих опытов.

~~~powershell
& $py -m research.compact085.pilot --replay --workers 8
& $py -m research.compact085.pilot --follow --replay --workers 8
& $py -m research.compact085.pilot --threshold --replay --workers 8
& $py -m research.components086.run --replay --workers 8
& $py -m research.compact087.run --repeat --workers 4
& $py -m research.holdout088.bench --replay --workers 8
& $py -m research.threshold089.run --replay --workers 4
& $py -m research.search090.run --replay --workers 8
& $py -m research.usage090.verify --workers 6
& $py -m research.large092.run --replay --workers 8
& $py -m research.compact093.run --replay --workers 4
& $py -m research.full094.run --replay --workers 8
& $py -m research.matched095.run --replay --workers 8
~~~

Проверка **публичного класса** через `research.usage090.verify` независимо воспроизводит все 90 разбиений 090 с CompactBoostSix. Архив использует явные индексы внутренней проверки по группам числовых профилей. Для автоматической стратификации без групп передавать эти индексы не требуется, результаты могут отличаться. [Минимальный пример](../../README.md) показывает обучение и сумму вкладов. Для прямого повтора 090 на одной задаче используйте следующий код.

~~~python
from boostpaths.compact_six import CompactBoostSix
from research.holdout088 import panel
from research.validation078.bench import split

seed = 88011
X, y, X_test, y_test = panel.load_split("allstar", seed)
_, val = split(X, y, seed)
model = CompactBoostSix(random_state=seed).fit(X, y, validation_indices=val)
p = model.predict_proba(X_test)[:, 1]
base, contributions = model.explain(X_test, reference=X[0])
~~~

Оборудование, библиотеки и порядок вычислений могут менять хеши чисел с плавающей точкой. Время при повторе не сравнивается побитово. В 088 используется сохранённый состав ансамбля. Новый замер с перераспределением бюджета может дать другие результаты. Для нового исследования с изменённой процедурой выделите отдельный каталог и сохраните исходный протокол.

## Тесты с аудитом входов

~~~powershell
$env:BOOSTPATHS_071_AUDIT = '1'
$env:BOOSTPATHS_072_AUDIT = '1'
$env:BOOSTPATHS_074_AUDIT = '1'
$env:BOOSTPATHS_078_AUDIT = '1'
$env:BOOSTPATHS_088_AUDIT = '1'
$env:BOOSTPATHS_092_AUDIT = '1'
& $py -m pytest -q --tb=short
~~~
