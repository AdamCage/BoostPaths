# Проверка и продолжение запуска c01

[Журнал](STATUS.md) · [Машинное состояние](state.json) · [Границы исследования](PROTOCOL.md) · [Контроль выпуска](CONFIRM.md) · [Технический аудит](reviews/engine.md) · [Установка и минимальный пример](API.md)

Сначала определите задачу. Автономная проверка не пишет новые результаты и не требует сырых таблиц. Smoke создаёт собственную временную папку. Повтор фиксированного решения использует исходные роли. Новая гонка по времени — отдельное воспроизведение с другими замерами. Не запускайте её поверх опубликованных журналов.

## Окружения

Команды далее для PowerShell из корня. Для автономной сверки достаточно зависимостей основного пакета. В свежей копии с uv достаточно первой группы команд. Для локального архива при отсутствии сети возьмите уже установленное окружение с этими зависимостями. При запуске из архива ожидаются исходники и env/regularization/uv.lock, каталог .git не требуется.

~~~powershell
uv sync --frozen --python 3.13
$verify = '.venv/Scripts/python.exe'
& $verify -B -m research.consolidation.verify
~~~

Можно добавить full --wheel и путь к загруженному файлу после имени модуля verify. Проверка пересобирает статистику во временном каталоге, включая ранги, срезы и сравнения. Проверяются карточки, связи, квитанции, полный состав проигравших попыток, статусы, SHA-256, согласованность решений и версия поставки. Метрики фолдов — минимальная опубликованная единица проверки. Для повторного получения их из исходных логитов нужны непубликуемые строки. Контрольные суммы выявляют расхождения с зарегистрированным состоянием. Они не доказывают независимость эксперимента.

В новом окружении для исследований установите зафиксированные зависимости без редактирования старого lock. В рабочем запуске использован существующий env/regularization/.venv с редактируемым импортом из src. На Windows у Python 3.13.1 доступны и полномасштабное сравнение, и установка классификатора. Проверьте версии перед стартом, включая семена и настройки параллелизма в [манифесте](candidates.json).

~~~powershell
$work = 'outputs/consolidation/tools'
New-Item -ItemType Directory -Force -Path $work | Out-Null
uv venv --python 3.13 "$work/eval"
$py = "$work/eval/Scripts/python.exe"
uv export --project env/regularization --frozen --no-dev --no-emit-project --no-emit-package boostpaths --output-file "$work/eval.txt"
uv pip install --python $py --require-hashes -r "$work/eval.txt"
uv pip install --python $py --no-deps --editable .
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
function Invoke-ConsolidationStep {
    param([string]$Module)
    & $py -B -X utf8 -u -m "research.consolidation.$Module" @args
    if ($LASTEXITCODE -ne 0) { throw "Failed $Module" }
}
~~~

При использовании уже готовой среды достаточно присвоить $py значение env/regularization/.venv/Scripts/python.exe и определить функцию. Для получения ролей D с Parquet и H с Excel использован второй интерпретатор python 3.13 с NumPy 2.3.2, pandas 2.3.2, scikit-learn 1.8.0, PyArrow 24.0.0, openpyxl 3.1.5. Среда моделирования использовала pandas 3.1.2. XGBoost 3.4.1 требует Python ≥3.12, поэтому для сравнения нужен диапазон 3.12–3.13. Метаданные Numba 0.67 допускают NumPy от 1.22 до 2.6 исключительно, SciPy 1.15.2 до 2.5 исключительно. Корневой пакет требует Python от 3.11 до 3.13 и NumPy 2.3.2. Проверен конкретный интерпретатор 3.13.1. CatBoost уже входит в корневые зависимости исторического CLI. LightGBM и XGBoost нужны только для сравнения. Прежние файлы версий env не менялись.

## Тестовый запуск

~~~powershell
Invoke-ConsolidationStep smoke
Invoke-ConsolidationStep verify_stats smoke
& $py -B -m pytest -q -p no:cacheprovider tests -k consolidation --ignore-glob=tests/test_branch*253.py
~~~

Smoke не скачивает данные. Временный запуск останавливается после двух заданий, повторная команда находит и сохраняет их квитанции, завершается на шести, затем выполняет блокировку, оценивание, независимую проверку и повтор. Пример [example.py](example.py) обучает публичный класс и загружает его в следующем интерпретаторе. Для исходного малого прогона сохранены предыдущие идентификаторы оценщика до добавления диагностических режимов в smoke/*_scoring.json. Текущий scoring.json соответствует поставляемому коду. Матрицы, решения и сводки smoke при переоценке совпали.

## Аудит и подготовка

Требуется полное дерево BoostPaths. Срез истории — 1288387b3f912e870755031c99523b1267759f14. Для инвентаризации нужны его теги и [снимок метаданных GitHub](../../results/consolidation/c01/releases.tsv). Проверка в готовой версии возможна командой verify sources. inventory, registry, families и screen заново пишут производные представления. При новой инвентаризации используйте копию со срезом архивных путей до добавления разделов 266 в README и OVERVIEW. Старые кэши доступны по адресам из карточек источников в [D](PROTOCOL.md), [S и H](EXTERNAL.md). Сохраняйте исходные файлы в ожидаемых историческими загрузчиками каталогах. Их хеши проверяются до использования. Если снимок поставщика изменился, старую проверку на нём проводить нельзя.

~~~powershell
Invoke-ConsolidationStep inventory
Invoke-ConsolidationStep registry
Invoke-ConsolidationStep families
Invoke-ConsolidationStep reuse
Invoke-ConsolidationStep screen
Invoke-ConsolidationStep reviews.challenge
Invoke-ConsolidationStep verify sources
python -X utf8 -m research.consolidation.data
Invoke-ConsolidationStep selection_data
Invoke-ConsolidationStep io_parity D
Invoke-ConsolidationStep io_parity S
~~~

Манифесты ролей D.json и S.json и локальные файлы ролей создаются независимо от прогнозов. Для D соблюсти порядок скачивания и подготовки [259](../relay259/data.md) и [263](../external263/data.md). Для S нужны кэши [UCI](../common250/uci.md) и [extra](../common250/extra.md). Доступ к данным регулируют поставщики. Предиктор получает train и valid, затем query из outputs/consolidation/c01/roles2. Ответы в vault читает только оценщик после полной блокировки. Для заново воспроизведённых исходных ролей достаточно публичных решений и следующей команды, даже без локального кэша старых моделей.

~~~powershell
Invoke-ConsolidationStep replay D --task banknote
Invoke-ConsolidationStep replay D --method catboost --take 1
~~~

Команда replay без фильтров повторяет выбранные профили на всей панели, не сверяет секунды и проверяет хеши выходов. Нужна та же численная среда. В исходной папке с индивидуальными lock и receipt также работает engine D replay --workers 2 --take 1 с допуском логитов 1e-9. Не рассчитывайте на повторяемость времени процессора и победителя при заново проведённом поиске.

## Новый полный расчёт

В запущенном расчёте всегда проверяйте состояние до возобновления. Второй пул одновременно на тот же набор задач не запускать. Если локальный каталог содержит незавершённое задание с готовым lock, повторная команда использует уже выбранные профили. Повреждение готовой квитанции, входа или выхода требует выяснить причину. Изменять пороги или удалять проигравшие попытки нельзя. Файлы неизменяемы при конфликте, а не только после отправки в GitHub.

Для новой гонки используйте **другую рабочую копию** и другой каталог outputs. Перенесите опубликованный results/consolidation/c01 в папку эталона только в новой копии, скопируйте обратно неизменные исходные материалы аудита и регистрации H, но не измеренные времена, решения, протоколы финалистов и результаты оценивания. Внутренний идентификатор c01 сохраняется для совпадения путей. Новый запуск даёт новые времена и манифесты. Если они приводят к другому C, код этого релиза проверяет порт зафиксированного победителя исходной гонки. Публикация нового решения потребовала бы отдельной сверки переноса и свежих внешних данных.

~~~powershell
Invoke-ConsolidationStep pilot
Invoke-ConsolidationStep design
Invoke-ConsolidationStep confirmation_data register
Invoke-ConsolidationStep engine D freeze
Invoke-ConsolidationStep transfer freeze
Invoke-ConsolidationStep engine D status
Invoke-ConsolidationStep engine D full --workers 12
Invoke-ConsolidationStep engine D close
Invoke-ConsolidationStep reviews.engine_checks --roles --complete --query
Invoke-ConsolidationStep score D
~~~

Полный режим выполняет последовательность fit → запись индивидуального lock → predict. При раздельной работе используйте engine D fit, engine D lock и engine D predict вместо full, затем close. Повтор full пропускает только готовые проверенные задания. Старт проверки текущего состояния — [STATUS.md](STATUS.md) и [state.json](state.json). Список процессов в журнале исторический. Для уменьшения потребления памяти уменьшайте --workers, не меняя профиль. У раннего 070 велика память на задачах с десятками тысяч строк. Измерения относятся к запущенной машине. В журнале пилота два отказа временного режима Pursuit на gas ожидаемы. Приёмка fixture обязательна для всех.

## Диагностики

Каждый план фиксируется до подгонки. Скрипты читают свои роли D и работают независимо. Проверка на синтетике не увеличивает число голосов. В исходном прогоне прогнозы диагностики получались параллельно с общим турниром. Оценивание отделено до закрытия прогнозов.

~~~powershell
foreach ($m in 'trajectory','interactions','field_refit') {
    Invoke-ConsolidationStep $m freeze
    Invoke-ConsolidationStep $m fit --jobs 2
    Invoke-ConsolidationStep $m lock
    Invoke-ConsolidationStep $m predict
    Invoke-ConsolidationStep $m verify --replay
    Invoke-ConsolidationStep mechanism_checks $m
}
foreach ($m in 'tree_controls','cohort_controls') {
    Invoke-ConsolidationStep $m freeze
    Invoke-ConsolidationStep $m run --jobs 2
    Invoke-ConsolidationStep $m verify --replay
}
Invoke-ConsolidationStep leaves --write
Invoke-ConsolidationStep factorial freeze
Invoke-ConsolidationStep factorial run --workers 4
Invoke-ConsolidationStep factorial verify
Invoke-ConsolidationStep maxbias_control freeze
Invoke-ConsolidationStep maxbias_control run
Invoke-ConsolidationStep maxbias_control verify
foreach ($step in 'freeze','fit','lock','predict','verify') {
    Invoke-ConsolidationStep catboost_guard $step
}
$diag = 'factorial','trajectory','tree_controls','interactions','field_refit','cohort_controls','maxbias_control','catboost_guard'
foreach ($m in $diag) { Invoke-ConsolidationStep score D --diagnostic $m }
Invoke-ConsolidationStep factorial_stats
Invoke-ConsolidationStep tree_controls_stats
Invoke-ConsolidationStep cohort_controls_stats
~~~

## Перенос, отбор и поставка

Команды ниже сохраняют привязку к решению [D](../../results/consolidation/c01/D/C.json). Если U совпадает с C, одного повтора достаточно. При различии требуются также parity U freeze и parity U run с реализацией U перед её регистрацией.

~~~powershell
Invoke-ConsolidationStep parity C freeze
Invoke-ConsolidationStep parity C run --workers 5
Invoke-ConsolidationStep parity C check
Invoke-ConsolidationStep transfer run
Invoke-ConsolidationStep verify transfer
Invoke-ConsolidationStep finalists S register
Invoke-ConsolidationStep finalists S freeze
Invoke-ConsolidationStep finalists S full --workers 3
Invoke-ConsolidationStep finalists S close
Invoke-ConsolidationStep score S
Invoke-ConsolidationStep finalists S decide
Invoke-ConsolidationStep distribution prepare
Invoke-ConsolidationStep distribution build
Invoke-ConsolidationStep distribution install
Invoke-ConsolidationStep distribution exercise
Invoke-ConsolidationStep smoke --record
~~~

Сборка использует список файлов из Git в срезе и новый каталог consolidated. Временная папка вне checkout содержит два окружения. В clean на Python с -I проверяются импорт, fit, новая загрузка и исторический CLI. В test загружается тот же wheel и сравниваются библиотеки. Здесь не требуется PYTHONPATH. Нельзя переопределять победителя по H.

~~~powershell
Invoke-ConsolidationStep distribution external register
python -X utf8 -m research.consolidation.confirmation_data materialize
Invoke-ConsolidationStep group_audit
Invoke-ConsolidationStep population H
Invoke-ConsolidationStep distribution external freeze
Invoke-ConsolidationStep distribution external full --workers 3
Invoke-ConsolidationStep distribution external close
Invoke-ConsolidationStep score H
Invoke-ConsolidationStep distribution external decide
Invoke-ConsolidationStep benchmarks D S H
Invoke-ConsolidationStep factorial_bridge
Invoke-ConsolidationStep reviews.effects
Invoke-ConsolidationStep reviews.sensitivity --check
Invoke-ConsolidationStep report --include D @diag S H
node research/consolidation/report_check.js
Invoke-ConsolidationStep verify_stats smoke D @diag S H
~~~

На исходной машине для повторения решений H из отдельных lock предусмотрена команда distribution external replay --workers 2. Команда score D --report перестраивает статистические сводки из folds.csv без доступа к меткам. Для H при воспроизведении нельзя заменять изменившиеся выгрузки под старым хешем, а на открытых ответах нельзя заново регистрировать подтверждение. Возможность верификации без данных от этого не зависит.

## Что выполнено в c01

[Первичный журнал тестов](../../results/consolidation/c01/historic_tests.log) · [Результат по каждому историческому тесту](../../results/consolidation/c01/historic_tests.csv) · [Новые проверки](../../results/consolidation/c01/consolidation_tests.log) · [Остановка и продолжение](../../results/consolidation/c01/smoke_e2e.json) · [Версии clean](../../results/consolidation/c01/clean_environment.json) · [Версии test](../../results/consolidation/c01/test_environment.json)

1. Сначала исторический набор, без незакоммиченных файлов 253 и без новых исследований. Из 6 635 узлов прошли 6 437 и пропущены 198. По сохранённым ID выполнены все 198 в дополнительных окружениях. В том числе PyArrow — 1, две сборки LightGBM — 17 и 22, два явных аудита — 6, проверки локальных архивов — 152. В таблице отдельно указаны первый статус, пакет повтора и конечный статус. Это совокупность запусков. Одного универсального окружения для исторических расширений нет. Опубликованные логи раннего прохода сохраняют исходные сообщения о пропусках.
2. Дополнительно 139 новых тестов прошли в среде турнира. Среди них преднамеренные подмены квитанций и решения, потеря проигравшей попытки, неверная цена, смешение групп и будущего, повреждение модели, неподдерживаемая версия, перестановка полей, сравнение Шепли с полным перебором подстановок. Локальная проверка smoke остановилась на 2 из 6 заданий, без изменения первых квитанций дошла до 6, переобучила выбранные варианты и сверила выходы. На поставке отдельно запускались fit и read с изоляцией -I в разных процессах.
3. [Точность переноса](../../results/consolidation/c01/C.parity.csv) рассчитана при фиксированных решениях, пять параллельных процессов, по одному численному потоку. На D нет расхождений на 99 фолдах. Дополнительно независимо повторены все 114 заданий D для banknote, один CatBoost на credit и все десять выбранных подгонок 262 на S. Вне исходного окружения через test/Scripts/python -B -m research.consolidation.replay H --method weave262 повторены все 16 решений H из установленной поставки. Хеши выходов совпали. Вспомогательный контроль чувствительности и 210 контрастов проверены отдельными программами.
4. После подготовки H обнаружена граница строгой сверки io_parity. Команда io_parity H останавливается на проверке буквальной идентичности групп у capital275. [Отдельная диагностика](group_audit.py) до обучения проверила все 16 пар train и valid. Матрицы, классы, ответы, маски остановки и калибровки совпали, объединения не пересекли границы ролей. Публичный класс соединяет одинаковые профили внутри роли, включая несколько дней capital275 и plnwater. [Таблица сверки](../../results/consolidation/c01/H.group_audit.csv) показывает оба числа групп. В калибровке capital275 это 68 связанных групп вместо 69 дней, эффективная масса 67,056 вместо 69. У plnwater калибровочная масса осталась 56,985. Строгого тождества всех служебных кодов H нет. В испытание вошёл исходный неизменённый wheel. Прогноз исторического адаптера вместо поставки не использовался.
5. Воспроизведение исторических расширений требует полных кэшей и собранных локальных библиотек. Для узлов batch=lgb-path и trace-lgb в разных процессах указывайте соответствующий каталог outputs/lgb-path или outputs/trace-lgb через PYTHONPATH. Их нельзя использовать при проверке установленной поставки. Для optins нужны переменные BOOSTPATHS_071_AUDIT и BOOSTPATHS_161_AUDIT со значением 1. Для cache_checks тот же шаблон с номерами 072, 074, 078, 088, 092, 100, 102, 107, 118, 131, 143, 243–252. Используйте отдельную оболочку со значениями только на время тестирования. Команда ниже формирует аргументы pytest для выбранного пакета из уже опубликованного журнала. Укажите нужное окружение в $py.

~~~powershell
$batch='cache_checks'
$nodes = Import-Csv results/consolidation/c01/historic_tests.csv |
    Where-Object batch -eq $batch | Select-Object -ExpandProperty node
& $py -B -X utf8 -m pytest -q -p no:cacheprovider @nodes
~~~

6. Для сверки указателей первичных карточек с байтами исходного коммита выполнена verify sources. Потребуется история git с объектом среза. Обычная verify full работает с опубликованными хешами без Git. Структурный тест report_check.js использует локальный Node.js 22, исполняет встроенный скрипт HTML с имитацией элементов документа и перебирает настройки. Вёрстку в произвольном браузере этот тест не проверяет.
