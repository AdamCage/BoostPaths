# Как проверить и повторить 070

[Ведомость файлов](../../results/070/manifest.json) · [Пять контрастов](../../results/070/effects.csv) · [Реальный журнал](transfer_curve.csv.gz) · [Симуляции](laws_curve.csv.gz) · [Проверка версии](version70.py)

Исходная среда Windows, Python 3.13.1 и CatBoost 1.2.10. Для получателя архива нужна отдельная копия ревизии `062eb8c9df727ad5f7f4643dbc7d24247ebd6deb`, поверх неё распаковать дополнение 070 в корень. Рабочий каталог с готовой серией уже содержит эти материалы. Сырые снимки и установленные зависимости не включены. Окружение научных библиотек — `uv sync --frozen --project env/regularization` по [файлу версий](../../env/regularization/uv.lock).

## Проверить сохранённые результаты

Команды в PowerShell из корня проекта. Для первой проверки достаточно стандартной библиотеки Python. Если используется системный интерпретатор, заменить значение переменной `$py` на его путь. Флаг `--build` создаёт эталон заново, при проверке его не включают.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/renew070'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/renew070;$PWD/research/policy069;$PWD/research/confirm068;$PWD/research/explore067;$PWD/research/signal066;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -B -I -S "$d/verify.py"
~~~

Сценарий сверяет хеши, последовательности попыток, границы затрат, состав итоговых ансамблей и основные оценки из журнала. Проверка целостности не доказывает правильность методики. [Вторая реализация](crosscheck70.py) пересчитывает контрасты по первичным строкам, не импортируя код обучения и сводок. Для неё требуется SciPy. В ходе отладки её проверка числа побед поначалу сравнивала разности строго с нулём. Две разности в срезе Off с одинаковым числом членов были меньше допуска. После согласования с исходным правилом ничьей $|\Delta|\le10^{-12}$ результаты совпали. Основные оценки и прогнозы не менялись.

~~~powershell
& $py -B "$d/crosscheck70.py" transfer
& $py -B "$d/pilot70.py" --check
foreach ($tag in @('transfer', 'laws')) {
    & $py -B "$d/analysis70.py" $tag --check
    & $py -B "$d/audit70.py" $tag --check
    & $py -B "$d/replay70.py" $tag --check
}
& $py -B "$d/laws_check.py"
& $py -B "$d/sampling70.py" --check
& $py -B "$d/recovery70.py" --check
& $py -B "$d/nested_stats.py" --check
& $py -B "$d/units_check.py"
& $py -B "$d/bridge_stats.py" --check
& $py -B "$d/figures70.py" --check
~~~

Проверка рисунков побайтовая, зависит от графической среды и шрифтов. Построение отчёта — `uv run --no-project --with pypandoc-binary==1.17 python -B research/renew070/reader070.py`. В HTML встроены рисунки и MathML. Для перехода к исходным файлам сохранять расположение каталогов.

## Повторное обучение

Для реальных таблиц и пилота нужны исходные снимки по [описанию 069](../policy069/reproduce.md) и [реестру](units_sources.csv). Первичные загрузчики могут обращаться к источникам. У изменившегося источника контрольная сумма будет другой. Файлы текущих версий нельзя молча подставлять в старый опыт. Для dresses нужна распаковка RAR. Синтетическая панель воспроизводится без исходных CSV.

~~~powershell
& $py -B "$d/pilot70.py" --check --rebuild --workers 6
& $py -B "$d/replay70.py" transfer --workers 24
& $py -B "$d/replay70.py" laws --workers 24
& $py -B "$d/recovery70.py" --check --extract --workers 6
~~~

При таком повторе используется число членов из фактического замера. Воспроизведены хеши 59 672 и 15 546 контрольных точек логитов, включая константы и отброшенные попытки. Расхождение с прочитанными из журналов метриками равно нулю. Дополнительно 15 417 и 3 812 сверок с контролями на общих префиксах дали максимальные расхождения логитов не более $3{,}56\cdot10^{-15}$. Эти сверки могут включать последнюю попытку контроля вне лимита. Она не попадает в его итоговый прогноз. Повторный запуск без `--check` пересоздаёт таблицы `*_fixed.csv` и `*_slopes.csv`. Сценарии проверки данных, вложенной опоры и старых разбиений описаны отдельно в разделах [источники](units.md), [вложенность](nested.md) и [сопоставление](bridge.md).

## Новый замер и изменения кода

В отдельной копии с пустыми `outputs/renew070/transfer` и `outputs/renew070/laws` запустить `& $py -B "$d/budget70.py" transfer --workers 20`, затем ту же команду с `laws`. Сценарий переиспользует уже готовые задания, сверяя их подписи. Анализ и аудит запускаются без `--check`. Хранить новые журналы отдельно от проверенной версии. Число членов в лимите CPU может меняться от запуска к запуску. Прежние и новые кэши смешивать нельзя.

Оба измерения выполнены при подписи `c0cb83958e258b9aa3d8e557a2267d086c7c9f5dabe3a59f965e10189659935f`. После измерений исправлена ошибка округления в дополнительном правиле odds. При нулевой разности логитов положительный вес порядка $10^{-15}$ мог запустить лишнюю подгонку. В [поиске](../../src/boostpaths/pursuit_search.py) добавлен точный нулевой результат для нулевого радиуса. Рабочее правило strict и раньше возвращало нулевой вес. [Проверка](version70.py) восстанавливает подписанный вариант исключением этой вставки. Повтор 12 864 строк пилота и всех контрольных точек обоих таймеров выполнен на исправленном коде. В обеих сериях предупреждение L-BFGS-B о завершении ABNORMAL запускало штатное уточнение [калибровки](../../src/boostpaths/direction.py). Стоимость учтена, строки сохранены.

## Регрессия

Выполнены 355 тестов, включая [35 новых](../../tests/test_pursuitpair.py). Проверки включают изоляцию меток при получении исходных прогнозов блоков, совпадение классической основы с Off, отказ от полной подгонки при нулевом весе и отдельный случай округления odds.

~~~powershell
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py tests/test_signalpair.py tests/test_validated_kernel.py tests/test_blendpair.py research/explore067/linear_test.py research/explore067/target_test.py research/explore067/marginal_test.py tests/test_probepair.py tests/test_pursuitpair.py
~~~
