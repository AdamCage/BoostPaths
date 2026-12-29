# 068. Проверка и воспроизведение

[Ведомость](../../results/068/manifest.json) · [Восемь контрастов](../../results/068/effects.csv) · [Точки измерений](external_curve.csv.gz) · [Параметры запуска](external_run.json) · [Реализация и пример](../explore067/reproduce.md)

Исходное окружение Windows, Python 3.13.1 и CatBoost 1.2.10. Для получателя архива нужна отдельная копия ревизии 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb с распакованным дополнением 068 в корне. Для уже подготовленного рабочего каталога повторная распаковка не нужна. Файлы установленных библиотек и сырые данные в архив не входят. Зафиксированное [окружение](../../env/regularization/uv.lock) устанавливается командой `uv sync --frozen --project env/regularization`.

## Проверить результаты без загрузки данных

Из корня проекта в PowerShell. Первый сценарий работает на стандартной библиотеке, даже без установленных научных пакетов. Он сверяет хеши, восстанавливает состав ансамблей и основные оценки из журнала. Не добавлять флаг --build при проверке, он создаёт эталон заново. Для остальных команд нужна среда проекта. Самостоятельная реализация [crosscheck68.py](crosscheck68.py) пользуется стандартной библиотекой и распределением Стьюдента SciPy и не импортирует реализацию обучения или агрегации.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/confirm068'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/confirm068;$PWD/research/explore067;$PWD/research/signal066;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -I -S -B "$d/verify.py"
& $py -B "$d/crosscheck68.py" external
& $py -B "$d/analysis68.py" external --check
& $py -B "$d/audit68.py" external --check
& $py -B "$d/decompose68.py" --check
& $py -B "$d/sensitivity68.py" --check
& $py -B "$d/uncertainty68.py" --check
& $py -B "$d/isolate68.py" external --check
& $py -B "$d/slots68.py" --check
& $py -B "$d/figures68.py" --check
~~~

Проверка картинок побайтовая, зависит также от шрифтов и графического окружения. Для пересборки HTML с локальной навигацией, MathML и встроенными PNG используется `uv run --no-project --with pypandoc-binary==1.17 python -B research/confirm068/reader068.py`.

## Воспроизвести прогнозы с теми же семенами

Нужны исходные снимки по манифестам [academic](academic_sources.csv), [bench](bench_sources.csv), [civic](civic_sources.csv), [world](world_sources.csv) и [резерву](../explore067/source.md). При отсутствии файла загрузчик может обратиться к первичному поставщику. Часть муниципальных выгрузок и расписание NFL обновляются. При отличии SHA-256 исходный эксперимент на новом снимке невоспроизводим. Нельзя менять эталон для устранения расхождения. Сведения об условиях использования приведены в отчётах по источникам. Для набора dresses нужна распаковка RAR, в этой среде использовался системный tar.exe с поддержкой RAR.

~~~powershell
& $py -B "$d/panel68.py"
& $py -B "$d/academic_check.py"
& $py -B "$d/bench_test.py"
& $py -B "$d/civic_check.py"
& $py -B "$d/world68.py"
& $py -B "$d/replay_budget68.py" --tag external --all --workers 20
& $py -B "$d/target68.py" --check
& $py -B "$d/case68.py" --check
~~~

Флаг --prior у panel68.py дополнительно требует прежние 67 таблиц пилота. Для проверки пересечения разрешений в civic_check.py нужен прежний локальный camperm. [Повторная сборка](replay_budget68.py) берёт номера попыток и семена из журналов и сравнивает хеши внешних логитов каждой точки, включая константы и отброшенные попытки. Параллельно сравниваются альтернативные пути из [диагностики](slots68.py). Метки теста используются для оценки уже готовых прогнозов. Хеши сами по себе не позволяют восстановить индивидуальные прогнозы.

## Новый замер времени

Проводить в отдельной копии с пустым outputs/confirm068/external. Команда `& $py -B "$d/budget68.py" external --workers 20` записывает новый журнал и параметры в папку исследования. При перезапуске уже сохранённые задания проверяются и повторно используются. Затем применяются команды анализа без --check, для isolate68.py можно задать --workers 6. Для слотов требуется повторная сборка всех точек. Файлы с проверенными таблицами результатов в этой копии нужно хранить отдельно от нового замера. Изменения числа готовых моделей при новом запуске ожидаемы. Число срабатываний специального шага и даже соответствующие задачи могут измениться. Сценарии target68.py и case68.py относятся к конкретному наблюдению этой серии.

## Тесты алгоритмов

Проверено 288 тестов модулей, контролей и компонент 067. Они дополняют сверку фактических траекторий.

~~~powershell
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py tests/test_signalpair.py tests/test_validated_kernel.py tests/test_blendpair.py research/explore067/linear_test.py research/explore067/target_test.py research/explore067/marginal_test.py
~~~
