# Как воспроизвести 069

[Ведомость файлов](../../results/069/manifest.json) · [Основные контрасты](../../results/069/effects.csv) · [Реальный журнал](transfer_curve.csv.gz) · [Контролируемый журнал](sim_curve.csv.gz) · [Исходники на момент измерений](version69.py)

Для получателя архива нужна отдельная копия ревизии `062eb8c9df727ad5f7f4643dbc7d24247ebd6deb`. Распаковать дополнение 069 в её корень. Рабочий каталог с готовой серией уже содержит эти файлы. Сырые снимки и установленные зависимости не распространяются. Среда измерений — Windows, Python 3.13.1 и CatBoost 1.2.10. Для научных пакетов используется `uv sync --frozen --project env/regularization` и [файл версий](../../env/regularization/uv.lock). Все команды ниже запускаются из корня проекта в PowerShell.

## Проверить архивные результаты

Первый сценарий проверки использует только стандартную библиотеку Python. В нём сверяются хеши, исходные версии, комплектность точек, отбор прогнозов по лимитам и контрасты с восемью соперниками. Флаг `--build` создаёт эталон заново, для проверки его не добавляют. Остальные команды используют окружение проекта. [Независимый пересчёт](crosscheck69.py) проверяет агрегацию и интервалы по журналу.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/policy069'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/policy069;$PWD/research/confirm068;$PWD/research/explore067;$PWD/research/signal066;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -I -S -B "$d/verify.py"
& $py -B "$d/crosscheck69.py" transfer
& $py -B "$d/analysis69.py" transfer --check
& $py -B "$d/audit69.py" transfer --check
& $py -B "$d/decompose69.py" --check
& $py -B "$d/limits69.py" --check
& $py -B "$d/pilot69.py" --check
& $py -B "$d/control69.py" --check
& $py -B "$d/sim69.py" --check
& $py -B "$d/repeat69.py" transfer --check
& $py -B "$d/repeat69.py" sim --check
& $py -B "$d/binary69.py" --check
& $py -B "$d/fold_check.py" --check
& $py -B "$d/branch69.py" --check
& $py -B "$d/figures69.py" --check
~~~

Последняя проверка побайтовая, зависит от шрифтов и графического окружения. HTML строится командой `uv run --no-project --with pypandoc-binary==1.17 python -B research/policy069/reader069.py`. Графики встроены, ссылки на таблицы и код рассчитаны на сохранение структуры каталогов.

## Повторить обучения и прогнозы

Нужны исходные снимки 066–068 по [описанию 068](../confirm068/reproduce.md) и [описанию 067](../explore067/reproduce.md). Загрузчики могут обращаться к поставщику. При изменении исходника сверка хеша обнаружит расхождение. Новая версия источника требует нового опыта. Для проверки всей серии нужны также пилотные задачи. При обработке dresses в исходной среде использовался системный tar.exe с поддержкой RAR.

~~~powershell
& $py -B "$d/data69.py"
& $py -B "$d/inject69.py"
& $py -B "$d/inject_check.py"
& $py -B "$d/repeat69.py" transfer --workers 24
& $py -B "$d/repeat69.py" sim --workers 24
& $py -B "$d/control69.py" --check --rebuild --workers 8
& $py -B "$d/binary69.py" --check --rebuild
& $py -B "$d/slid69.py" --check
~~~

[Повторный расчёт](repeat69.py) использует фактическое количество членов каждой модели. Проверены хеши всех 65 076 и 34 845 последовательных прогнозов, включая константы и отброшенные попытки. Максимальное расхождение пересчитанных метрик с прочитанными из журналов равно нулю. Дополнительно выполнены 15 515 и 8 244 сверки альтернатив на общих семенах. Сохраняются [реальные](transfer_replay.csv) и [контролируемые](sim_replay.csv) итоги. Хеши не восстанавливают индивидуальные прогнозы. При полном повторе диагностические сводки `*_fixed.csv` формируются заново.

Независимые ветви содержат свои команды для [единичного вмешательства](branch.md), [вариации блоков](fold.md) и [пространственной проверки](geo.md). В этих опытах разные единицы измерения и источники неопределённости.

## Новый замер CPU

Использовать отдельную копию без кэшей `outputs/policy069/transfer` и `outputs/policy069/sim`. Программы сохраняют задания и продолжают прерванный расчёт. Работа с архивом без такой копии может изменить эталонные журналы. Пилот заново строится командой `& $py -B "$d/pilot69.py" --workers 10`. Перед новым таймером проверить совпадение таблицы выбора. Далее

~~~powershell
& $py -B "$d/budget69.py" transfer --workers 20
& $py -B "$d/analysis69.py" transfer
& $py -B "$d/audit69.py" transfer
& $py -B "$d/decompose69.py"
& $py -B "$d/sim69.py" --workers 20
~~~

Новый замер не обязан воспроизводить число принятых моделей и подпись архивного опыта. Проверка `verify.py` рассчитана на архивный результат. Новый журнал нужно хранить отдельно. При прогреве, реализации таймера и числе параллельных задач возможны систематические различия. Предупреждение `L-BFGS-B: ABNORMAL` в [калибровке](../../src/boostpaths/direction.py) при обоих испытаниях запускало предусмотренное уточнение. Его стоимость учтена, строки сохранены.

## Какие файлы менялись

После импорта рабочими процессами реального таймера внесены изменения в двух модулях. Уточнены строки документации, добавлено объявление бинарной классификации для scikit-learn и исправлен отдельный вызов `Decision.weight("off")`. В самом классификаторе режим Off и до исправления завершался до вызова этого метода. Код расчёта проверяемых прогнозов не изменялся. Контролируемый таймер использовал уточнённый интерфейс.

После обоих замеров исправлена проверка чтения CSV пилота. У сводной таблицы pandas имя оси столбцов `law` теряется в CSV, теперь отключена проверка имени оси при сохранённой проверке значений. Чтение контролируемого журнала принимает также проверенную подпись исходного запуска. Прежние файлы сохранены в [initial_api.json](initial_api.json) и [initial_checks.json](initial_checks.json). [Проверяющий сценарий](version69.py) восстанавливает обе цепочки хешей и проверяет точные изменения текста. Новые версии повторно воспроизвели архивные прогнозы.

## Тесты

В проверке с предупреждениями как ошибками прошли 320 тестов, включая 32 теста нового классификатора. В неё входят проверки решений, режима Off, границ блоков, детерминизма и прежних компонентов.

~~~powershell
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py tests/test_signalpair.py tests/test_validated_kernel.py tests/test_blendpair.py research/explore067/linear_test.py research/explore067/target_test.py research/explore067/marginal_test.py tests/test_probepair.py
~~~
