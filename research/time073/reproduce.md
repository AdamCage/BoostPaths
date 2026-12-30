# Проверка и воспроизведение серий 071–075

Команды PowerShell из корня проекта. Для просмотра достаточно открыть [локальный HTML](../../results/074/BoostPaths-071-074.html) в браузере. Страница работает без сети. Значения по отдельным задачам и интервалы по панелям доступны также в каталогах [071](../../results/071), [072](../../results/072), [073](../../results/073).

## Аудит готовых результатов

Достаточно стандартной библиотеки Python 3.13 для независимого пересчёта средних Log Loss, побед, относительных изменений и чувствительности к удалению одного источника. Проверяются размеры журналов, парность и контрольные суммы. Вторая команда заново строит HTML в памяти и сравнивает его с сохранённым.

~~~powershell
python research/time073/verify.py
python research/time073/viewer.py --check
~~~

Расчёт всех интервалов и проверка синтетических панелей используют [зафиксированное окружение](../../env/regularization/uv.lock). Исходный запуск на Windows с Python 3.13.1 и Intel Core i7-14700KF. CatBoost 1.2.10, LightGBM 4.7.0, XGBoost 3.4.1, NumPy 2.3.2, Numba 0.67.0, SciPy 1.15.2, scikit-learn 1.8.0. Время CPU включает подбор и полную подгонку. Прогрев Numba, подготовка исходных таблиц и применение модели к внешнему тесту не входят в обучение. Прогноз измерялся отдельно. Параллельность между заданиями влияет на измеренные затраты.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'

& $py -m research.hybrid071.analyze 071
& $py -m research.hybrid071.analyze 072
& $py -m research.hybrid071.laws --check
& $py -m research.sparse072.laws --check
& $py -m research.sparse072.shift
& $py -m research.time073.budget
& $py -m research.sparse072.sensitivity
& $py -m research.time073.pooled
& $py -m research.external074.run
& $py -m research.step075.trial --check
& $py -m pytest -q
~~~

Проверки архивов не требуют повторной подгонки. Они не подтверждают правильность кодирования меток и не гарантируют отсутствие систематической ошибки. Эти вопросы рассматриваются в описаниях [данных 071](../hybrid071/sources.md) и [панели 072](../sparse072/sources.md). Для тестов всех предыдущих серий могут требоваться старые локальные снимки и дополнительные компоненты.

## Повторное обучение

Сырые данные в результаты не входят. 071 использует зафиксированные публичные CSV. Для 072–073 нужны перечисленные в описании 072 снимки прежних опытов. Команда panel проверяет их и пересобирает численные матрицы. Чтобы воспроизвести 073 с сохранённым количеством членов для всех ансамблей, используйте режим replay. Он сравнивает хеши вероятностей и все три внешние метрики первой модели и ансамбля. Точный машинный хеш может зависеть от оборудования и численных библиотек.

~~~powershell
& $py -m research.sparse072.panel
$env:BOOSTPATHS_071_AUDIT = '1'
$env:BOOSTPATHS_072_AUDIT = '1'
$env:BOOSTPATHS_074_AUDIT = '1'
& $py -m pytest -q tests/test_hybrid071_data.py tests/test_sparse072_panel.py tests/test_external074_panel.py
& $py -m research.time073.budget --replay all --workers 14
& $py -m research.external074.run --replay --workers 14
~~~

Для быстрой проверки вместо all можно передать названия задач, например sonar и cars04. При воспроизведении фиксированного числа членов новый потолок CPU служит только диагностикой. Длительности при новом замере не обязаны совпадать.

### Перестроить архивы

Ниже приведены команды для **отдельной рабочей копии с пустыми кэшами обучения**. Режимы build заменяют опубликованные таблицы. Для нового замера без изменения исходных данных подходят пустые каталоги outputs/hybrid071/runs, outputs/sparse072/pilot, outputs/sparse072/transfer, outputs/sparse072/challenge и outputs/time073. Прерывание допускает продолжение на том же коде. Кэш 073 не защищён от смены версии, поэтому не смешивайте разные замеры и старые файлы.

~~~powershell
& $py -m research.hybrid071.run development --workers 11
& $py -m research.hybrid071.run external --workers 8
& $py -m research.hybrid071.analyze 071 --build
& $py -m research.hybrid071.laws --workers 5
& $py -m research.hybrid071.explain --workers 4

& $py -m research.sparse072.run pilot --workers 11
& $py -m research.sparse072.run transfer --workers 13
& $py -m research.hybrid071.analyze 072 --build
& $py -m research.sparse072.shift --build --workers 9
& $py -m research.sparse072.laws --workers 4
& $py -m research.sparse072.explain --workers 4

& $py -m research.time073.budget --build --workers 14
& $py -m research.sparse072.sensitivity --build
& $py -m research.time073.pooled --build
& $py -m research.external074.run --build --workers 14
& $py -m research.step075.trial
& $py -m research.time073.viewer
& $py -m research.time073.verify --build
~~~

Приложение к 072 с 12 дополнительными задачами относится к повторному анализу после просмотра 071. Основной журнал 072 хранит пилот и перенос отдельно. В 073 и 074 первичные записи содержат затраты по каждому принятому члену и время последнего отклонённого обучения. В 074 нужен также пустой кэш outputs/external074/runs. При новом замере число законченных моделей и производные результаты могут измениться. Проверка нового манифеста устанавливает согласованность данной копии, но не воспроизводимость первоначального измерения времени.
