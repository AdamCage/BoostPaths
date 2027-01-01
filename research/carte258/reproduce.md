# 258. Воспроизведение проверки LoomBoost на CARTE

## Проверка готовых результатов

Из корня архива или репозитория запустите Python 3.13 без сторонних пакетов

~~~powershell
python -BS research/carte258/verify.py
~~~

Проверяются протокол, код, хеши, размеры групп и пересечения, 900 валидационных кривых, правила выбора, сохранённые результаты сверки вкладов и повторного запуска, арифметика итоговых таблиц и заключения. Для повторного расчёта прогнозов нужны данные и окружения ниже. Записи источников, кодированные матрицы, прогнозы по объектам и обученные модели в выпуск не входят.

## Окружения и данные

Исходный расчёт выполнен на Windows x86-64 с Python 3.13.1 при подготовке и Python 3.13 при обучении. Для разбора Parquet отдельно нужны PyArrow, pandas, NumPy и SciPy. Проверьте [происхождение и условия](audit.md) и [правила разделения](sources.md). Загрузка обращается к пяти файлам конкретной ревизии CARTE и сверяет SHA-256 перед чтением. Пример для PowerShell и uv

~~~powershell
# Python 3.13.1, pyarrow 24.0.0, numpy 2.3.2, pandas 2.3.2, scipy 1.15.2, pytest 8.4.2
python -B -m research.carte258.prepare --fetch
python -B -m research.carte258.prepare --check
python -B -m pytest -q tests/test_carte258_prepare.py
uv sync --project env/regularization --frozen --python 3.13
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$tests = (Get-ChildItem tests -Filter 'test_carte258*.py' | Where-Object Name -ne 'test_carte258_prepare.py').FullName
& $py -m pytest -q $tests
~~~

Подготовка сохраняет в outputs/carte258 только локальные файлы. Сверка заново вычисляет группировки, преобразования и сравнивает байты всех 45 массивов и метаданных. Один из тестов независимо восстанавливает ранги категорий и медианы. Модели используют закреплённое окружение с CatBoost 1.2.10, LightGBM 4.7.0 и XGBoost 3.4.1.

## Повторное обучение на опубликованных решениях

~~~powershell
& $py -m research.carte258.run replay --workers 16
& $py -BS -m research.carte258.tables
& $py -m research.carte258.shift --check
~~~

Этот режим не читает кеш обученных путей. Полный цикл с нуля включает 900 обучений, сверку с опубликованными решениями, внешнюю оценку и сравнение с журналом. При несовпадении скрипт останавливается. Точные хеши численных вычислений могут зависеть от платформы. Число рабочих процессов можно уменьшить.

## Независимый запуск с новыми замерами

В отдельной копии без готовой results/258 и кеша outputs/carte258 после подготовки данных запустите приведённые команды до команды replay. Тесты test_carte258_ledger.py проверяют готовый выпуск и требуют предварительной сборки таблиц. Проверяйте код завершения каждой стадии.

~~~powershell
& $py -m research.carte258.run freeze
& $py -m research.carte258.run select --workers 16
& $py -m research.carte258.run score --workers 16
~~~

Затем выполните replay и сборку таблиц из предыдущего блока. Для создания дополнительной таблицы shift.csv выполните последнюю команду без --check. Стадии select и score можно продолжить с локальных промежуточных результатов при совпадении хешей протокола и решений. Из-за времени CPU изменятся файлы validation.jsonl и decisions.json. Верификатор выпуска сверяет опубликованные хеши, для новых запусков сравнивайте численные столбцы таблиц без CPU и байты evaluations.jsonl.

## Английский отчёт

~~~powershell
uv run --no-project --python 3.13 --with "reportlab==5.0.1" python research/carte258/paper.py
~~~

Без ключа команда сверяет воспроизводимость опубликованного PDF. Ключ --build пересобирает файл. Текст отчёта относится к опубликованным числам.
