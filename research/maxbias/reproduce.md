# Воспроизведение опыта 061

[Выводы](README.md) · [План](plan.md) · [Данные](novel.md) · [Результаты по источникам](tasks.csv) · [Манифест](../../results/061/manifest.json)

Команды приведены для PowerShell в корне распакованного v0.42.0 или копии репозитория на этом теге. Не включайте оптимизацию Python с флагом -O, она отключает часть проверок.

## Сверка публикации без сети и обучения

~~~powershell
python -B research/maxbias/release.py
~~~

Достаточно стандартной библиотеки Python 3.13. Скрипт проверяет контрольные суммы исследовательских файлов, версии замороженных исходников и совпадение сокращённой таблицы выпуска с фильтром полной таблицы. Для текста CRLF преобразуется в LF, PNG хешируются как есть. Отдельный файл SHA256SUMS.txt на странице релиза относится к байтам ZIP. Сверка манифеста проверяет целостность, численный анализ проверяется далее.

## Окружение и пересчёт таблиц

Использованы Windows, Python 3.13.1 и [замороженные зависимости](../../env/regularization/uv.lock). NumPy 2.3.2, SciPy 1.15.2, pandas 3.1.2, scikit-learn 1.8.0, Numba 0.67.0, CatBoost 1.2.10 и стандартный LightGBM 4.7.0. Контрольная сумма загруженной библиотеки LightGBM приведена в [competitors_inputs.json](competitors_inputs.json).

~~~powershell
uv sync --project env/regularization --python 3.13.1 --frozen
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/maxbias'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& $py -B -m pytest -q tests/test_direction.py tests/test_direction_oracle.py tests/test_symmetric.py tests/test_symmetric_oracle.py tests/test_strong_factorial.py tests/test_search.py tests/test_maxbias.py tests/test_maxbias_oracle.py
& $py -B "$d/orbit.py"
& $py -B "$d/simulation.py" --check
& $py -B "$d/sim_calibrate.py" --check
& $py -B "$d/novel.py"
& $py -B "$d/analysis.py" --check
& $py -B "$d/verify.py"
~~~

Первые четыре проверки после установки не требуют загрузки UCI. Последние три работают с реальными данными. Первое обращение загружает файлы по URL из загрузчиков. Локальные каталоги — outputs/maxbias-uci для новых источников, outputs/holdout-data и outputs/random-data для прежних задач разработки. Если контрольные суммы не совпадают, расчёт прекращается. Описания и лицензии новых источников приведены в [novel.md](novel.md), контрольные суммы в [novel_sources.json](novel_sources.json). Для разработки также используются [план 054](../../experiments/054.json) и [архив 060](../budget/reproduce.md). Первичные строки и веса предобученной модели не включены в выпуск.

Скрипт [analysis.py](analysis.py) восстанавливает ключи делений по данным, сверяет хеши обучения, теста и внутренних блоков для всех методов, сопоставляет FB с архивом и пересчитывает таблицы. Скрипт [verify.py](verify.py) дополнительно сверяет числовые тождества, вложенность выборок и оба главных интервала через scipy.stats.ttest_rel, затем независимо перебирает все 4096 наборов знаков.

## Повторное обучение и чтение результатов

~~~powershell
& $py -B "$d/verify.py" --refit 6
& $py -B "$d/verify.py" --refit 6 --all
~~~

Первая команда выполняет повтор номер 0 на всех источниках. Вторая выполняет все повторы. Проверяются результаты собственных моделей, CatBoost, LightGBM и Extra Trees. Время исключено из численного сравнения, относительный допуск равен 1e-10, абсолютный 1e-11. TabPFN запускается отдельно. Изменения библиотек, процессора или числа потоков могут повлиять на воспроизводимость.

| Файл | Строк | Единица |
|---|---:|---|
| [new.csv](new.csv) | 864 | 12 задач × 6 повторов × 2 размера × 6 вариантов метода |
| [competitors.csv](competitors.csv) | 576 | Те же деления × 4 соперника |
| [pfn.csv](pfn.csv) | 144 | Те же деления × 1 предобученная модель |
| [development.csv](development.csv) | 1 008 | 42 задачи × 4 повтора × 6 вариантов метода |
| [simulation_runs.csv](simulation_runs.csv) | 192 | 3 закона × 64 независимые истории |
| [simulation_trace.csv](simulation_trace.csv) | 1 920 | 10 срезов каждой истории |
| [sim_cal_runs.csv](sim_cal_runs.csv) | 768 | 192 истории × 4 метода в дополнительной проверке калибровки |

Для таблиц с режимом null используйте pandas.read_csv с keep_default_na=False и na_values=[""]. Столбец B обозначает число меток. Поля raw_loss и loss дают потери до и после калибровки. В [effects.csv](effects.csv) разность вычислена в порядке имён term. Для двух строк с primary=True используйте границы low975 и high975, для вторичных сравнений low и high. Признак shared=1 означает повторное использование идентичного результата в варианте с постоянным профилем. Нулевая длительность такой строки не входит в оценку времени Max или FB.

Для записи новых результатов используйте отдельную рабочую копию. При наличии входных CSV движки продолжают прерванные вычисления с проверкой метаданных. Для полного пересчёта в новой копии предварительно отложите в отдельный каталог new.csv, development.csv, competitors.csv и, если нужен повтор TabPFN, pfn.csv. Сохраните исходные файлы выпуска для сверки. Команды без --check могут записать новые таблицы и рисунки.

~~~powershell
& $py -B "$d/study.py" new --workers 5
& $py -B "$d/study.py" development --workers 5
& $py -B "$d/study.py" competitors --workers 5
& $py -B "$d/simulation.py" --workers 3
& $py -B "$d/sim_calibrate.py" --workers 4
~~~

## Отдельное окружение TabPFN-3.5

Использована модель **TabPFN-3.5, Prior Labs GmbH, 2026** в исследовательском режиме. [Карточка модели](https://huggingface.co/Prior-Labs/tabpfn_3_5) и [лицензия правообладателя](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) определяют допустимое использование весов. Для повторения этой части нужна совместимая GPU с CUDA. Для анализа опубликованных метрик веса не требуются.

~~~powershell
uv venv outputs/pfn061 --python 3.13
$tp = 'outputs/pfn061/Scripts/python.exe'
uv pip install --python $tp 'torch==2.9.1+cu128' --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python $tp -r "$d/pfn_requirements.txt"
$rev = '06bf2ba35c80a92a3b9abb436b99cf49e7a0365e'
$name = 'tabpfn-v3.5-20260909.safetensors'
Invoke-WebRequest -Uri "https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/$rev/$name" -OutFile "outputs/pfn061/$name"
& $tp -B "$d/pfn.py"
~~~

[Код](pfn.py) проверяет SHA-256 весов до подгонки. В [метаданных](pfn_inputs.json) записаны точная ревизия, версии и GPU. Расчёт выполняется локально на тех же строках четырьмя участниками ансамбля. Публикуются агрегированные метрики без прогнозов по объектам. Если оборудование отличается от записанного, повтор выполняйте с пустой таблицей результатов, то есть при отсутствии pfn.csv в рабочей копии. Для сопоставления объединяйте строки по task, repeat, B и сверяйте хеши делений и три поля raw_loss, raw_brier, raw_auc.

После подготовки всех входов или с исходным pfn.csv выполните в основном окружении следующие команды.

~~~powershell
& $py -B "$d/analysis.py"
& $py -B "$d/figures.py"
& $py -B "$d/verify.py"
~~~

## Минимальный пример

~~~python
import numpy as np
from boostpaths.maxbias import MaxBiasBoost

rng = np.random.default_rng(42)
x = rng.normal(size=(144, 5))
y = (x[:128, 0] * x[:128, 1] + rng.normal(size=128) > 0).astype(int)
model = MaxBiasBoost(seed=42).fit(x[:128], y)
probability = model.predict_proba(x[128:])[:, 1]
print(probability[:3])
print(model.trace_[0, 0])
~~~

Одна строка трассировки соответствует одному уровню. В столбцах хранятся максимум FB, оценка смещения, вес уровня, число допустимых кандидатов и стандартная ошибка Монте-Карло. При нуле допустимых кандидатов уровень пропущен. Для воспроизведения сравнений с фиксированными разбиениями используйте [study.py](study.py).
