# 065. API и проверка

[Классификатор](../../src/boostpaths/decisionpair.py) · [Локальный поиск](../../src/boostpaths/decision_kernel.py) · [Ведомость](../../results/065/manifest.json) · [Сводка](../../results/065/effects.csv)

## Первое обучение

~~~python
import numpy as np
from boostpaths.decisionpair import DecisionPairBoost

rng = np.random.default_rng(42)
x = rng.standard_normal((160, 128))
p = 1 / (1 + np.exp(-1.5 * np.sign(x[:, 0] * x[:, 1])))
y = (rng.random(160) < p).astype(int)
m = DecisionPairBoost(seed=17).fit(x[:128], y[:128])
print(m.policy_, m.permits_, m.repeat_count_, m.rho_)
print(m.predict_proba(x[128:])[:3, 1])
~~~

На исходной машине пример даёт auto, 42 разрешения, 42 фактических внеплановых предъявления, долю позднего прогноза 0. Первые вероятности 0,393199, 0,437722 и 0,426248. Нулевая доля позднего прогноза означает использование раннего Gate. Чтобы увидеть решения по шагам, доступны path.trace[:, 8] и path.trace[:, 9] у каждого элемента m.paths_ в режиме auto. Восьмой индекс хранит разрешение на текущий шаг, девятый — фактическое предъявление. Массив path.splits хранит победителей и пороги. Для перевода индексов в исходные столбцы есть path.columns().

Вход — конечные числа, двоичные ответы 0/1 и не менее девяти строк. По умолчанию три внутренних стратифицированных блока. Аргумент folds позволяет передать разбиение обучения. Режимы policy включают auto, static без учёта срока, fresh без внеплановых повторов, coverage с постоянным разрешением и off без пар. В случае fallback_ результат — константа. Методы predict_proba и decision_function дают вероятности и логит. predict_components выдаёт четыре центрированных вклада до умножения на coef_ с последним свободным членом. Интерфейс совместим с клонированием scikit-learn. Пример обучает один экземпляр. Ансамбль с измерениями времени строится отдельно.

## Что проверяется без исходных данных

Базовая ревизия 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb с дополнениями 062–065. Исходная среда Windows, Python 3.13.1, [закреплённые версии](../../env/regularization/uv.lock). В корне проекта на PowerShell выполнить следующие команды. В чистой копии среду можно создать через uv sync --frozen --project env/regularization. Для проверки манифеста достаточно обычного Python без сторонних библиотек и без флага -O.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/decision065'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -B research/maxbias/release.py
& $py -B research/gate062/verify.py
& $py -B research/pair063/verify.py
& $py -B research/auto064/verify.py
& $py -B "$d/verify.py"
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py
~~~

[verify.py](verify.py) восстанавливает из журналов последний доступный ансамбль каждого метода, проверяет последовательность и завершение пути, средние потери, число побед и крупных ухудшений. Он сверяет контрольные суммы файлов с нормализацией переводов строки, для gzip после распаковки. Запуск --build предназначен только для выпуска новой ведомости в рабочей копии. Простая сверка с локальной ведомостью не удостоверяет независимую регистрацию протокола.

~~~powershell
foreach ($tag in @('cost','known','openwide')) {
    & $py -B "$d/analysis65.py" $tag --check
    & $py -B "$d/audit65.py" $tag --check
    & $py -B "$d/independent65.py" --tag $tag
}
foreach ($n in @('activity65','sensitivity65','increment_stats','local_stats','mech_stats','mech_plot','guard_run','timing_stats')) {
    & $py -B "$d/$n.py" --check
}
~~~

Второй пересчёт [independent65.py](independent65.py) использует отдельное агрегирование, в том числе для строгого бюджета, интервалов и числа делений. В строках CSV размер B = 0 обозначает среднее двух размеров, scope normal сохраняет просрочки как константу, complete исключает парные просрочки, strict дополнительно ограничивает время кандидата ценой соперника. Правило first берёт первую модель без ценового ограничения, second на широкой панели означает одну секунду. В tables costs средние времена относятся к успешно обученным моделям, в effects средние цены по делениям включают нулевые цены констант.

## С исходными данными

Панели 061–064 устанавливаются по [описанию 064](../auto064/reproduce.md). Для новых таблиц нужны доступ к исходным URL и совпадение отпечатков из [ведомости](panel_sources.csv). Внешние наборы и промежуточные матрицы в архив не включены. Изменяемые веб-источники могут впоследствии не совпасть с сохранённым отпечатком. В таком случае исходный опыт воспроизводится только с соответствующим снимком. Готовые журналы качества от этого не зависят.

~~~powershell
& $py -B "$d/panel65.py" --audit
& $py -B "$d/panel_test.py"
& $py -B "$d/replay65.py" --tag cost --workers 8
& $py -B "$d/replay65.py" --tag known --workers 8
& $py -B "$d/replay65.py" --tag openwide --all --workers 8
~~~

Повторное обучение по умолчанию сверяет начальную константу и первую модель каждого деления. Флаг --all даёт все префиксы, включая точку остановки, --subset ограничивает проверку первым делением каждого размера. Проверяются точные отпечатки логитов и численные метрики. Разные библиотеки или аппаратная арифметика могут менять последние биты. Воспроизведение прогнозов не означает повторение длительности.

## Полная перестройка в отдельной копии

Следующие команды перезаписывают производные таблицы. Для нового измерения использовать чистую копию без журналов в outputs/decision065. При возобновлении опытов [budget65.py](budget65.py) принимает только деления с соответствующим отпечатком версии и теми же метаданными. Число работников меняет одновременную нагрузку. Внешняя панель исходно рассчитана партиями по мере загрузки источников, 15, 8, 8 и 16 работников для групп из 10, 2, 1 и 2 задач. Число в openwide_run относится к последнему запуску, собравшему все записи. Для воспроизведения допустим единый проход.

~~~powershell
& $py -B "$d/panel_audit.py"
& $py -B "$d/pilot65.py"
& $py -B "$d/tune65.py"
& $py -B "$d/variation65.py" --cache
& $py -B "$d/evidence65.py"
& $py -B "$d/catwide65_cost.py"
& $py -B "$d/budget65.py" cost --workers 16
& $py -B "$d/budget65.py" known --workers 20
& $py -B "$d/batch65.py" --workers 16
foreach ($tag in @('cost','known','openwide')) {
    & $py -B "$d/analysis65.py" $tag
    & $py -B "$d/audit65.py" $tag
}
& $py -B "$d/sensitivity65.py"
& $py -B "$d/activity65.py"
& $py -B "$d/figure65.py"
& $py -B "$d/local_run.py" build
& $py -B "$d/local_stats.py"
& $py -B "$d/local_run.py" time
& $py -B "$d/mech_run.py"
& $py -B "$d/mech_stats.py"
& $py -B "$d/mech_plot.py"
& $py -B "$d/guard_run.py" --fit
& $py -B "$d/timing65.py" build
& $py -B "$d/timing_stats.py"
& $py -B "$d/increment65.py"
& $py -B "$d/increment_stats.py"
uv run --no-project --with pypandoc-binary==1.17 python -B "$d/reader065.py"
~~~

Часть сравнений условна на доступном окружении. Для переноса на другое железо следует заново измерить все методы и сохранить весь журнал. Нельзя соединять отдельные времена новой машины с замерами из прежней версии.
