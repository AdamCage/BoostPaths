# 066. API и проверка

[Классификатор](../../src/boostpaths/signalpair.py) · [Проверка пар](../../src/boostpaths/validated_kernel.py) · [Ведомость](../../results/066/manifest.json) · [Сводка](../../results/066/effects.csv)

## Обучение одной модели

~~~python
import numpy as np
from boostpaths.signalpair import SignalPairBoost

rng = np.random.default_rng(42)
x = rng.standard_normal((160, 128))
p = 1 / (1 + np.exp(-1.5 * np.sign(x[:, 0] * x[:, 1])))
y = (rng.random(160) < p).astype(int)
m = SignalPairBoost(seed=17).fit(x[:128], y[:128])
print(m.policy_, len(m.approved_), m.repeat_count_, m.rho_)
print(m.predict_proba(x[128:])[:3, 1])
~~~

На исходной машине пример даёт auto, одну одобренную пару, 42 внеплановых предъявления и долю позднего Gate 0. Первые вероятности 0,398014, 0,453440 и 0,432776. Бюджетный ансамбль из нескольких таких подгонок строится отдельным сценарием.

Вход — конечная числовая матрица и метки 0/1, не менее девяти строк. По умолчанию три внутренних стратифицированных блока, их можно передать в fit через folds. Если представителей меньшего класса меньше трёх, используется константа. Поле gains_ хранит оценки пар, approved_ содержит набор прошедших порог, active_ отражает ненулевой вес парного пути, replay_ указывает на фактическое внеплановое предъявление. В режиме auto столбцы 8 и 9 массива path.trace в каждом элементе paths_ отвечают за разрешения по шагам и их исполнение. repeat_count_ может многократно превышать число одобренных пар. Доступны decision_function, predict_components, predict_proba и predict.

Режимы policy включают auto, fresh, coverage, off, local, final_fresh и final_always. Последние два сохраняют внутренние пути Local и меняют только финальное обучение. Значения fresh и coverage меняют политику на каждом обучении.

## Проверка без выгрузки таблиц

Базовая ревизия 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb с дополнениями до 066 включительно. Исходная среда Windows, Python 3.13.1 и CatBoost 1.2.10. В корне чистой рабочей копии выполнить uv sync --frozen --project env/regularization для создания окружения из [закреплённых зависимостей](../../env/regularization/uv.lock). Здесь и далее команды для PowerShell.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/signal066'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/signal066;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -B research/maxbias/release.py
& $py -B research/gate062/verify.py
& $py -B research/pair063/verify.py
& $py -B research/auto064/verify.py
& $py -B research/decision065/verify.py
& $py -B "$d/verify.py"
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py tests/test_signalpair.py tests/test_validated_kernel.py
~~~

Для одного [verify.py](verify.py) достаточно стандартного Python без флага -O. Он восстанавливает средние, выигрыши и крупные ухудшения из последних доступных точек всех методов и сверяет отпечатки кода, планов и результатов. Для текста нормализуются окончания строк, gzip предварительно распаковывается. Ключ --build выпускает новую ведомость и не нужен при проверке.

~~~powershell
foreach ($tag in @('transfer','external')) {
    foreach ($n in @('analysis66','audit66','isolate66')) {
        & $py -B "$d/$n.py" $tag --check
    }
}
& $py -B "$d/crosscheck66.py"
foreach ($n in @('scale66','step66','refine66','decompose66','figures66','mech_stats')) {
    & $py -B "$d/$n.py" --check
}
& $py -B "$d/honest_e.py"
foreach ($n in @('honest66','honest_noise','null66')) {
    & $py -B "$d/$n.py" check
}
~~~

[Второй пересчёт](crosscheck66.py) независимо агрегирует сохранённые потери. Проверены 6 234 строки результатов по таблицам, 240 сопоставлений и 128 проверок устойчивости. В CSV значение B = 0 обозначает среднее двух размеров, scope normal сохраняет просрочки как константу, complete исключает парные просрочки, strict дополнительно ограничивает время Signal ценой соперника. Правило first берёт первую подгонку без ограничения, second применяет 1 с при любой ширине, query добавляет предсказание теста к CPU обучения.

## Повторное обучение

Для старых коллекций см. [порядок подготовки 065](../decision065/reproduce.md). Для новых таблиц требуются [исходные снимки](panel_sources.csv) с совпадающими отпечатками. Живые порталы могут измениться. В дополнение не включены данные источников, временные матрицы и установленные зависимости. При обновлении источников журналы и проверка по ним остаются доступны. Если контрольные суммы различаются, для точной репликации нужен соответствующий исторический снимок.

~~~powershell
& $py -B "$d/panel66.py" --audit
& $py -B "$d/panel_test.py"
foreach ($tag in @('transfer','external')) {
    & $py -B "$d/replay66.py" --tag $tag --all --workers 8
}
& $py -B "$d/mech_run.py" --replay --workers 4
~~~

[Повторный запуск](replay66.py) использует фактическое число готовых моделей каждого метода. Без --all проверяет стартовый прогноз и первую подгонку. При полной проверке каждого префикса, включая константы и последний шаг, совпали все 33 761 и 18 073 отпечатка логитов. Максимальная разность метрик 0. При некоторых подгонках штатная аффинная калибровка [direction.py](../../src/boostpaths/direction.py) после предупреждения об остановке L-BFGS-B выполняла уточнение. Это не остановило обучение. Точное совпадение отпечатков плавающей точки при другой версии библиотек и архитектуре не гарантируется.

Следующие команды предназначены для отдельной рабочей копии, так как создают кэши пилотных прогнозов. Для повторного расчёта первичных измерений времени в чистой копии запускать budget66.py с именем серии и --workers 16 для transfer либо --workers 18 для external. При наличии кэшей измерения будут подхвачены. Новые измерения перезапишут журналы в рабочей копии и требуют повторного расчёта сводок. Время и длина ансамблей могут измениться.

~~~powershell
& $py -B "$d/scout66.py" pilot
& $py -B "$d/scout66.py" synthetic
& $py -B "$d/gain66.py"
& $py -B "$d/pilot_replay.py"
& $py -B "$d/meta66.py" --check
~~~

Пересоздание сеток после подготовки кэшей выполняется через scale66.py, step66.py и refine66.py без --check в указанном порядке. Чтобы заново получить таблицы сравнения, запускают analysis66.py, audit66.py и isolate66.py для каждого имени серии без --check, затем decompose66.py и figures66.py. Сценарий reader066.py строит локальный HTML через pypandoc-binary 1.17.
