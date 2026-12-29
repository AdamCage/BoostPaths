# 067. Обучение и воспроизведение

[Код алгоритма](../../src/boostpaths/blendpair.py) · [Дополнительные модели](../../src/boostpaths/blend_components.py) · [Тесты](../../tests/test_blendpair.py) · [Ведомость](../../results/067/manifest.json) · [Сводка](../../results/067/effects.csv)

## Одна модель

~~~python
import numpy as np
from boostpaths.blendpair import BlendPairBoost

rng = np.random.default_rng(42)
x = rng.normal(size=(106, 23))
x[:, :2] = x[:, :2] > 0
y = (x[:, 0] != x[:, 1]).astype(int)
m = BlendPairBoost(seed=17).fit(x[:96], y[:96])
print(m.target_.pair if m.target_ else None)
print(m.repeat_count_, m.target_weight_, m.simple_weight_)
print(m.predict_proba(x[96:])[:3, 1])
~~~

В исходной среде выбирается пара (0, 1), фиксируются 229 фактических внеплановых показов. Коэффициент отдельного шага 0,946769, вес одномерной смеси 0. Первые три вероятности 0,973504, 0,021039 и 0,971220. Это пример известного взаимодействия, без сравнения времени.

Поле gains_ хранит оценки пар, approved_ показывает разрешения, repeat_count_ — фактически использованные запасные места. Поле target_ хранит отдельно подогнанную пару, либо None. В порядке столбцов predict_components возвращает исходный логит 066 при выбранной политике, линейную поправку, логит одномерной смеси и взвешенную целевую поправку. При нулевом весе смеси её столбец может быть нулём. Параметр policy по умолчанию auto. В режимах fresh и coverage меняется каждый парный путь, в off пути исключены. Варианты final_fresh и final_always используют те же внутренние пути, local применяет локальный критерий 065. У всех этих контролей отключён отдельный целевой шаг.

## Проверка готовых результатов

Ревизия 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb с дополнениями до 067 включительно. В чистой копии распаковать архив в корень проекта. В исходном окружении Windows, Python 3.13.1 и CatBoost 1.2.10. Для создания среды по [файлу зависимостей](../../env/regularization/uv.lock) подходит uv sync --frozen --project env/regularization. Для запуска одного [verify.py](verify.py) достаточно стандартного Python без флага -O. При проверке исключить параметр --build, он пересоздаёт ведомость.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/explore067'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/explore067;$PWD/research/signal066;$PWD/research/decision065;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -B research/maxbias/release.py
& $py -B research/gate062/verify.py
& $py -B research/pair063/verify.py
& $py -B research/auto064/verify.py
& $py -B research/decision065/verify.py
& $py -B research/signal066/verify.py
& $py -B "$d/verify.py"
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py tests/test_controls65.py tests/test_local65.py tests/test_catwide65.py tests/test_decisionpair.py tests/test_guard65.py tests/test_increment65.py tests/test_signalpair.py tests/test_validated_kernel.py tests/test_blendpair.py research/explore067/target_test.py
~~~

Команды выполняются из корня проекта в PowerShell. Первый пересчёт собирает потери заново из [45 113 контрольных точек](transfer_curve.csv.gz) и проверяет наборы семян и разбиений, основной результат и отпечатки кода, данных опыта и планов. Хеши переводов строк нормализованы, для сжатых таблиц используется содержимое после распаковки. Следующие команды проверяют интервалы, стоимость, альтернативные срезы и дополнительные опыты.

~~~powershell
foreach ($n in @("analysis67","audit67","isolate67")) {
    & $py -B "$d/$n.py" transfer --check
}
foreach ($n in @("crosscheck67","mech_verify","target_test","marginal_test","linear_test")) {
    & $py -B "$d/$n.py"
}
foreach ($n in @("domains67","decompose67","figures67","blend_pilot","marginal_run","marginal_extra","linear_run","linear_guard","target_run","mech_stats","replay_time","width67","shrink67","activation67")) {
    & $py -B "$d/$n.py" --check
}
& $py -B "$d/replay67.py" --aggregate
~~~

[Независимый пересчёт](crosscheck67.py) подтвердил 6 234 строки Log Loss по таблицам, 120 сводных сравнений и 48 диагностик чувствительности. Строки B = 0 обозначают среднее двух размеров, scope normal сохраняет просрочки как константу, complete исключает разбиения с просрочкой, strict дополнительно ограничивает время Blend ценой соперника. Обозначение second соответствует одной секунде для любой ширины, first берёт первую модель без ценового ограничения, query добавляет стоимость предсказания к времени обучения.

## Повторное обучение

Старые коллекции готовятся по [инструкции 066](../signal066/reproduce.md). В соответствующих разделах пилотов описаны команды для их пересоздания, требующие временных кэшей pilot и gain из 066. Архив кода не содержит исходных таблиц, промежуточных матриц и установленных зависимостей. Изменяемые внешние ссылки требуют снимка с соответствующим хешем.

~~~powershell
& $py -B "$d/blend_pilot.py" --replay --workers 8
& $py -B "$d/replay_budget67.py" --tag transfer --all --workers 8
& $py -B "$d/mech67.py" --replay --workers 7
& $py -B "$d/width67.py" --replay --workers 4
& $py -B "$d/shrink67.py" --replay --workers 4
~~~

Выполнена повторная подгонка всех точек бюджетного опыта. Совпало 45 113 из 45 113 отпечатков логитов, наибольшая разность метрик 0. В отдельных подгонках [аффинная калибровка](../../src/boostpaths/direction.py) после предупреждения об остановке L-BFGS-B выполнила уточнение. Это не остановило обучение. Длины ансамблей при сверке зафиксированы измеренным временем. Точное повторение длительности и двоичных отпечатков на другой платформе не гарантируется.

Для новых измерений времени в отдельной копии без готового рабочего кэша выполнить budget67.py transfer --workers 16. Этот сценарий перезаписывает журнал, при наличии кэшей подхватывает ранее измеренные разбиения. Для пересоздания таблиц выполнить analysis67.py, audit67.py, isolate67.py с аргументом transfer, затем decompose67.py, domains67.py, activation67.py и figures67.py без --check. [Сборщик HTML](reader067.py) использует pypandoc-binary 1.17. Подготовка [резерва источников](source.md) для проверки этого опыта не требуется.
