# Как использовать PairBoost и проверить 063

[Отчёт](README.md) · [Решение](../063.md) · [Порядок опытов](../protocols/063.md) · [Манифест](../../results/063/manifest.json) · [Основные контрасты](../../results/063/effects.csv)

## Классификатор

Пример запуска из корня проекта в окружении regularization с папкой src в PYTHONPATH. Поддерживаются конечные числовые признаки и метки 0/1. Требуется не менее девяти строк. Классификатор не выполняет категориальное кодирование или импутацию. В исследовании использованы те же подготовленные таблицы, что и в 061. Внешнюю подготовку новых данных нужно обучать внутри соответствующих блоков.

~~~python
import numpy as np
from boostpaths.pairboost import PairBoost

rng = np.random.default_rng(42)
x = rng.standard_normal((160, 12))
p = 1 / (1 + np.exp(-1.5 * np.sign(x[:, 0] * x[:, 1])))
y = (rng.random(160) < p).astype(int)

model = PairBoost(mode="PairGate", policy="coverage", seed=17)
model.fit(x[:128], y[:128])
proba = model.predict_proba(x[128:])[:, 1]
print(model.coef_, proba[:3])
~~~

Для заданных внутренних делений передайте fit параметр folds со списком трёх пар индексов обучения и проверки относительно переданной обучающей матрицы. В модели coef_ задаёт множители Gate, A, I и свободный член. predict_components возвращает первые три столбца. В вариантах без Gate первый столбец нулевой. fallback_ отмечает использование константы.

| Параметр | Значения |
|---|---|
| mode | PairGate, Pair, Joint, Drop, Fixed, Tied |
| policy | coverage, fresh, random, greedy, selective, permuted, guard, median |
| rounds, bins, members, rate | По умолчанию 128, 8, 3 и 0,04 для парной части. У greedy один путь. Параметры базового Gate от этого не меняются |
| seed | Неотрицательное целое. Для повтора эксперимента нужны также сохранённые индексы блоков или восстановление их тем же скриптом |

Реализация находится в [pairboost.py](../../src/boostpaths/pairboost.py) и [pair_kernel.py](../../src/boostpaths/pair_kernel.py). Вызов через интерфейс Python может включать первую компиляцию Numba. Законченная модель обучает только выбранную процедуру. Сценарий исследования переиспользует общие прогнозы между вариантами, чтобы избежать повторной работы. Время в столбце seconds описывает компоненты такого запуска. Оно не является замером равных бюджетов.

## Проверка файлов и агрегатов

База 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb, Windows, Python 3.13.1. Использовалась [среда regularization](../../env/regularization/uv.lock) и [открытые снимки 061](../maxbias/reproduce.md) вместе с [материалами 062](../gate062/reproduce.md). Для проверки трёх манифестов достаточно стандартной библиотеки. В остальных командах нужны соответствующая среда и локальные данные. Запускать PowerShell из корня проекта, без оптимизации Python с отключением assert.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/pair063'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src"
& $py -B research/maxbias/release.py
& $py -B research/gate062/verify.py
& $py -B "$d/verify.py"
& $py -B "$d/summary063.py" --check
& $py -B "$d/practical.py" --check
& $py -B "$d/contrast.py" --check --splits
& $py -B "$d/bench_analysis.py" --check
& $py -B "$d/timing_repeat.py"
& $py -B "$d/local_analysis.py" --check
& $py -B -m pytest -q tests/test_pairboost.py tests/test_pair_replay.py "$d/reuse_test.py"
& $py -B "$d/screen_test.py"
~~~

В вычислительных сценариях используйте указанное окружение. В частности, bench_analysis проверяет подпись версий и установленной библиотеки XGBoost. Перенос на другую ОС может потребовать отдельного полного запуска с собственной подписью. Численные допуски для переобучения основных моделей заданы в [save](study063.py). Предупреждение старого калибратора об уточнении после L-BFGS-B означает переход к запасному решателю. Все проверки чисел выполняются и после него. В основных оценках используется время только как диагностика. Проверки результатов исключают время при переобучении, манифест фиксирует и записанные исходные времена.

## Повторное обучение

~~~powershell
& $py -B "$d/study063.py" real --check --workers 8
& $py -B "$d/study063.py" sim --check --workers 8
& $py -B "$d/small.py" --check --workers 4
& $py -B "$d/extension.py" extra --check --workers 6
& $py -B "$d/extension.py" cat --check --workers 6
& $py -B "$d/transfer.py" --check --workers 5
& $py -B "$d/gate_steps.py" --check --workers 5
& $py -B "$d/selective.py" --check --workers 8
& $py -B "$d/guard.py" --check --workers 8
& $py -B "$d/guard.py" --median --check --workers 8
~~~

Число процессов можно уменьшить. Остальные команды проверки и построения приведены в соответствующих главах [библиотеки](bench.md), [время до цели](bench_curve.md), [восстановления Gate](local.md), [точное отсечение](screen.md), [инкрементальная статистика](reuse.md). Запуски без флагов проверки могут заменить результаты. Для новых замеров используйте отдельную копию. При расчёте заново сначала создаются исходные серии и таблица bench по её инструкции, затем summary063.py, practical.py и figures.py. Восстановление HTML не требует переобучения.

~~~powershell
uv run --offline --no-project --with pypandoc-binary==1.17 python -B research/pair063/reader063.py
~~~

Команда использует локальный кеш uv. В чистой среде разрешите получение зависимости, убрав флаг --offline. Полученный файл outputs/pair063/BoostPaths-063.html включает графики и MathML. Для перехода к отдельным CSV и исходникам сохраните положение файла внутри рабочей копии.

## Что означают таблицы

* [real](real.csv), [small](small.csv), [extra](extra.csv) и [extra_cat](extra_cat.csv) — результаты каждого метода на каждом делении. Идентификатор включает серию, панель, задачу, номер деления и модель. Название new указывает на происхождение из 061. У 063c и 063d одни и те же реальные деления.
* [effects](effects.csv) содержит пары оценок по задачам. В колонках estimate, lo и hi отрицательное значение всегда лучше для target. Для AUC берётся AUC соперника минус AUC target, в столбцах risk и reference оставлены обычные значения AUC. В [внешнем сравнении](contrast.md) используется прямой знак AUC, как оговорено в той главе. Пары с отсутствующей величиной метрики исключаются только из сравнения этой метрики после расчёта средних.
* [sim](sim.csv), [transfer](transfer.csv), [select_sim](select_sim.csv), [guard_sim](guard_sim.csv), [median_sim](median_sim.csv) — симуляции по истории, бюджету B, размерности p и закону. Поле brier на синтетике равно среднему квадрату отклонения от истинной вероятности, то есть избыточному Brier. Для полной ожидаемой оценки нужно добавить среднее $p_i(1-p_i)$, одинаковое для методов. Столбец alignment измеряет среднее $z_i(p_i-1/2)$. В [контрастах](sim_effects.csv) HalfGain — полусумма двух потерь, не риск смеси логитов.
* В [телеметрии](sim_paths.csv) true_pair означает долю деревьев с координатами 0 и 1. Как попадание в истинную пару её следует читать только при наличии соответствующего сигнала. first и last относятся к первым и последним 32 шагам. stumps включает константы. repeats считает совпадение победителей подряд. В дополнениях granted и replayed учитывают разрешения и фактические дополнительные предъявления на полной подгонке. Счётчики checks и pairs суммируются по путям одного обучения.
* [Индекс](../../results/063/manifest.json) фиксирует исходники, протоколы и таблицы после выполнения исследования. Он не подтверждает независимость разработки или дату предварительной фиксации.
