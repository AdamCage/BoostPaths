# 064. Запуск модели и повторение исследования

[Общий вывод](../064.md) · [Математика](theory.md) · [Манифест](../../results/064/manifest.json) · [Сводка](../../results/064/effects.csv) · [Хронология](../protocols/064.md)

## Пример на Python

~~~python
import numpy as np
from boostpaths.prefixpair import PrefixPairBoost

rng = np.random.default_rng(42)
x = rng.standard_normal((160, 12))
p = 1 / (1 + np.exp(-1.5 * np.sign(x[:, 0] * x[:, 1])))
y = (rng.random(160) < p).astype(int)
m = PrefixPairBoost(seed=17).fit(x[:128], y[:128])
print(m.policy_, m.gain_, m.spread_, m.rho_)
print(m.predict_proba(x[128:])[:3, 1])
~~~

На исходной машине пример даёт coverage, выигрыш 0,006205, масштаб 0,005933, долю позднего прогноза 0,683905. Первые вероятности равны 0,430841, 0,745604 и 0,717225.

[PrefixPairBoost](../../src/boostpaths/prefixpair.py) поддерживает policy со значениями auto, fresh, coverage. Для первого варианта решение выводится из размеченного обучения. Фиксированные политики оставляют обе внутренние проверки для контролируемого сравнения. Классификатор принимает конечную числовую матрицу и ответы 0/1, не менее девяти строк. Заполнение пропусков и подготовка признаков для нового применения должны опираться на обучающие данные. Необязательный аргумент folds задаёт три пары индексов внутри обучения.

После fit доступны policy_, replay_, gain_, spread_, rho_, agreement_, coef_, fallback_. Компоненты прогноза идут в порядке Gate, аддитивная часть парного пути, взаимодействие и ядро. Пятый коэффициент — свободный член. При слишком редком классе режим off возвращает константу. Для версии 064 импортировать AutoPairBoost из [boostpaths.autopair](../../src/boostpaths/autopair.py). Пример обучает один экземпляр. Для ансамбля с ограничением CPU требуется отдельный [сценарий измерения](prefix_budget.py).

## Окружение и контроль

Нужна копия базовой ревизии 062eb8c9df727ad5f7f4643dbc7d24247ebd6deb с материалами 062–064. В архиве дополнений исходные данные отсутствуют. Исходная среда Windows, Python 3.13.1, [regularization](../../env/regularization/uv.lock). PowerShell запускается из корня без флага Python -O. Первые четыре проверки манифестов используют стандартную библиотеку. При отдельном запуске verify.py достаточно чистого интерпретатора. Проверка 064 пересчитывает контрасты из кривых и сверяет SHA-256 файлов, включая предыдущий манифест.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
$d = 'research/auto064'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/research/auto064;$PWD/research/pair063;$PWD/research/maxbias"
& $py -B research/maxbias/release.py
& $py -B research/gate062/verify.py
& $py -B research/pair063/verify.py
& $py -B "$d/verify.py"
& $py -B -m pytest -q -W error tests/test_pairboost.py tests/test_pair_replay.py tests/test_autopair.py tests/test_prefixpair.py tests/test_gate062.py
~~~

Проверка агрегатов по опубликованным кривым без повторного обучения. Вызовы с --check сверяют сохранённые результаты. Сценарии построения графиков требуют той же версии Matplotlib и доступных шрифтов.

~~~powershell
foreach ($tag in @('cpu','external','prefix','further','third','precision1','precision2')) {
    & $py -B "$d/analysis64.py" --tag $tag --check
}
foreach ($tag in @('sim','real','external')) {
    & $py -B "$d/ab_summary.py" $tag --check
}
foreach ($tag in @('prefix','further')) {
    & $py -B "$d/prefix_stats.py" --group $tag --check
}
foreach ($tag in @('prefix','further','third')) {
    & $py -B "$d/prefix_parts.py" --group $tag --check
    & $py -B "$d/policy_full.py" --group $tag --check
}
foreach ($name in @('audit64','prefix_audit','stability','pooled','precision_stats','signal_stats','mechanism','performance','prefix_figure','transfer_plot')) {
    & $py -B "$d/$name.py" --check
}
& $py -B "$d/signal_stats.py" --global-rule --check
& $py -B "$d/precision_check.py" --compare "$d/precision_summary.csv"
& $py -B "$d/signal_test.py"
~~~

## Данные и повторное обучение

Для реальных запусков нужны открытые снимки [061](../maxbias/reproduce.md) и дополнения [063](../pair063/reproduce.md). Публичные источники, условия применения и правила подготовки приведены для [первой](public.md), [второй](further.md) и [третьей](third.md) групп. При первичном получении нужен доступ к соответствующим URL. Не использовать чужие файлы pickle. Локальный кеш пилота создаётся самостоятельно и для проверки сводок не нужен.

~~~powershell
foreach ($name in @('public','further','third')) {
    & $py -B "$d/${name}64.py" --audit
    & $py -B "$d/${name}_test.py"
}
& $py -B "$d/replay.py" --workers 8
& $py -B "$d/replay.py" --workers 8 --subset --all
& $py -B "$d/replay.py" --tag external --all --workers 8
& $py -B "$d/prefix_replay.py" --tag prefix --subset --all --workers 8
& $py -B "$d/prefix_replay.py" --tag further --all --workers 8
& $py -B "$d/prefix_replay.py" --tag third --all --workers 8
& $py -B "$d/prefix_replay.py" --tag precision1 --subset --all --workers 8
& $py -B "$d/prefix_replay.py" --tag precision2 --subset --all --workers 8
~~~

Опция --all проверяет все сохранённые точки, включая пересёкшую лимит. При --subset остаётся первая перестановка каждой задачи при каждом B. Обучение идёт с записанными семенами и проверкой хешей логитов. Незначительные расхождения арифметики при другой платформе могут дать другой хеш. Значение максимальной разности метрик выводится отдельно. Цель проверки — восстановить прогноз при заданном числе запусков. Перемерить время в точности невозможно.

### Какая часть переобучена для проверки

Семь архивов кривых содержат 106 244 точки, включая константы и точки за лимитом. Во всех архивах сверены структура и расчёт итоговых метрик по записанным значениям. Дополнительно выполнены перечисленные выше повторные подгонки с независимым вычислением прогнозов. Все приведённые ниже векторы совпали по SHA-256, максимальное расхождение метрик в этих проверках равно нулю. Выборки проверок пересекаются.

| Серия | Деления | Проверено точек |
|---|---:|---:|
| 064, первые подгонки и константы | 648 | 6 465 |
| 064, первая перестановка на 54 задачах, все шаги | 108 | 4 615 |
| 064, первая открытая проверка, все шаги | 156 | 7 012 |
| 064b, первая перестановка на 67 задачах, все шаги | 134 | 5 131 |
| 064b, вторая открытая панель, все шаги | 144 | 6 128 |
| 064b, третья открытая панель, все шаги | 168 | 7 204 |
| Дополнительный блок 1, первая перестановка, все шаги | 52 | 2 394 |
| Дополнительный блок 2, первая перестановка, все шаги | 52 | 2 116 |

При некоторых подгонках штатный калибратор direction.py предупредил о переходе от L-BFGS-B к уточнению решения. Повторный расчёт завершился, такие запуски не исключались. Для 064b разбор принудительных политик дополнительно сверяет каждую принятую в ансамбль подгонку PrefixPair на исходных шести перестановках всех 93 задач.

### Как получить новые измерения

Следующие команды **перезаписывают производные таблицы**. Для нового опыта нужна отдельная рабочая копия без локальных журналов предыдущего запуска в outputs/auto064. Измерения возобновляются из JSON по ключу панели, задачи, повтора и размера обучения. Для запрета смешения версий код проверяет подпись базовой программы. Отдельно проверяйте манифест загрузчиков и отпечатки входов. После изменения данных или оборудования начинать с чистой копии. Результаты новых измерений потребуют пересчёта соответствующих сводок с теми же командами без --check.

~~~powershell
& $py -B "$d/pilot.py"
& $py -B "$d/pilot_compare.py"
& $py -B "$d/shrink_pilot.py"
& $py -B "$d/prefix_pilot.py"
& $py -B "$d/budget.py" --workers 10
& $py -B "$d/external.py" --workers 8
& $py -B "$d/ablation.py" --workers 8
& $py -B "$d/external.py" --workers 6 --ablation
& $py -B "$d/prefix_budget.py" --group prefix --workers 14
& $py -B "$d/prefix_budget.py" --group further --workers 6
& $py -B "$d/replicate64.py" --workers 15
& $py -B "$d/precision.py" --workers 18
foreach ($tag in @('prefix','further','third')) {
    & $py -B "$d/prefix_parts.py" --group $tag --fit --workers 4
    & $py -B "$d/policy_full.py" --group $tag --fit --workers 6
}
~~~

В одном потоке работает отдельный участник сравнения. Число workers управляет параллельностью разных делений и не входит в число потоков одного алгоритма. При одновременных заданиях на одной машине меняются загрузка, частота и задержка. Локальные правила и отдельные измерения для них описаны в разделах [Signal](signal.md) и [Global](signal_global.md). Для построения автономного HTML с формулами и встроенными PNG используется команда ниже. Ссылки на код и таблицы разрешаются относительно репозитория.

~~~powershell
uv run --offline --no-project --with pypandoc-binary==1.17 python -B research/auto064/reader064.py
~~~

