# DuoTableBoost и StableDuoBoost · 157–164

[Интерактивный пример](../../results/157/Branches.html) · [Научная рукопись](../order159/manuscript.md) · [Внешнее испытание](../161.md) · [Предыдущие серии](../confirm143/reproduce.md)

| Серия | Предмет | Код | Данные результата |
|---|---|---|---|
| [157](../157.md) | Выбор пары в узле, отключение пары и повторная проверка | [run](run.py) | [средние](../../results/157/means.csv) |
| [158](../158.md) | Увеличение бюджета с 48 до 192 шагов на миллионе строк | [run](../budget158/run.py) | [траектории](../../results/158/paths.csv) |
| [159](../159.md) | Точный предел риска четырёхмерных слагаемых | [run](../order159/run.py) | [риск](../../results/159/means.csv) |
| [160](../160.md) | Контроль глубины и три библиотеки | [run](../control160/run.py) | [разности](../../results/160/means.csv) |
| [161](../161.md) | Семь новых источников, единый предиктор, 12 критериев | [run](../external161/run.py) | [решение](../../results/161/decision.csv) |
| [162](../162.md) | Включение и выбор информативной пары | [run](../proposal162/run.py) | [счётчики](../../results/162/means.csv) |
| [163](../163.md) | Энтропия смеси и проекция на ячейки дерева | [run](../stability163/run.py) | [результаты](../../results/163/tasks.csv) |
| [164](../164.md) | Одинаковое ограничение на смешивание для всех методов | [run](../matched164/run.py) | [средние](../../results/164/means.csv) |

## Быстрая проверка

Запуск из корня проекта обычным Python 3.13 без сторонних пакетов и сети. Скрипт проверяет [манифест](../../results/164/manifest.json), покрытие серий и численные результаты по архивным записям. Для проверки предыдущей серии запускается отдельная команда. Проверка не требует повторного обучения и не подтверждает историческую дату регистрации.

~~~powershell
python -S research/duo157/verify.py
python -S research/confirm143/verify.py
~~~

## Пример на собственном массиве

Настройка среды описана в [143–156](../confirm143/reproduce.md). Ожидается числовая матрица без пропусков. Столбцы после кодирования категорий можно объединить в исходные поля при помощи карты groups. Для данных с зависимыми строками передавайте внутренние индексы `validation_indices`, сохраняя блоки. В следующем примере разрез обычный случайный.

~~~python
import numpy as np
from boostpaths.stable_duo import StableDuoBoost

rng = np.random.default_rng(42)
X = rng.normal(size=(1200, 7))
y = (X[:, 0]*X[:, 2]+.3*X[:, 1] > 0).astype(int)
groups = np.array([0, 1, 2, 0, 2, 3, 4])
model = StableDuoBoost(random_state=7, n_estimators=24)
model.fit(X[:1000], y[:1000], groups=groups)
test = X[1000:]
logit = model.decision_function(test)
base, phi = model.explain(test, reference=X[0], groups=groups)
np.testing.assert_allclose(base+phi.sum(1), logit, rtol=0, atol=1e-10)
print(phi.shape, round(model.validation_excess_, 6))
print(model.weights_.round(3))
print(model.field_retention_.round(3))
~~~

В проверенной среде матрица вкладов имеет форму (200, 5), а среднее превышение по выбранным траекториям равно 0,0005. Для режима из 161 используйте `from boostpaths.duo_table import DuoTableBoost` и `DuoTableBoost(mode="grid", n_estimators=96)`. Для этого класса карту групп передают только в `explain`. У StableDuoBoost настройка `slack=None` сохраняет исходные веса, а `threshold=0` отключает проекцию.

## Обучение и тесты

В [первой](../external161/first.md) и [второй](../external161/second.md) частях 161 описано происхождение данных. При повторном обучении исходники читаются из `outputs/external161` или загружаются с проверкой SHA-256. Снимки услуг, обновляющих данные по тому же адресу, могут потребовать локального кэша. 157 и 158 также используют источники 135 и 151. При повторе хеши численных массивов могут зависеть от сборки библиотек и оборудования.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
foreach ($study in 'duo157','budget158','order159','control160','external161','proposal162','stability163','matched164') {
    & $py -m "research.$study.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $study }
}
& $py -m research.duo157.explorer
$env:BOOSTPATHS_161_AUDIT = '1'
$tests = Get-ChildItem tests -File | Where-Object Name -Match 'test_.*(15[7-9]|16[0-4])'
& $py -m pytest -q @($tests.FullName)
~~~

`--replay` заново обучает модели и требует совпадения записей без таймеров и памяти. Архивные CSV формируются из первичных журналов и сравниваются побайтово. При проверке 157 отдельно указаны ранги из полных чисел до округления. Проверка клиентского сценария HTML использует Node.js. Сама страница автономна и открывается локально.

## Старая нативная часть и тесты

При полном тестировании в базовой среде часть исторических тестов помечена как пропущенная. Они требуют двух разных исследовательских сборок LightGBM с нативными интерфейсами. При наличии обеих сборок команды ниже запускаются в отдельной сессии PowerShell после задания переменной `$py`. Для запуска сравнений с обычной библиотекой переменная PYTHONPATH не должна указывать на эти сборки.

~~~powershell
$env:PYTHONPATH = (Resolve-Path outputs/lgb-path).Path
& $py -m pytest -q tests/test_label_budget.py tests/test_penalty_native.py tests/test_penalty_oracle.py
$env:PYTHONPATH = (Resolve-Path outputs/trace-lgb).Path
& $py -m pytest -q tests/test_trace_decisions.py tests/test_trace_oracle.py tests/test_trace_study.py
~~~

## Как читать результаты

Главный вопрос о механизме разбирается в [статье](../order159/manuscript.md). Ограничение касается общего числа входных полей на одну таблицу. Для разных условий в каждом узле без этого ограничения см. [GeometryBoost](../110.md). В 161 проверен один замороженный алгоритм на новых задачах. В 163 алгоритм изменили после доступа к этой панели. Для проверки доработки нужен новый внешний набор. Результаты 143 получены другой моделью, при трёх повторах на один прогноз и на других источниках.
