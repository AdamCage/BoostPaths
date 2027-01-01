# Как воспроизвести 259

Все команды выполняются из корня проекта в PowerShell. Каталог `outputs/relay259` служит локальным кэшем. Архив релиза содержит агрегаты, траектории и контрольные суммы. Исходные данные и обученные модели в архив не входят.

## 1. Проверка без сети и пакетов

В распакованном архиве или в рабочей копии соответствующего тега выполните на Python 3.13

```powershell
python -BS research/relay259/verify.py
```

Скрипт сверяет манифест, хеши протоколов, журналов, фиксацию решений по валидации, квитанции повторных расчётов, арифметику симуляции и правила итогового вывода. Он восстанавливает все семь сравнительных CSV из журналов и сравнивает байты. Независимая проверка обучения по исходным данным описана ниже.

Исходный `tables.py` закреплён в протоколе оценивания. В его функции `build` счётчик включений и разность потерь получили одно имя `loose`, из-за чего функция завершалась с TypeError. Точка входа `report.py` переименовывает только счётчик в `loose_deployed`. Проверка сравнивает тексты функций целиком с допуском ровно этой замены.

## 2. Данные и тесты

Расчёт выполнен в Windows x64. Для подготовки использовались Python 3.13.1, NumPy 2.3.2, pandas 2.3.2, SciPy 1.15.2, PyArrow 24.0.0 и pytest 8.4.2. Ознакомьтесь с [происхождением и условиями использования](data.md) до загрузки. Входные файлы проверяются по SHA-256. Включены 18 задач OpenML и 5 задач CARTE. Если исходники уже есть в локальных кэшах 252 и 258, опустите флаг `--fetch`.

```powershell
$env:PYTHONUTF8 = '1'
python -B -m research.relay259.data --fetch
python -B -m research.relay259.data --check
python -B -m pytest -q -p no:cacheprovider tests/test_relay259_data.py
```

Среда обучения отличается от среды подготовки. Для её создания нужен uv. Параметр `--workers` задаёт число процессов, его можно уменьшить. Каждому процессу выделен один вычислительный поток.

```powershell
uv sync --project env/regularization --frozen --python 3.13
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$tests = (Get-ChildItem tests -Filter 'test_*259*.py' | Where-Object Name -ne 'test_relay259_data.py').FullName
& $py -B -m pytest -q -p no:cacheprovider $tests
```

## 3. Повтор расчёта опубликованного результата

Работайте в новой копии с опубликованными `results/259` и массивами из пункта 2. Других файлов в `outputs/relay259` до начала проверки быть не должно, поскольку частичные результаты одного этапа повторно используются при его возобновлении.

```powershell
& $py -m research.relay259.refit --workers 10
& $py -m research.relay259.evaluate replay libraries --workers 6
& $py -m research.relay259.evaluate replay sieve --workers 14
& $py -m research.relay259.simulation --check
python -BS -m research.relay259.report
python -BS research/relay259/verify.py
```

Повтор библиотек проверяет все 1 242 траектории, затем сравнивает результат загрузки новых моделей с журналом. Для пяти исследуемых методов повтор включает обучение 2 070 моделей. В обоих случаях проверяются байты расчёта на внешних строках, в том числе хеши логитов, объяснения и метрики. Побайтовое совпадение может зависеть от платформы, сборок численных библиотек и оборудования.

## 4. Новый запуск с нуля

Для независимого измерения времени возьмите отдельную копию исходного кода без каталогов `results/259` и `outputs/relay259`. Сохраните `results/257/protocol.json` и `results/258/sources.json`. В пункте 2 подготовьте данные и среду. Отложите команды с `$tests` до появления протоколов и журналов, затем выполните их после следующих команд

```powershell
& $py -m research.relay259.libraries --workers 17
& $py -m research.relay259.search --workers 12
& $py -m research.relay259.refit --workers 10
& $py -m research.relay259.evaluate score libraries --workers 4
& $py -m research.relay259.evaluate score sieve --workers 11
& $py -m research.relay259.evaluate replay libraries --workers 6
& $py -m research.relay259.evaluate replay sieve --workers 14
& $py -m research.relay259.simulation
python -BS -m research.relay259.report
```

Журналы подбора содержат время CPU, поэтому их контрольные суммы и зависящие от них ключи будут новыми. Сопоставьте логиты и метрики с релизом. Скрипт проверки из пункта 1 привязан к оригинальным журналам. Новые результаты никогда не записываются поверх отличающихся старых.

## 5. Отчёт и пример API

Команда проверяет совпадение отчёта. Для создания PDF добавьте `--build`.

```powershell
uv run --no-project --python 3.13 --with "reportlab==5.0.1" --with "matplotlib==3.10.8" python research/relay259/paper.py
```

Пример для одной задачи из локальных массивов. Вызов из корня проекта через Python среды обучения.

```python
import json
import numpy as np
from boostpaths.sieve_paths import SieveBoostEnsemble
from research.relay259 import common, data

task, fold = "zomato", 0
info = json.loads(common.SOURCES.read_bytes())["meta"][task][fold]
x, y, entities = data.part(task, fold, 0, info)
v, z, _ = data.part(task, fold, 1, info)
q, _, _ = data.part(task, fold, 2, info)
clf = SieveBoostEnsemble().fit(x, y, cats=info["cats"], entities=entities, eval_set=(v, z))
probabilities = clf.predict_proba(q)[:, 1]
base, phi = clf.explain(q[:4], reference=x[:4])
np.testing.assert_allclose(base + phi.sum(axis=1), clf.decision_function(q[:4]), atol=1e-8)
```

В собственных данных используйте конечные числовые столбцы, для каждой категории один столбец целочисленных кодов. Словари и импутацию обучайте только на тренировке. В `cats` передайте индексы категориальных столбцов с нуля. В `entities` укажите общий целочисленный код для зависимых строк, включая дубликаты одного входа. Без `entities` группируются одинаковые входы. За разделение субъектов между тренировкой, валидацией и тестом отвечает вызывающий код. `groups` задаёт принадлежность столбцов исходным полям. Объяснение аддитивно по шкале логита, при нескольких опорах вклады и база усредняются.
