# Запуск и проверка серий 201–209

[Рукопись](../../output/pdf/AlignedRouteBoost.pdf) · [Научные выводы](publication.md) · [Внешнее испытание](../../results/203/External.html) · [Рост условия](../../results/207/Growth.html)

## Два автономных примера

PowerShell из корня репозитория, Python 3.13.1. Установку выполняем по [зафиксированным зависимостям](../../env/regularization/uv.lock). Первый вызов численных процедур включает компиляцию.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.export204.demo
& $py -m research.branch207.demo
~~~

[Первый пример](../export204/usage.md) проверяет согласованность компактной копии и групповых объяснений. [Второй](../branch207/demo.py) повторяет первую подгонку основного сценария 207 и сверяет хеш логитов всех тестовых строк. Для первой строки получено 0,244389, логит −1,128767. Относительно опоры 0,949852 основные отрицательные вклады дают поля 2, 11 и 9. У дерева 8 пути 5 среди разрезов с продолжением наибольший модуль вклада в этой строке. В корне оно использует все четыре истинных поля 9, 11, 19, 2, затем 17, 2 и 9. Поле 17 не входит в истинное правило. Локальная точность описания модели не означает правильность механизма.

### Пример API

~~~python
import numpy as np
from boostpaths.grown_routes import GrowingRouteBoost
from boostpaths.fast_routes import CompiledAligned

rng = np.random.default_rng(42)
X = rng.normal(size=(1024, 8))
y = np.prod(np.where(X[:, :4] > 0, 1, -1), axis=1) > 0
groups = np.arange(8)
model = GrowingRouteBoost(n_estimators=24, random_state=42, alignment="hybrid")
model.fit(X[:960], y[:960], groups=groups)
frozen = CompiledAligned().capture(model)
probability = frozen.predict_proba(X[960:])[:, 1]
base, phi = frozen.explain(X[960:], reference=X[0], groups=groups)
np.testing.assert_allclose(base + phi.sum(axis=1), frozen.decision_function(X[960:]),
                           atol=1e-10, rtol=0)
~~~

`alignment="refine"` воспроизводит базовый AlignedRouteBoost, `grow` выделяет рост без старых предложений, `hybrid` добавляет рост к исходному поиску. Для оригинала 203 импортируйте `AlignedRouteBoost` из `boostpaths.aligned_routes`. Для `FieldRouteBoost` из `boostpaths.field_routes` кодируйте группы индикаторов, задавайте принадлежность исходным полям при подгонке и объяснении и используйте `model.explain` без компиляции.

## Карта исследований

| Опыт | Вопрос | Проверяемый материал |
|---|---|---|
| [201](../201.md) | Какое сравнение считаем успехом | [Регистрация](../../results/201/protocol.json) |
| [202](../202.md) | Как оплатить библиотекам дополнительный поиск | [Расходы](../../results/202/budget.csv) |
| [203](../203.md) | Удержится ли выигрыш на новых данных | [Влияние задач](../fresh203/influence.md) |
| [204](../204.md) | Можно ли ускорить объяснения без изменения игры | [Замеры](../../results/204/tasks.csv) |
| [205](../205.md) | Использовать ли целые категории в условиях | [Контрасты](../../results/205/effects.csv) |
| [206](../206.md) | Как связаны начальный порядок и пороги | [Теория](../grow206/theory.md) и [симуляция](../grow206/simulation.md) |
| [207](../207.md) | Переносится ли эффект внутрь бустинга | [Интервалы](../../results/207/effects.csv) |
| [208](../208.md) | Улучшает ли рост прикладные прогнозы | [Сводка](../../results/208/means.csv) |
| [209](../209.md) | Сколько ложных разрезов можно исключить на первом шаге | [Сводка](../../results/209/means.csv) |

## Автономный аудит

Из корня проекта без пакетов и доступа к сети. Проверка охватывает арифметику журналов, связность протоколов, бюджеты, полноту пар и неизменность результатов. Первые две команды проверяют последовательные манифесты. Отдельные скрипты строят интерактивные страницы в памяти и сверяют байты.

~~~powershell
python -BS research/ratio188/verify.py
python -BS research/seal201/verify.py
python -BS research/fresh203/report.py
python -BS research/branch207/report.py
~~~

## Повторное обучение

Сырые данные и кэши под `outputs` не входят в Git. Понадобятся [снимки 169 и 182](../subtree177/reproduce.md), [194 и 195](../ratio188/reproduce.md), а также источники 203 по группам [markets](../fresh203/markets.md), [measure](../fresh203/measure.md), [catalog](../fresh203/catalog.md). Для обновляемых API при расхождении хешей нужны первоначальные снимки. В серии 203 часть тестов относится к переносу между группами на пересекающихся датах. Условия разрезов описаны для каждого источника. Никакого подбора по результату нового скачивания нет.

~~~powershell
foreach ($module in 'suite169','field182','wide194') {
    & $py -m "research.$module.run"
    if ($LASTEXITCODE) { throw $module }
}
& $py -c "from research.seal201.locked import verify; verify()"
& $py -m research.seal201.sweep --check
& $py -m research.grow206.run --check --workers 4
& $py -m research.guard209.run --replay --workers 4
foreach ($module in 'cpu202','fresh203','export204','nominal205','branch207','test208') {
    & $py -m "research.$module.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $module }
}
$checks = Get-ChildItem tests/test_*20[1-9]*.py -File | ForEach-Object { $_.FullName }
& $py -m pytest -q @checks
~~~

Флаг `--replay` не меняет архивы. В 202 и 203 он повторяет число настроек, достигнутое при первом замере, и сверяет все численные результаты за исключением времени. Перенос на другой компьютер может дать расхождения в версии компилятора, округлении, памяти и скорости. Для 206 нужен только генератор и численное окружение, для 207 также библиотеки сравнения. Все данные 206 и 207 синтетические.

## Рукопись

[Исходник](paper.py) строит таблицы из журналов и сводок. Запуск без флага сверяет PDF побайтово, `--build` пересобирает. Вспомогательное окружение отделено от зафиксированной среды ML.

~~~powershell
uv venv outputs/paper-env --python 3.13
uv pip install --python outputs/paper-env/Scripts/python.exe reportlab==5.2.0 pillow==13.0.0 charset-normalizer==3.5.3 pypdf==7.4.2
outputs/paper-env/Scripts/python.exe research/seal201/paper.py
~~~
