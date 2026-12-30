# Проверка серий 096–114

[Отчёт о геометрии узлов](../../results/110/GeometryBoost.html) · [Статья](manuscript.md) · [Алгоритм](method.md) · [Обзор литературы](related.md) · [Предыдущие серии](../compact085/reproduce.md)

## Быстрая проверка без сети

Выполняйте команды из корня проекта в PowerShell. Достаточно стандартной библиотеки Python 3.13. Последняя команда сверяет [манифест](../../results/114/manifest.json), покрытие серий, контрольные суммы прогнозов, отдельные статистики, границы риска и соответствие первых 26 подгонок 114 серии 113. Предыдущие три команды проверяют ранние серии.

~~~powershell
python research/time073/verify.py
python research/fast076/verify.py
python research/compact085/verify.py
python research/geometry110/verify.py
~~~

[Проверяющий сценарий](verify.py) нормализует CRLF в LF для кода, Markdown, HTML и неупакованных журналов JSONL. CSV, JSON и сжатые файлы проверяются побайтно. Манифест связывает артефакты и показывает изменения. Дату создания и приоритет идеи он не удостоверяет.

## Окружение

Использованы Windows, Core i7-14700KF, Python 3.13.1 и [зафиксированные версии](../../env/regularization/uv.lock). Первая команда нужна для создания окружения. Она использует кэш uv или сеть. Для проверки HTML нужен Node.js. Для обучения на реальных таблицах нужны исходные данные в локальном кэше или доступ к источникам. Описания, ограничения и контрольные суммы приведены в реестрах [100](../holdout100/sources.md), [102](../large102/sources.md) и [107](../107.md). Исходные данные и каталоги кэша в архив результатов не входят.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
~~~

## Один запуск без скачивания таблиц

Пример повторяет полную модель на первом вложенном XOR из 110. Выполните в Python из окружения выше. Массив truth доступен только для оценки. Ожидаемая Log Loss на этих входах равна 0,34993604268. Весь вектор логитов сверялся с архивом по SHA-256.

~~~python
import numpy as np
from boostpaths.geometry import GeometryBoost
from research.geometry110.panel import load_split
from research.validation078.bench import split

seed = 110011
X, y, test, _, truth = load_split("nested_xor", seed)
_, val = split(X, y, seed)
model = GeometryBoost(n_estimators=64, patience=12, random_state=seed)
model.fit(X, y, validation_indices=val)
raw = model.decision_function(test)
print(np.mean(np.logaddexp(0., raw) - truth * raw))
base, phi = model.explain(test[:8], reference=X[0])
np.testing.assert_allclose(base + phi.sum(axis=1), raw[:8], atol=1e-10, rtol=0)
~~~

Для одной задачи из 113 в том же окружении выполните следующий код. Он использует группировку исходных полей, включая индикаторы категорий. Контрольная сумма логитов первого разбиения ahcavote в этом примере совпала с журналом 113.

~~~python
from boostpaths.geometry_six import GeometryBoostSix
from research.holdout100.panel import load_design
from research.validation078.bench import split

seed = 100011
d = load_design("ahcavote", seed)
_, val = split(d.x, d.y, seed)
model = GeometryBoostSix(random_state=seed).fit(d.x, d.y, validation_indices=val)
proba = model.predict_proba(d.test)[:, 1]
base, phi = model.explain(d.test[:8], reference=d.x[0], groups=d.groups)
~~~

Оба класса принимают конечную числовую матрицу и метки двух классов. Для одного пути без validation_indices будут выполнены все запрошенные шаги. Шестипутевой класс при отсутствии явных индексов выделит внутреннюю проверку самостоятельно. В архивах использовано общее разбиение с группировкой одинаковых профилей. Для интерпретации одного объекта нужна одна опорная строка. Индикаторы категорий лучше переключать группами и брать наблюдавшуюся опору. Вклады относятся к логиту второго класса в classes_.

## Пересчёт таблиц без повторного обучения

Команды используют исходные протоколы и журналы. Проверка HTML GeometryBoost включает 123 904 сопоставления маршрутов, поправок и логитов JavaScript с Python.

~~~powershell
$modules = @(
    'tail096.run','tail097.run','tail098.run','tail099.run',
    'holdout100.bench','external101.run','large102.run','matched103.run',
    'group104.run','pool105.run','local106.run','block107.run',
    'control108.run','explain109.run','geometry110.run','nodes111.run',
    'depth112.run','integrate113.run','audit114.run'
)
foreach ($module in $modules) {
    & $py -m "research.$module"
    if ($LASTEXITCODE -ne 0) { throw $module }
}
& $py -m research.tail096.report --check
& $py -m research.geometry110.report --check
& $py -m research.geometry110.coverage
~~~

Последняя команда пересчитывает [вероятности совместного включения двух четвёрок](coverage.md). Эта аналитическая проверка добавлена после 112. Офлайн-проверка манифеста вычисляет те же вероятности через дополнительные события.

## Повторное обучение

С готовыми архивами используйте --replay. Каждый запуск сверяет результаты с журналом. Сравнение не требует одинаковой длительности или пика памяти. Аппаратная платформа, математические библиотеки и порядок вычислений могут влиять на хеши чисел с плавающей точкой. Для ограниченной памяти уменьшите число рабочих процессов. Серии 110 и 112 генерируют данные локально.

~~~powershell
foreach ($module in $modules) {
    if ($module -eq 'pool105.run') { continue }
    & $py -m "research.$module" --replay --workers 8
    if ($LASTEXITCODE -ne 0) { throw $module }
}
~~~

Серия 105 объединяет архивы без подгонки. В 109 заново обучаются только восемь моделей на четырёх задачах с допустимыми координатами. Для остальных используются сверенные материалы 101. В 113 заново строятся 156 новых моделей, контроли взяты из 100. В 114 воспроизводятся 52 подгонки GeometryBoostSix, контроли взяты из 101.

Команды --freeze, --build и --seal создают артефакты и не нужны для проверки готового репозитория. При создании нового архива 111 сразу после --build нужна команда `& $py -m research.nodes111.columns --apply`. Она проверяет неизменность полей и согласует порядок столбцов двух CSV с порядком при чтении журнала. [Исходные заголовки и хеши](../../results/111/column_order.json) сохранены. Для изменённого метода требуется собственный протокол, иначе проверка исходников обнаружит расхождение.

## Тесты с аудитом данных

~~~powershell
foreach ($id in '071','072','074','078','088','092','100','102','107') {
    Set-Item -Path "Env:BOOSTPATHS_${id}_AUDIT" -Value '1'
}
& $py -m pytest -q --tb=short
~~~

## Указатель опытов

| Опыт | Проверяемый вопрос |
|---|---|
| [096](../096.md) | Как распределять вес по длинам траектории |
| [097](../097.md) | Как сглаживание меняет вклады |
| [098](../098.md) | Как выбрать строки для поиска разрезов на крупных таблицах |
| [099](../099.md) | Как соединить результаты в TailBoost |
| [100](../100.md) | Что показал [TailBoost](../../results/100/TailBoost.html) на 26 новых таблицах |
| [101](../101.md) | Насколько устойчивы объяснения TailBoost |
| [102](../102.md) | Сохраняется ли эффект на шести крупных таблицах |
| [103](../103.md) | Помогает ли усреднение префиксов библиотекам |
| [104](../104.md) | Как учитывать группы индикаторов |
| [105](../105.md) | Как результат на 62 задачах связан с объёмом обучения |
| [106](../106.md) | Полезна ли локальная поправка по паре координат |
| [107](../107.md) | Что меняется при пространственном разбиении |
| [108](../108.md) | Что даёт такая же поправка библиотекам |
| [109](../109.md) | Сохраняются ли объяснения LocalPairBoost |
| [110](../110.md) | Какие границы выбираются внутри узла |
| [111](../111.md) | Что даёт продолжение ветвления на 26 таблицах |
| [112](../112.md) | Когда две последовательные проверки строго сильнее отдельных поправок |
| [113](../113.md) | Как меняется результат шестипутевой модели |
| [114](../114.md) | Насколько устойчивы объяснения GeometryBoostSix |
