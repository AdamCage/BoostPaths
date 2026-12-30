# 244. Как применить модель и проверить сравнение

[Результат](../244.md) · [План](plan.md) · [Аудит](audit.md) · [Рукопись](theory.md) · [Код](../../src/boostpaths/horizon_paths/model.py)

## Быстрая проверка без исходных данных

Распакуйте архив материалов и запускайте команды из его корня. Нужен только Python 3.13 со стандартной библиотекой. Автономные страницы [прогноза и проверки объяснения](../../results/244/Select.html), [сравнения траекторий](../../results/244/Horizon.html) и [замены опор](../../results/244/Radius.html) открываются локально.

~~~powershell
python -BS research/horizon244/verify.py
~~~

Проверяются контрольные суммы, две регистрации, префиксы кривых, остановки, выбор на валидации, состав повторных подгонок, 12 парных сравнений, таблицы, три страницы и пример с полностью рациональным вычислением. В проверку входят 1 458 трёхстрочных задач и 20 примеров до 2 048 строк для проверки сертификатов одиночного контраста. Для независимого запуска отдельных частей есть команды ниже.

~~~powershell
python -BS research/horizon244/check.py
python -BS research/horizon244/tables.py
python -BS research/horizon244/scale.py
python -BS research/horizon244/example.py --check
python -BS research/horizon244/demo.py --check
python -BS research/horizon244/portable.py
python -BS research/horizon244/witness.py
python -BS research/horizon244/predictor.py --check
~~~

Проверка журналов не повторяет обучение и не восстанавливает индивидуальные прогнозы из хешей. В `folds.csv` индекс `choice` начинается с нуля. Для `select` это общий индекс в четырёх пробах в порядке из `SETTINGS`. В `summary.csv` у строки `mean` ранг `rank7` относится к средней потере, `mean_rank7` — среднее трёх рангов. `select` в ранжировании не участвует.

## Получить прогноз SGEMM без установки библиотек

Файл [select.json.gz](../../results/244/select.json.gz) содержит 601 дерево, начальную константу, допустимые значения столбцов и пять искусственных примеров. Модель `select` выбрана на внутреннем разрезе 243011. Событие — медиана времени выполнения до 100 мс включительно. Набор отдельных параметров не гарантирует допустимость их сочетания на устройстве. Страница и Python-пример не запускают вычисление на GPU.

~~~python
from math import exp
from research.horizon244 import witness as w

doc = w.load()
examples = [row["x"] for row in doc["examples"]]
z = examples[4]
refs = [examples[i] for i in (1, 3, 0, 2)]
f, b, values = w.matrix(doc, z, refs)
print(doc["names"], float(f), 1 / (1 + exp(-float(f))))
proof = w.signed_radius(values, b, 2)
assert w.verify_ranking(proof, values, b, 2)
print(float(proof.radius), proof.critical)
~~~

`matrix` суммирует сериализованные значения листьев как двоичные дроби без округления и получает точные значения Шепли. В этом примере тройка теряет строгое разделение при переносе около 17,4539 % веса. В [witness.json](../../results/244/witness.json) записаны рациональные веса, ориентация соперника и единственный необходимый множитель. Остальные 65 направлений исключаются по верхней оценке. Команда `witness.py` без флагов читает сохранённое свидетельство и проверяет его от модели до границы без повторного поиска. Страница браузера использует двойную точность.

## Окружение для обучения

Проверено на Windows, CPython 3.13.1. Используйте [зафиксированные версии](../../env/regularization/uv.lock). Один процесс ведёт одну подгонку в одном потоке.

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path src).Path
& $py -m research.horizon244.search
if ($LASTEXITCODE) { throw '244 search' }
& $py -m research.horizon244.run
if ($LASTEXITCODE) { throw '244 refit' }
$tests = (Get-ChildItem -Path 'tests/test_horizon*244*.py' -File).FullName
& $py -m pytest -q @tests
~~~

Первые два модуля без флагов сверяют происхождение входов, решения и журналы. Тесты сопоставляют вклад каждого поля с полным перебором коалиций на малых деревьях, устойчивость с линейным программированием, а формулы для всех начальных подмножеств с прямым поиском. Два теста полной подгонки включаются отдельно после подготовки данных. Тест расчётов страницы Select использует Node.js при наличии в PATH. Проверено на версии 22.23.2. Для просмотра страницы он не нужен.

## Применение на числовой таблице

Класс `AdaptiveCanopyBoost` реализует дополнительный вариант `select`. Для двух режимов `canopy` и `free` он проверяет по два сочетания глубины и темпа. Выбирает первый минимум внутренней Log Loss, затем заново учит **одну** модель на всех строках, переданных в `fit`. Для небольшого примера ниже задаём 100 шагов. В самом эксперименте максимум равен 1 536, терпение ранней остановки равно 50.

~~~python
import numpy as np
from boostpaths.horizon_paths import AdaptiveCanopyBoost

rng = np.random.default_rng(42)
x = rng.normal(size=(5000, 7))
a, b = x[:, 0] > 0, x[:, 1] > 0
p = .14 + .39 * (a ^ b) + .22 * a + .19 * (x[:, 4] > 0)
y = (rng.random(len(x)) < p).astype(int)

clf = AdaptiveCanopyBoost(n_estimators=100)
clf.fit(x[:4000], y[:4000], validation_indices=np.arange(3200, 4000))
print(clf.mode_, clf.max_depth_, clf.learning_rate_, clf.n_estimators_)
print(clf.predict_proba(x[4000:4003]))
z = x[4000:4003]
base, phi, limits = clf.audit(z, references=x[:8], m=4, k=3, slack=1e-10)
np.testing.assert_allclose(base + phi.sum(axis=1), clf.decision_function(z),
                           rtol=0., atol=1e-10)
for limit in limits:
    print(limit.distance, limit.selected, limit.outside, limit.weights)
~~~

Передавайте конечные числовые поля и два класса. Идентификаторы строк `validation_indices` относятся только к обучающему массиву. Без них по умолчанию отводится стратифицированная пятая часть. Для временных и групповых разрезов задавайте индексы явно. Внешний тест оставляйте за пределами `fit`. `predict_proba` возвращает два столбца в порядке `classes_`. Константа и вклады объясняют логит второго класса. Для одного вектора опоры доступен `clf.explain(z, reference=x[0])`. Схема хранения узлов приведена в [инструкции 243](../canopy243/reproduce.md).

Аудит усредняет вклады по первым `m` строкам, остальные строки образуют резерв. `distance` показывает минимальную массу переноса, при которой нарушается строгое разделение тройки с сохранением знаков. `weights` даёт конкретное распределение для этого объекта. Бесконечность означает недостижимость в этом пуле. Для `fixed=False` средний логит опор может меняться. Если полей меньше четырёх, задайте `k` от 1 до числа полей минус один. Группу взаимосвязанных столбцов можно задать общим номером в `groups`, с нумерацией от нуля без пропусков. Подстановки могут порождать нереалистичные комбинации.

## Точная граница для одной пары

Перебор граней в `audit` рассчитан на малые пулы. Число подмножеств растёт как $\binom{n}{m}$. Для одного заранее выбранного линейного контраста доступно вычисление в рациональной арифметике. В примере вклад первого поля сравниваем со вторым у аддитивной модели. Начальные две строки имеют суммарный вес 1.

~~~python
from fractions import Fraction
from boostpaths.horizon_paths import margin_radius
from boostpaths.horizon_paths.window import initial_rate

gap = [1, 1, -3, -3]
baseline = [0, 0, -1, 2]
answer = margin_radius(gap, baseline, 2)
assert answer.radius == Fraction(1, 4)
assert initial_rate(gap, baseline, 2).rate == 4
print(answer.weights, answer.multiplier)
~~~

`radius=None` соответствует недостижимости. `initial_rate` вычисляет максимальную потерю запаса на единицу переноса до бюджета $1/m$. Чтобы решить задачу для всего рейтинга точным скалярным алгоритмом, требуется проверить оба направления каждого соперника для каждого ведущего поля, учитывая исходный знак и допуск. В эксперименте среди всех контрастов выбирает геометрический алгоритм в двойной точности. При конечном положительном результате отдельно проверяется выбранный контраст.

### Проверка сразу всех соперников

Отдельный модуль [ranking.py](../../src/boostpaths/horizon_paths/ranking.py) принимает таблицу вкладов по опорам для одного объекта. Числа с плавающей точкой он рассматривает как точные двоичные дроби. Пример продолжает обучение выше.

~~~python
from boostpaths.horizon_paths.ranking import signed_radius, verify_ranking

parts = [clf.explain(z[:1], reference=row) for row in x[:8]]
b8 = [base for base, _ in parts]
a8 = [phi[0] for _, phi in parts]
proof = signed_radius(a8, b8, 4, k=3, slack=1e-10)
assert verify_ranking(proof, a8, b8, 4, k=3, slack=1e-10)
print(proof.critical, proof.radius, len(proof.bounds))
~~~

Для показанного примера `critical=(4, 3, 1)`. Первое число указывает на выбранный столбец, второе на соперника, третье на направление соперника. Число проверенных направлений равно 24. Для двух из них записаны множители. Для остальных хватило оценки возможного изменения вклада. Верификатор проверяет допустимость весов и все нижние границы без случайного поиска. Он отвергает неполный набор свидетельств. При бесконечном радиусе отсутствуют и веса, и критическая пара.

## Полный повтор

Подготовьте [три таблицы 243](../canopy243/sources.md) и два файла `jannis` и `jannis_splits` по [инструкции 239](../shift239/sources.md). Общий загрузчик 239 скачивает ещё две задачи. Если файлы уже есть, пропустите соответствующий вызов загрузчика. Выполняйте дальнейшие команды в том же окружении.

~~~powershell
& $py -m research.canopy243.data --fetch
if ($LASTEXITCODE) { throw '243 data' }
& $py -m research.shift239.inputs --download
if ($LASTEXITCODE) { throw '239 inputs' }
$env:BOOSTPATHS_244_AUDIT = '1'
& $py -m pytest -q @tests
if ($LASTEXITCODE) { throw '244 tests' }
& $py -m research.horizon244.search --replay --workers 18
if ($LASTEXITCODE) { throw '244 validation replay' }
& $py -m research.horizon244.run --replay --workers 7
if ($LASTEXITCODE) { throw '244 refit replay' }
& $py -m research.horizon244.certificates --replay --workers 14
if ($LASTEXITCODE) { throw '244 certificates' }
& $py -m research.horizon244.portable --refit
~~~

При ограниченной памяти уменьшите число процессов. На исходной машине 64 ГБ. Все три команды `--replay` используют опубликованный журнал и не заменяют его. Первая повторяет все 293 подбора и сверяет кривые, вторая повторяет 112 окончательных подгонок с зафиксированными решениями, заново рассчитывает объяснения и парные разности. Третья заново учит те же модели, сверяет хеши таблиц вкладов и проверяет каждую тройку рациональной арифметикой при двух ограничениях на фон. Эта проверка добавлена после регистрации и не участвует в подборе. Последняя команда повторяет экспорт первого выбранного ансамбля SGEMM. Таймеры меняются и в сравнение не входят. При изменении платформы или окружения численные расхождения могут повлиять на дискретные решения.

Для исследования с нуля в отдельной копии без результатов 244 предусмотрены `search --freeze`, `search --build`, `run --freeze`, `run --build` и `certificates --build` в таком порядке. Они записывают исходные регистрации и журналы. Полные имена модулей те же, что в командах повтора. Учитываются промежуточные записи из `outputs/horizon244` по хешу регистрации, используйте пустой каталог. Сводки создаёт `tables.py --build`, остальные материалы — `scale.py`, `example.py` и `demo.py` с флагом `--build`. Для предиктора последовательно вызовите `-m research.horizon244.portable --build`, `-BS research/horizon244/witness.py --build` и `-BS research/horizon244/predictor.py --build`. Хеши новой регистрации, таймеры и сводки не обязаны совпадать с архивными.

## Рукопись

[Markdown](theory.md) служит источником [PDF](../../output/pdf/FixedBaseline.pdf). Воспроизведение проверяется в отдельном окружении. Для записи в новой копии добавьте `--build`. На сравнение байтов влияют версии шрифтов и рендерера.

~~~powershell
uv run --no-project --python 3.13 --with "matplotlib==3.10.8" --with "reportlab==5.2.0" --with "pypdf==7.4.2" python research/horizon244/paper.py
~~~
