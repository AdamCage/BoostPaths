# 234. Запуск и воспроизведение

[План](plan.md) · [Модель](../../src/boostpaths/collision_paths/model.py) · [Журнал](../../results/234/runs.jsonl) · [Сводка](../../results/234/means.csv) · [Приложение](../../results/234/Collision.html)

Работайте из корня проекта или распакованного архива исследования. Скачивать исходные данные для 234 не нужно. Генератор находится в [модуле запуска](run.py).

## Проверка только стандартной библиотекой

~~~powershell
python -BS research/collision234/verify.py
~~~

Проверяются контрольные суммы, состав 640 заданий, выбор раундов и весов по доступным полям, допустимость счётчиков, одинаковые предложения в согласованных режимах, точные вероятности теста по таблицам частот, статистика парных разностей и байты HTML. [Независимый расчёт](check.py) использует целые биномиальные коэффициенты. Направление берётся из журнала. По одним сводкам нельзя восстановить поиск, прогнозы и истинность вкладов. Для этого предусмотрен повтор с обучением.

## Сводки и тесты

В среде Windows использован CPython 3.13.1 и [замок версий](../../env/regularization/uv.lock). При наличии готовой среды пропустите первую команду. Если это отдельная распакованная копия, задайте `PYTHONPATH` для импорта модели из неё.

~~~powershell
uv sync --frozen --project env/regularization --python 3.13.1
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $py -m research.collision234.run
if ($LASTEXITCODE) { throw '234 tables' }
& $py -m pytest -q tests/test_collision_screen234.py tests/test_collision_branch234.py tests/test_collision_game234.py
if ($LASTEXITCODE) { throw '234 tests' }
~~~

Команда запуска без флагов сверяет исходные файлы и повторно создаёт в памяти три CSV по опубликованному журналу. Проверки [поиска](../../tests/test_collision_screen234.py), [разбиений](../../tests/test_collision_branch234.py) и [игры](../../tests/test_collision_game234.py) включают прямой перебор на малых примерах. В готовом архиве не используйте `--freeze`, `--build` и `--seal`.

## Повторное обучение

В том же сеансе с установленными переменными выполните

~~~powershell
& $py -m research.collision234.run --replay --workers 16
~~~

Число процессов можно уменьшить. Каждое задание независимо. [Исполнитель](../joint115/run.py) сравнивает все сохранённые поля, кроме времени CPU. Показания часов в таблицах остаются от первого прохода. Ожидаемая строка `Replicated 640 fits, excluding timings and memory`. Битовые совпадения могут зависеть от версий библиотек и архитектуры компьютера.

## Небольшой пример

Запустите код в той же среде. Это отдельная демонстрация с иными размерностями и зерном.

~~~python
import numpy as np
from boostpaths.collision_paths import CollisionPathBoost

rng = np.random.default_rng(945)
x = rng.normal(size=(3100, 64))
s = np.sign(x[:, :5])
f = (1.6 + 1.15*s[:, 4])*s[:, :4].prod(1)
y = (rng.random(len(x)) < 1/(1 + np.exp(-f))).astype(int)
model = CollisionPathBoost(n_estimators=24, random_state=2023)
model.fit(x[:3000], y[:3000])
trace = model.collision_["full"]
print(trace["screen"]["fields"], trace["screen"]["passed"], trace["wins"])
bias, phi = model.explain(x[3000:], reference=x[0])
raw = model.decision_function(x[3000:])
np.testing.assert_allclose(bias + phi.sum(1), raw, atol=1e-10, rtol=0)
print(model.predict_proba(x[3000:3003])[:, 1])
~~~

`fields` задаёт номера полей с нуля. `cuts` измеряются в индексах бинов. Поля лучшего кандидата остаются в диагностике, даже если `passed` ложно. Массив `wins` содержит числа побед по глубинам от корня. Вектор `phi` возвращает вклады для исходных полей. Его сумма со смещением равна логиту при выбранной опоре. Категории и пропуски требуют внешнего кодирования.
