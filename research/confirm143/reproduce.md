# Воспроизведение 143–156

[Результаты](../../results/143/Benchmark.html) · [Прогноз и интерпретируемость](manuscript.md) · [Сохранение ведущих полей](../ranks149/manuscript.md) · [Предыдущие серии](../adaptive127/reproduce.md)

## Проверка готовых результатов

Все команды выполняются из корня проекта. Для первой проверки достаточно стандартной библиотеки Python 3.13. Не нужны сеть или данные. [Скрипт](verify.py) независимо восстанавливает ключевые оценки по записям запусков, пересчитывает игры из 150 и сверяет [манифест](../../results/156/manifest.json). Сверка хешей обнаруживает изменения в архиве. Независимого удостоверения даты и самого факта предрегистрации здесь нет. Чтобы проверить предыдущий набор файлов, отдельно запустите вторую команду.

~~~powershell
python -S research/confirm143/verify.py
python -S research/adaptive127/verify.py
~~~

## Окружение

Рабочая платформа Windows, Core i7-14700KF, Python 3.13.1. Версии пакетов зафиксированы в [uv.lock](../../env/regularization/uv.lock). Выполните первую команду при отсутствии среды. При смене процессора и сборки библиотек могут отличаться округления и хеши численных массивов. Проверка сценариев HTML использует Node.js.

~~~powershell
uv sync --frozen --project env/regularization
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
~~~

## Минимальный пример

Код для указанной среды не требует внешних данных. Два столбца объединены в одно поле. Вклад меняется при смене опоры. Сертификат проверяет только состав ведущей тройки по модулю вклада. Для строк с `passed=False` точную тройку берём из полной модели. При локальной проверке получено 50 строк по пять вкладов и 49 успешных сертификатов из 50.

~~~python
import numpy as np
from boostpaths.concentrated import ConcentratedTableBoost
from boostpaths.rank_certificate import RankedTableSnapshot

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 6))
y = (X[:, 0]*X[:, 1]+X[:, 3]-.4*X[:, 5] > 0).astype(int)
groups = np.array([3, 0, 0, 2, 1, 4])
model = ConcentratedTableBoost(random_state=7, n_estimators=18)
model.fit(X[:450], y[:450], groups=groups)
test, ref = X[450:], X[0]
base, phi = model.explain(test, groups=groups, reference=ref)
raw = model.decision_function(test)
np.testing.assert_allclose(base+phi.sum(1), raw, atol=1e-10, rtol=0)
packed = RankedTableSnapshot(budget=.1).capture(model, groups=groups)
_, _, ids, passed, margin = packed.top_set(test, reference=ref, k=3)
top = np.argsort(-abs(phi), axis=1, kind="stable")[:, :3]
np.testing.assert_array_equal(np.sort(ids[passed]), np.sort(top[passed]))
print(phi.shape, passed.sum(), len(passed))
~~~

## Повторное обучение

Для панели 143 требуются исходные данные [A](sources_a.md) и [B](sources_b.md). Загрузчики используют `outputs/confirm143/a` и `outputs/confirm143/b`. Исходные таблицы не включены в результаты. Внешние источники могут изменить содержимое или прекратить доступ. В таком случае нужно восстановить именно исходную версию с совпадающими хешами. Дополнительно необходимы данные [131](../holdout131/sources.md), [135](../135.md) и [151](../million151/plan.md). При воспроизведении на готовом архиве используйте `--replay`. Обучение может занять значительное время. Особенно дорогой этап — нативные категории CatBoost в 146.

~~~powershell
& $py -m research.confirm143.bench --replay --workers 12
& $py -m research.confirm143.stats --check
& $py -m research.confirm143.dashboard --check
& $py -m research.native146.run --replay --workers 6
& $py -m research.native146.run --check
& $py -m research.norm150.run --replay
& $py -m research.sensitivity153.run --replay
& $py -m research.grouped154.run --replay --workers 12
foreach ($study in 'stream144','scale145','shift147','prune148','ranks149','million151','clusters152','partition155','branch156') {
    & $py -m "research.$study.run" --replay --workers 6
    if ($LASTEXITCODE) { throw $study }
}
~~~

Журналы проверяются без таймеров и памяти. В [155](../155.md) четыре контрольных запуска перенесены из 151 и защищены хешами протокола и журнала. У 151 нет общего хеша всех массивов в одной записи, как в 155. [Смена пути импорта 147 и 148](../147.md) проверяется с обеими регистрациями. [Изменение функции хеширования 151](../151.md) отражено в тестах.

Для проверки с локальными кэшами, включая аудит меток, используются следующие команды.

~~~powershell
$env:BOOSTPATHS_143_AUDIT = '1'
$tests = Get-ChildItem tests -File | Where-Object Name -Match 'test_.*(14[3-9]|15[0-6])'
& $py -m pytest -q @($tests.FullName)
& $py -m research.confirm143.verify
~~~
