# Проверка расчётов к рецензии 036–041

[Рецензия](peer-review-036-041.md) · [Записка руководителя](supervision-after-041.md) · [План дальнейших исследований](temporal-agenda.md)

Эти расчёты выполнены **после** изучения результатов. Они помогают выбрать следующий вопрос. Исходные протоколы и принятые по ним решения сохраняются. Оба фрагмента можно выполнить отдельно из корня проекта в Python 3.13 со стандартной библиотекой. Они читают агрегаты версии [v0.22.0](https://github.com/AdamCage/BoostPaths/releases/tag/v0.22.0).

## 041. Константные прогнозы и предел выбора старта

У выбранных моделей `lgb_history` и `lgb_zero` в двух окнах SBA все прогнозы равны 0,5. Для связи с кривизной отдельно вычисляем модуль изменения Log Loss и только его рост. В каждой группе окно × профиль все 28 пар удовлетворяют допускам [041](protocols/041.md), поэтому одинаковый вес каждой пары здесь даёт тот же итог, что и последовательное усреднение по группам. Величина вклада смешанных пар — доля в сумме знаковых разностей. При расчёте потолка выбора старта используем дальний холдаут задним числом.

```python
from collections import defaultdict
from csv import DictReader
from itertools import combinations
from math import isclose, log
from pathlib import Path
from statistics import mean

def rows(name):
    with (Path('results/041') / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(DictReader(f))

def key(r):
    return r['source'], r['window'], r['method'], r['start']

profiles = ('free', 'bounded', 'conservative')
methods = ('lgb_history', 'lgb_zero')
metrics, windows = rows('metrics'), rows('windows')
chosen = [r for r in windows if r['horizon'] == 'far']
fail = [r for r in chosen if r['source']=='sba' and r['method'] in methods
        and float(r['trees']) == 1 and float(r['leaves']) == 1]
assert {(r['method'], r['window']) for r in fail} == {
    (m, i) for m in methods for i in ('12', '13')}
for r in fail:
    def belongs(z):
        return all(z[k] == r[k] for k in ('source', 'window', 'method'))
    model = [z for z in metrics if belongs(z)]
    grid = [z for z in rows('validation') if belongs(z)]
    assert len(model)==5 and len(grid)==30
    assert all(isclose(float(z['loss']), log(2), abs_tol=1e-12, rel_tol=0)
               for z in model + grid)
    assert all(float(z['predicted']) == float(z['auc']) == 0.5 for z in model)
    print(r['method'], 2007 + int(r['window']), 'constant, 30 validation losses = log(2)')
delta = [r for r in rows('contrasts') if r['source']=='sba' and r['horizon']=='far'
         and r['contrast']=='lgb_history_minus_lgb_standard']
for f in ('holdout', 'spread'):
    full = [float(r[f]) for r in delta]
    before = [float(r[f]) for r in delta if int(r['window'])<12]
    print(f, 'all / first 12 / share of last two', mean(full), mean(before),
          1 - sum(before)/sum(full))

first = {key(r): int(r['first_leaves']) == 1 for r in rows('first_step')}
counts = [float(r['trees']) for r in metrics if r['period']=='train'
          and r['source']=='sba' and r['method'] in profiles]
assert len(counts) == 336 and sum(t == 80 for t in counts) == 299
assert sum(74 <= t <= 79 for t in counts) == 37
far = {key(r): float(r['loss']) for r in metrics if r['period']=='far'}
groups = defaultdict(list)
for r in metrics:
    if r['period']=='train' and r['method'] in profiles:
        groups[key(r)[:3]].append((float(r['C']), key(r)))
gaps = {key(r): float(r['future']) for r in rows('gaps') if r['horizon']=='far'}
for source in ('sba', 'prosper'):
    gain, restricted, absolute, deterioration, cross = [], [], [], [], []
    for r in chosen:
        if r['source'] != source or r['method'] not in profiles:
            continue
        group = (source, r['window'], r['method'])
        ordered = sorted(groups[group])
        best = (*group, r['selected'])
        assert len(ordered) == len({c for c, k in ordered}) == 8
        gain.append(far[best] - min(far[k] for c, k in ordered))
        restricted.append(far[best] - min(far[k] for c, k in ordered if first[k]==first[best]))
        for (_, a), (_, b) in combinations(ordered, 2):
            absolute.append(abs(gaps[b])-abs(gaps[a]))
            deterioration.append(max(gaps[b], 0)-max(gaps[a], 0))
            if first[a] != first[b]:
                cross.append(absolute[-1])
    print(source, 'best possible gain / same first type', mean(gain), mean(restricted))
    print(source, 'pairs / absolute / deterioration', len(absolute),
          mean(absolute), mean(deterioration))
    print(source, 'mixed pairs / share of signed total', len(cross), sum(cross)/sum(absolute))
```

Контрольные значения для SBA. Два последних окна дают 99,86% суммарного изменения потери и 84,52% суммарного изменения разброса `history` относительно встроенной цели. Предел выигрыша по дальнему холдауту внутри восьмёрок равен 0,000243, при сохранении типа первого дерева 0,000132. Пары разного типа дают 90,72% суммарной разности модулей изменения. Средняя разность положительных частей изменения составляет +0,00000071.

## 038. От ошибки прогноза к выбору одного старта

В [таблице прогнозов](../results/038/predictions.csv.gz) столбец `C` содержит прогноз величины изменения с учётом кривизны. Его минимум может соответствовать любому значению самой кривизны. Разложение суммы квадратов использует вложенные средние по историям, профилям и стартам. В каждой истории три профиля по восемь стартов. В расчёт среднего включены и совпавшие решения.

```python
from collections import defaultdict
from csv import DictReader
from gzip import open as gzopen
from statistics import mean

def key(r):
    return r['world'], r['rep'], r['method']

def rows(name):
    with gzopen('results/038/' + name + '.csv.gz', 'rt', encoding='utf-8') as f:
        yield from DictReader(f)

pred, loss = defaultdict(list), {}
for r in rows('predictions'):
    if r['horizon']=='x15':
        pred[key(r)].append(r)
for r in rows('metrics'):
    if r['period'] in ('validation', 'test', 'x15'):
        loss[key(r), int(r['start']), r['period']] = float(r['loss'])

history, target, effects = defaultdict(list), {}, {}
for k, group in pred.items():
    target[k] = [float(r['target']) for r in group]
    history[k[:2]].extend(target[k])
    assert sorted(int(r['start']) for r in group) == list(range(8))
    def pick(f):
        return min((float(r[f]), int(r['start'])) for r in group)[1]
    a, b = pick('C'), pick('base')
    v = min((loss[k, s, 'validation'], s) for s in range(8))[1]
    effects[k] = (int(a!=b), *(loss[k,a,p] - loss[k,s,p]
                                for s in (b, v) for p in ('x15','test')))
mu = mean(y for ys in history.values() for y in ys)
between = sum(len(ys)*(mean(ys)-mu)**2 for ys in history.values())
profile = sum(len(ys)*(mean(ys)-mean(history[k[:2]]))**2 for k, ys in target.items())
within = sum((y-mean(ys))**2 for ys in target.values() for y in ys)
print('variance shares', [z/(between+profile+within) for z in (between, profile, within)])
print('decisions changed', sum(v[0] for v in effects.values()))
print('far, test vs base, then vs validation', [mean(v[i] for v in effects.values()) for i in range(1,5)])
for m in ('free', 'bounded', 'conservative'):
    print(m, mean(v[1] for k,v in effects.items() if k[2]==m))
h = [mean(v[1] for k,v in effects.items() if k[:2]==a) for a in history]
print('better / worse / unchanged', sum(x<0 for x in h), sum(x>0 for x in h), h.count(0))
```

При добавлении C к базовой модели прогноза решение меняется в 65 из 216 групп. Среднее изменение потери на дальнем горизонте относительно выбора без C составило −0,000415. По профилям результат неоднороден, +0,000388 у свободного, −0,000758 при ограничении глубины и −0,000875 у консервативного. В этом сравнении правило выбрано по уже изученным данным. Его перенос требует отдельной проверки.
