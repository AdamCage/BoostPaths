# 233. Три опубликованных тестовых выборки

[Загрузчик](panel.py) сохраняет внешнее разделение авторов. В [065](../decision065/panel65.py) для Dota и Scania использовали только файлы обучения, в [088](../holdout088/sources.md) для `cellquality` оставили только `case = Train`. По коду загрузки и архивам проекта прежнего использования этих трёх тестовых частей при подгонке или сравнении моделей не обнаружено. Обучающие данные знакомы. Тестовые метки опубликованы, при подготовке проверены их коды и частоты. Независимого хранителя нет.

На каждом источнике оба запуска используют один и тот же внешний тест. Единица сравнения между источниками — задача. В таблице каждая пара чисел показывает размер части и число единиц.

| Задача | Полей | Обучение целиком | Внутреннее обучение `tr` | Валидация `va` | Тест |
|---|---:|---:|---:|---:|---:|
| dota | 113 | 92 650 / 48 782 | 74 120 / 39 026 | 18 530 / 9 756 | 10 294 / 5 502 |
| scania | 170 | 60 000 / 1 000 | 48 000 / 800 | 12 000 / 200 | 16 000 / 375 |
| cellquality | 56 | 1 009 / 373 | 807 / 298 | 202 / 75 | 1 010 / 346 |

## Что измеряет каждая задача

**dota.** Stephen Tridgell, [Dota2 Games Results, UCI 367](https://archive.ics.uci.edu/dataset/367/dota2+games+results), 2016, [DOI](https://doi.org/10.24432/C5W593), CC BY 4.0. Разделение задают `dota2Train.csv` и `dota2Test.csv`. Единица означает победу команды с кодом +1. Из 117 столбцов исключены исход, кластер сервера, режим и тип игры. Оставлены 113 полей выбора героев со значениями −1, 0, +1. Все 102 944 матча удовлетворяют проверке пяти героев у каждой команды. Наблюдения относятся к двум часам 13 августа 2016 года. Нельзя исключить общих игроков или судить о переносе на другой игровой баланс.

**scania.** Scania CV AB, [APS Failure at Scania Trucks, UCI 421](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), 2016, [DOI](https://doi.org/10.24432/C51S51). Карточка UCI указывает CC BY 4.0, описание Scania в исходном материале также указывает GPL-3.0-or-later. Файлы `aps_failure_training_set.csv` и `aps_failure_test_set.csv` содержат по 171 столбцу вместе с `class`. У `pos` отказал определённый компонент пневмосистемы, у `neg` неисправность связана с другими системами. Задача касается типа уже зарегистрированного отказа. По ней нельзя оценить риск будущей поломки для произвольного грузовика. Идентификаторы техники отсутствуют. Помимо log loss, [скрипт 233](run.py) учитывает конкурсную стоимость `10 × FP + 500 × FN` при фиксированном решении `p > 1/51` (логит строго выше `−ln(50)`). Это два разных критерия.

**cellquality.** [Hill, LaPan, Li и Haney, 2007](https://doi.org/10.1186/1471-2105-8-340), представление [modeldata, cells](https://modeldata.tidymodels.org/reference/cells.html) из [закреплённой версии Rdatasets](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/modeldata/cells.html). Оценивается качество сегментации на изображении, `WS` кодируется единицей, `PS` нулём. Поле `case` задаёт исходные части `Train` и `Test`. В описании упомянуты 119 измерений. Для таблицы пакета авторы удалили дискретные варианты ряда признаков и сдвинули пять полей на единицу. В примере `str(cells)` у пакета 58 столбцов вместе с `case` и `class`. В закреплённом CSV 59 столбцов с дополнительным `rownames`. После удаления трёх служебных полей остаются **56 числовых признаков** в том же порядке, что в [088](../holdout088/panel.py). Повторно преобразования пакета не применяем. По этим полям нельзя проверить общие исходные изображения и партии между частями.

## Разрезы и ограничения объяснений

В каждом запуске `train_test_split` делит индексы опубликованной обучающей части с `test_size=0.2`, стратификацией по её меткам и `random_state` 233011 или 233021. Оба массива индексов отсортированы. Для каждого теста фиксируем порядок через `np.random.default_rng(233000).permutation(n_test)` без обращения к меткам. Целиком сохраняем строки теста и их связь с метками.

В Scania пропущено 850 015 значений в обучении и 228 680 в тесте. Для каждого поля код пропуска равен минимуму наблюдаемых значений **только на tr** минус единица. Этот же код используется в `va` и тесте, дополнительные индикаторы отсутствуют. За пределами `tr` встречаются наблюдения ниже кода. Загрузчик проверяет, что точных совпадений кода с наблюдаемым значением нет, и останавливается при конфликте. При смене семени в Scania меняется представление части пропусков и хеш данных. Состав и порядок тестовых примеров остаются прежними. У остальных двух таблиц пропусков нет. На всех шести загрузках после преобразований нет одинаковых полных профилей признаков ни внутри частей, ни между ними.

Для [проверки объяснений](../external101/run.py) берут первые 32 тестовых объекта после фиксированной перестановки. Среди них 21 положительный в Dota, один в Scania и девять в `cellquality`. Поэтому показатели объяснений на Scania характеризуют преимущественно отрицательный класс. На полном тесте измеряется качество прогнозов. При [маскировании](../explain079/attribution.py) по трём ведущим группам сравнивают абсолютное изменение логита с результатом 16 случайных троек на четырёх резервных опорных строках.

Вектор `groups = arange(p)` задаёт отдельную группу для каждого столбца. При замене групп значениями опорной строки в Dota могут нарушиться размеры команд, в Scania — связи между интервалами одной гистограммы и структура пропусков, в `cellquality` — геометрические связи между измерениями. Вклады и проверки маскированием характеризуют реакцию модели на эти замены. Даже точное разложение логита не гарантирует реалистичности смешанных строк или причинной интерпретации.

## Воспроизведение из исходных файлов

Выполняйте команды PowerShell из корня проекта в [среде регуляризации](../peel229/reproduce.md). Загрузчик сам к сети не обращается. Хеши относятся к байтам ZIP или CSV до распаковки и разбора.

| Файл в проекте | SHA-256 |
|---|---|
| [`outputs/decision065/data/367.zip`](https://archive.ics.uci.edu/static/public/367/dota2+games+results.zip) | `5bf3d2fe75c55ffba506f4aaee0d88684aa8e651f622ff32a0ec7928ae476717` |
| [`outputs/decision065/data/421.zip`](https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip) | `5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89` |
| [`outputs/holdout088/modeldata_cells.csv`](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/modeldata/cells.csv) | `69d9aed0bd25f8614d622287ea49d3f18fc898e838b3bcefdf9dca52deb1e249` |

Если файлов нет, следующий блок получает только недостающие. Перед созданием файла сверяется SHA-256. При расхождении нужна точная версия исходника. Существующий кэш остаётся без изменений.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
@'
from hashlib import sha256
from urllib.request import urlopen
from research.official233.panel import ROOT, SOURCES

urls = {
    "dota": "https://archive.ics.uci.edu/static/public/367/dota2+games+results.zip",
    "scania": "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
    "cellquality": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
                    "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/modeldata/cells.csv"),
}
for task, (name, expected) in SOURCES.items():
    path = ROOT / name
    cached = path.exists()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(urls[task], timeout=180) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{task} SHA-256 mismatch")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    print(task, "cached" if cached else "downloaded")
'@ | & $py -B -
~~~

Для автономной проверки данных достаточно следующего блока. Он вызывает `load` для всех пар задачи и семени, проверяет повторяемость порядка теста и печатает только размеры и контрольные суммы. Обучение моделей не запускается.

~~~powershell
$py = 'env/regularization/.venv/Scripts/python.exe'
@'
from research.official233.panel import TASKS, SEEDS, load

for task in TASKS:
    orders, splits = set(), set()
    for seed in SEEDS:
        (x, y, test, yt, tr, va, groups), s = load(task, seed)
        orders.add(s["test_order_hash"])
        splits.add(s["split_hash"])
        print(task, seed, x.shape, test.shape, len(tr), len(va),
              s["data_hash"], s["split_hash"])
    if len(orders) != 1 or len(splits) != len(SEEDS):
        raise ValueError(f"{task} split mismatch")
'@ | & $py -B -
~~~
