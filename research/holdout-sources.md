# 028. Внешняя проверка на 22 задачах UCI

В [загрузчике](../src/boostpaths/holdout_data.py) зафиксированы 22 источника и правила подготовки **до сравнения моделей на этих задачах**. После очистки и ограничения размера остаются 30 993 строки. Вес задачи при анализе не должен зависеть от числа строк. Для перепроверки сохранены SHA-256 исходных CSV и общий SHA-256 подготовленных массивов. В репозитории нет исходных строк этой серии.

## Границы выборки

Это целевой подбор из [каталога UCI с доступными CSV](https://archive.ics.uci.edu/api/datasets/list?filter=python). Условия включения — самостоятельная таблица с исходной двоичной меткой, открытым описанием, DOI и лицензией CC BY 4.0, минимум 200 уникальных профилей после преобразований и до 50 закодированных признаков. Взяты задачи разных размеров, баланса и предметных областей. Отбор ручной, без обучения моделей и просмотра их качества. Выборка не случайна и не исчерпывает каталог.

- Исключены четыре [таблицы разработки](cohorts.md), их варианты, другие версии тех же объектов и многоклассовые ответы. Например, для кредитных заявок берём только UCI 27 из группы 27/28/143, для данных Wisconsin только UCI 17 из группы 15/16/17. В UCI 22 длина заголовка отличается от числа полей, эта таблица исключена.
- По карточкам источников нет установленных общих исходных наблюдений между выбранными таблицами. Одинаковая тематика возможна. Например, UCI 17, 43 и 161 описывают соответственно измерения клеток, выживание после операции и маммограммы из разных исследований. В UCI 176 и 350 один автор, но изучаются доноры и держатели кредитных карт. Одобрение заявки в UCI 27 и просрочка платежа в UCI 350 имеют разные исходы.
- Среди 22 задач есть [симуляция MAGIC](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) и [перечисление игровых позиций](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame). Остальные 20 основаны на наблюдениях. Девять клинических задач — 17, 43, 161, 225, 277, 329, 519, 529 и 915. UCI 176 описывает поведение доноров. Доля медицинских источников ограничивает перенос выводов.
- Разбиения по строкам оценивают перенос на новые профили в той же таблице. Возможны зависимые измерения, похожие объекты, пары снимков одного человека и симметрии игровых позиций. Отсутствие повторов X не позволяет установить независимость пациентов, сессий или партий. Для медицинских задач здесь нет проверки пригодности к клиническому применению.

## Подготовка данных

1. Сверяем SHA-256 каждого файла до чтения. Исключаем целевую колонку по имени, идентификаторы и столбцы из перечня ниже. Читаем поля по позиции, поскольку в UCI 329 два разных столбца названы `exudate3`.
2. В UCI 27, 161 и 225 удаляем записи с пропусками в оставшихся признаках. В UCI 105 неуказанный голос сохраняем отдельной категорией. Средние и другие статистики по всем строкам для заполнения не вычисляем.
3. Оставляем числовые величины в исходном масштабе, бинарные текстовые поля переводим в 0 и 1. Для номинальных категорий используем индикаторы по фиксированным словарям в коде. Например, в UCI 27 предусмотрен документированный, но отсутствующий в файле уровень `A4 = t`. Кодирование не зависит от выделения теста и ответов.
4. Как и в [прежних выборках](cohorts.md), из точных совпадений всех закодированных признаков X сохраняем первую строку в порядке источника, даже если у профиля есть разные ответы. Это исключает идентичные X между частями разбиения. Меняются частоты профилей и иногда классов. Если порядок источника связан с меткой, первая запись может систематически представлять один ответ. Число профилей с обоими ответами указано ниже.
5. Перемешиваем уникальные строки при помощи `numpy.random.Generator(PCG64(280000 + uci_id)).permutation(n)`, берём первые 3000 или все, если их меньше. Лимит сдерживает стоимость обучения и действует одинаково для всех методов. В отборе строк нет стратификации. Возвращаем X в `float64`, y в `int8` с кодами 0 и 1. Формирование разбиений для обучения и оценки выполняется отдельно.

## Какие признаки исключены

- **17 и 350** — поле `ID`. В 350 для `X3` и `X4` заданы индикаторы всех кодов категорий.
- **52, 94, 176** — в 52 исключён постоянный `Attribute2`. В 94 оставлены 48 частот слов `word_freq_*` без частот символов и статистик прописных букв. В 176 убран `Monetary`, кратный числу донаций.
- **161, 329** — исключены врачебная оценка `BI-RADS` в 161 и результаты готовых алгоритмов `pre_screening` и `am_fm_classification` в 329.
- **327** — исключён `statistical_report`, который может отражать внешнюю разметку. Задача использует готовые табличные признаки.
- **468** — удалён `PageValues` из-за возможной связи с данными о транзакциях. Также удалены коды `OperatingSystems`, `Browser`, `Region`, `TrafficType` для ограничения размерности. Остальные признаки описывают сессию в целом. Этот опыт не оценивает прогноз в момент её начала.
- **519, 915** — удалены длительность наблюдения `time`, ответ на лечение `Response` и сводная оценка риска `Risk`. В 519 исход наблюдался в течение разных сроков. Двоичная классификация не учитывает цензурирование.
- **563** — исключены статус абонента `Status`, агрегат `Customer Value` и дублирующая возраст группа `Age Group`.

Проверка по заголовкам и описаниям не выявила оставшихся явных идентификаторов или копий цели. Для подготовленных выборок также проверено, что ни один отдельный признак не разделяет два класса одним порогом без ошибок. Этот контроль не исключает скрытые связи или использование информации, недоступной в конкретный момент реального прогноза.

## Состав панели

«Полные» — число строк после обработки пропусков. «Конфликты» — число уникальных X с обоими классами до ограничения размера. Столбцы справа описывают фактическую задачу после ограничения размера.

| Код | UCI | Исходных | Полные | Уникальных X | Конфликты | Строк × признаков | Класс 1 | Число единиц |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `wdbc` | [17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 569 | 569 | 569 | 0 | 569 × 30 | `Diagnosis = M` | 212 |
| `approval` | [27](https://archive.ics.uci.edu/dataset/27/credit+approval) | 690 | 653 | 653 | 0 | 653 × 43 | `A16 = +` | 296 |
| `haberman` | [43](https://archive.ics.uci.edu/dataset/43/haberman+s+survival) | 306 | 306 | 283 | 6 | 283 × 3 | `survival_status = 2` | 79 |
| `ionosphere` | [52](https://archive.ics.uci.edu/dataset/52/ionosphere) | 351 | 351 | 350 | 0 | 350 × 33 | `Class = g` | 225 |
| `spam` | [94](https://archive.ics.uci.edu/dataset/94/spambase) | 4601 | 4601 | 3820 | 11 | 3000 × 48 | `Class = 1` | 1135 |
| `tictactoe` | [101](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) | 958 | 958 | 958 | 0 | 958 × 27 | `class = positive` | 626 |
| `votes` | [105](https://archive.ics.uci.edu/dataset/105/congressional+voting+records) | 435 | 435 | 342 | 0 | 342 × 48 | `Class = republican` | 117 |
| `magic` | [159](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 19020 | 19020 | 18905 | 0 | 3000 × 10 | `class = g` | 1928 |
| `mammography` | [161](https://archive.ics.uci.edu/dataset/161/mammographic+mass) | 961 | 831 | 424 | 63 | 424 × 11 | `Severity = 1` | 201 |
| `donation` | [176](https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center) | 748 | 748 | 502 | 31 | 502 × 3 | `Donated_Blood = 1` | 131 |
| `liver` | [225](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | 583 | 579 | 566 | 0 | 566 × 10 | `Selector = 1` | 404 |
| `thoracic` | [277](https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data) | 470 | 470 | 470 | 0 | 470 × 27 | `Risk1Yr = T` | 70 |
| `phishing` | [327](https://archive.ics.uci.edu/dataset/327/phishing+websites) | 11055 | 11055 | 5626 | 63 | 3000 × 29 | `result = -1` | 1560 |
| `retinopathy` | [329](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) | 1151 | 1151 | 1146 | 0 | 1146 × 17 | `Class = 1` | 606 |
| `taiwan` | [350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30000 | 30000 | 29944 | 21 | 3000 × 32 | `Y = 1` | 700 |
| `pulsar` | [372](https://archive.ics.uci.edu/dataset/372/htru2) | 17898 | 17898 | 17898 | 0 | 3000 × 8 | `class = 1` | 282 |
| `shoppers` | [468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) | 12330 | 12330 | 11728 | 2 | 3000 × 23 | `Revenue = TRUE` | 482 |
| `failure` | [519](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) | 299 | 299 | 299 | 0 | 299 × 11 | `death_event = 1` | 96 |
| `diabetes` | [529](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) | 520 | 520 | 251 | 0 | 251 × 16 | `class = Positive` | 173 |
| `rice` | [545](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) | 3810 | 3810 | 3810 | 0 | 3000 × 7 | `Class = Cammeo` | 1278 |
| `churn` | [563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) | 3150 | 3150 | 2826 | 22 | 2826 × 10 | `Churn = 1` | 435 |
| `thyroid` | [915](https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence) | 383 | 383 | 354 | 1 | 354 × 42 | `Recurred = Yes` | 107 |

## Воспроизведение

Из корня проекта в окружении с зафиксированной версией NumPy выполните

```sh
python -m boostpaths.holdout_data
python -m pytest -q tests/test_holdout_data.py
```

Первая команда скачивает только отсутствующие CSV по адресам вида `https://archive.ics.uci.edu/static/public/{uci_id}/data.csv`. Каталог `outputs/holdout-data/` исключён из Git. Последующие запуски при полном кэше работают без сети. При несовпадении SHA-256 загрузчик останавливается. Для воспроизведения нужен оригинальный снимок, соответствующий сохранённой сумме. Подмена версии или исключение задачи изменит панель.

Общий SHA-256 равен `e7f8c889b2711fd54e9dd96731c439d97a8f3dacd2bd4dc56c72291b020736fc`. Для каждой задачи в порядке UCI ID в хеш последовательно поступают её код ASCII, нулевой байт, X в порядке строк в формате little-endian float64 и y в int8. [Тесты](../tests/test_holdout_data.py) работают офлайн на искусственных примерах.

## Атрибуция

Все 22 карточки UCI Machine Learning Repository при подготовке панели указывали [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Ссылки на карточки приведены в таблице, изменения описаны выше. Ниже указаны авторы из метаданных репозитория и постоянные ссылки DOI. Для карточек без указанных авторов приведено название репозитория.

- **17** William Wolberg, Olvi Mangasarian, Nick Street, W. Street (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B).
- **27** J. R. Quinlan (1987). [Credit Approval](https://doi.org/10.24432/C5FS30).
- **43** S. Haberman (1976). [Haberman's Survival](https://doi.org/10.24432/C5XK51).
- **52** V. Sigillito, S. Wing, L. Hutton, K. Baker (1989). [Ionosphere](https://doi.org/10.24432/C5W01B).
- **94** Mark Hopkins, Erik Reeber, George Forman, Jaap Suermondt (1999). [Spambase](https://doi.org/10.24432/C53G6X).
- **101** David Aha (1991). [Tic-Tac-Toe Endgame](https://doi.org/10.24432/C5688J).
- **105** UCI (1987). [Congressional Voting Records](https://doi.org/10.24432/C5C01P).
- **159** R. Bock (2004). [MAGIC Gamma Telescope](https://doi.org/10.24432/C52C8B).
- **161** Matthias Elter (2007). [Mammographic Mass](https://doi.org/10.24432/C53K6Z).
- **176** I-Cheng Yeh (2008). [Blood Transfusion Service Center](https://doi.org/10.24432/C5GS39).
- **225** Bendi Ramana, N. Venkateswarlu (2022). [ILPD (Indian Liver Patient Dataset)](https://doi.org/10.24432/C5D02C).
- **277** Marek Lubicz, Konrad Pawelczyk, Adam Rzechonek, Jerzy Kolodziej (2014). [Thoracic Surgery Data](https://doi.org/10.24432/C5Z60N).
- **327** Rami Mohammad, Lee McCluskey (2012). [Phishing Websites](https://doi.org/10.24432/C51W2X).
- **329** Balint Antal, Andras Hajdu (2014). [Diabetic Retinopathy Debrecen](https://doi.org/10.24432/C5XP4P).
- **350** I-Cheng Yeh (2009). [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H).
- **372** Robert Lyon (2015). [HTRU2](https://doi.org/10.24432/C5DK6R).
- **468** C. Sakar, Yomi Kastro (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q).
- **519** UCI (2020). [Heart Failure Clinical Records](https://doi.org/10.24432/C5Z89R).
- **529** UCI (2020). [Early Stage Diabetes Risk Prediction](https://doi.org/10.24432/C5VG8H).
- **545** UCI (2019). [Rice (Cammeo and Osmancik)](https://doi.org/10.24432/C5MW4Z).
- **563** UCI (2020). [Iranian Churn](https://doi.org/10.24432/C5JW3Z).
- **915** Shiva Borzooei, Aidin Tarokhian (2023). [Differentiated Thyroid Cancer Recurrence](https://doi.org/10.24432/C5632J).
