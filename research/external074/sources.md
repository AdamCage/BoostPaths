# 074. Новые для проекта открытые таблицы

По [плану проверки](plan.md) модель зафиксирована до отбора этих задач. [Реестр](panel.py) содержит 25 путей к CSV, правила задания классов, исчерпывающие списки признаков и SHA-256 исходных байтов. В выборках 82 389 наблюдений, медиана 1473. Доступны 76 660 различных профилей признаков при подсчёте отдельно внутри каждой таблицы. Вся панель используется для проверки, без отбора по результату методов.

## Как получился состав

Исходный каталог [Rdatasets, версия 1dcc2bf5f9](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/datasets.csv) содержит 3648 карточек. SHA-256 индекса `1e9ef466be15c70e8779d9324f74f7691c8beba68af40a8c93f2f6f2a35c9d9d`. Из них 437 соответствуют фильтру `500 ≤ Rows ≤ 50000`, `5 ≤ Cols ≤ 45`, `n_binary ≥ 1`, `n_numeric ≥ 3`. Бинарное поле в карточке помогает поиску. Целевой класс иногда задан по другому полю с фиксированным порогом. Каталог знаком по [064](../auto064/gate_panel.md).

Среди найденных карточек вручную выбраны исследования с понятным описанием единицы, исхода и небольшого набора признаков. Вручную проверялись документация и поля CSV. Список **целенаправленный**, со значительной долей анкет, бюджетных и медицинских обследований. Состав и правила заданы до первого сравнения моделей на этих данных. Полный процесс ручного отбора по одному лишь фильтру каталога восстановить нельзя. Включение определяется точным списком ниже.

Источники сопоставлены с [реестром разработки](../development-registry.csv), [165 таблицами 070](../renew070/units_sources.csv) и [добавлениями 071](../hybrid071/data.py). Панели 072–073 опираются на тот же прежний пул. Прямых совпадений по идентификаторам таблиц и хешам в просмотренных реестрах нет. Проверка описаний дополняет сравнение имён. Например, YRBSS относится к школьникам, в 071 CDC использовал BRFSS. NMES 1987–88 и прежний MEPS тематически и исторически связаны, волны различны. CHDS отличен от карточки ncbirths из обзора 064. Данные NASS собраны в США, прежние дорожные происшествия DfT относятся к Великобритании. Пакеты R повторяются, конкретные исследования в них различны.

У части респондентов могут быть общие семьи, населённые пункты, школы или обследования. Персональное сопоставление респондентов разных источников невозможно. Открытая проверка не гарантирует независимости ошибок по источникам. Особенно близки задачи учёта визитов к врачу и три задачи о записанном поле. Перевес опросов, повторение тем и небольшой размер выборок ограничивают обобщение.

## Преобразования

* Загрузчик обращается к `csv/{пакет}/{таблица}.csv` зафиксированной версии Rdatasets. Он проверяет байты до разбора и локального кэширования в `outputs/external074`. При несовпадении обработка прерывается. CSV в репозиторий не входят. Для распространения исходных данных нужно проверять условия каждого первоисточника.
* В `chile88` оставлены два определённых ответа Y и N. В `nass` выбирается случайно по одному человеку на ДТП до фильтрации полных строк. Ключ состоит из года, участка и номера происшествия. Номер машины в конце `caseid` отброшен. Строки перемешаны через pandas с `random_state=74000`. Частота положительного класса относится к полученной выборке.
* Удаляются строки с пропуском в выбранных признаках или цели. Для `spainfood` случайно оставлены 15 000 полных строк без возвращения и без учёта класса, `random_state=74000`. Это единственная таблица выше лимита после прочей обработки. Для всех семян состав строк одинаков. Пропуски могут влиять на состав выборки, особенно в GSS.
* Номер строки и идентификаторы исключены. Числа, включая числовые коды и порядковые шкалы, передаются как числа. Текстовые признаки заменяются индикаторами уровней, найденных на внешней тренировочной части. Новому уровню соответствует нулевой блок. Одна матрица доступна всем методам, включая внутренний подбор. Распределение уровней внутренней валидации может влиять на наличие нулевых столбцов в этой матрице.
* Для внешнего разбиения сначала нумеруются различные полные профили исходных признаков в порядке появления. Правило 071 на семенах 74011, 74012, 74013 относит четверть профилей с округлением вверх в тест. Все записи с одинаковым профилем, включая противоречивые метки, удерживаются вместе. Доля тестовых **строк** может отличаться от четверти, например в CES11. После кодирования снова проверяется отсутствие совпадений. При подсчёте потерь внутри выборки все строки имеют равный вес, веса опросов не используются.
* Из `nass` исключены тяжесть травмы и срабатывание подушки. Из `nmes` исключены прочие счётчики обращений. В `medicaid` не используются главные компоненты здоровья, рассчитанные в исходном исследовании. Из `chile88` исключена сводная оценка statusquo, из `essgb` исключены остальные оценки иммиграции и суммарный индекс. В `charter` исключены индикаторы выбора, цена и улов выбранной альтернативы. Остались параметры всех альтернатив. В `flchain` исключены сведения о последующей смерти и длительности наблюдения. В `sopa` исключены имя, штат и позиция по законопроекту.
* Задачи описывают распознавание свойства по профилю на том же срезе. Например, в CHDS используются характеристики ребёнка при рождении, в NASS известны обстоятельства аварии. Данные не позволяют оценивать прогноз до события, причинность, перенос на новые территории или решения в отношении конкретных людей. Чувствительные признаки и цели используются только в агрегированном статистическом сравнении.

## Реестр

Ссылки открывают исходный текст документации той же версии. В столбцах приведены исходное и итоговое число строк, число различных профилей, размерность после кодировки на семени 74011 и число положительных ответов. «Класс 1» задаёт точное условие для каждой отобранной строки.

| Задача | Документация | CSV | Взято | Профили | Признаки | Единицы | Класс 1 | Смысл |
|---|---|---:|---:|---:|---:|---:|---|---|
| affairs | [AER/Affairs](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/AER/Affairs.html) | 601 | 601 | 569 | 10 | 150 | `affairs>0` | Анкета Psychology Today, 1969. Указана хотя бы одна внебрачная связь |
| ausvisits | [AER/DoctorVisits](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/AER/DoctorVisits.html) | 5190 | 5190 | 3658 | 17 | 1049 | `visits>0` | Australian Health Survey, 1977–78. Был визит к врачу |
| nmes | [AER/NMES1988](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/AER/NMES1988.html) | 4406 | 4406 | 4405 | 25 | 865 | `hospital>0` | США, NMES 1987–88. Была госпитализация |
| medicaid | [AER/Medicaid1986](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/AER/Medicaid1986.html) | 996 | 996 | 991 | 13 | 586 | `visits>0` | Medicaid Consumer Survey 1986. Был визит к врачу за время наблюдения |
| spainfood | [Ecdat/BudgetFood](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/Ecdat/BudgetFood.html) | 23972 | 15000 | 14994 | 4 | 1785 | `town=5` | Бюджеты домохозяйств Испании 1980. Самая крупная категория населённого пункта |
| ukbudget | [Ecdat/BudgetUK](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/Ecdat/BudgetUK.html) | 1519 | 1519 | 1519 | 8 | 925 | `children=2` | Британские бюджеты 1980–82. Двое детей |
| ces11 | [carData/CES11](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/carData/CES11.html) | 2231 | 2231 | 582 | 24 | 413 | `abortion=Yes` | Канадское исследование выборов 2011. За запрет абортов |
| chile88 | [carData/Chile](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/carData/Chile.html) | 2700 | 1704 | 1524 | 13 | 837 | `vote=Y` | FLACSO 1988, Чили. Голос «за» среди ответов Y и N |
| chds | [openintro/babies](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/babies.html) | 1236 | 1174 | 1174 | 6 | 459 | `smoke=1` | Child Health and Development Studies. Мать указана курящей |
| bdims | [openintro/bdims](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/bdims.html) | 507 | 507 | 507 | 24 | 247 | `sex=1` | Антропометрия Heinz et al. 2003. Мужской пол по анкете |
| satgpa | [openintro/satgpa](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/satgpa.html) | 1000 | 1000 | 984 | 4 | 266 | `fy_gpa>=3` | Educational Testing Service. GPA первого года колледжа не менее 3 |
| yrbss | [openintro/yrbss](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/yrbss.html) | 13583 | 11377 | 11112 | 24 | 5291 | `physically_active_7d>=5` | CDC YRBSS. Активность не менее часа в день минимум пять дней из семи |
| lahomes | [openintro/LAhomes](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/LAhomes.html) | 1594 | 1555 | 1442 | 10 | 146 | `pool=Y` | Объявления о жилье в Лос-Анджелесе 2010. Есть бассейн |
| sopa | [openintro/piracy](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/piracy.html) | 534 | 493 | 493 | 6 | 92 | `chamber=senate` | ProPublica, Конгресс США периода SOPA/PIPA. Сенат по характеристикам кампании и стажу |
| gss10 | [openintro/gss2010](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/openintro/gss2010.html) | 2044 | 690 | 542 | 8 | 349 | `grass=LEGAL` | General Social Survey США 2010. Поддержка легализации марихуаны |
| sapa | [psych/bfi](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/psych/bfi.html) | 2800 | 2236 | 2236 | 27 | 1501 | `gender=2` | SAPA, опросник IPIP. Женский пол по анкете |
| essgb | [stevedata/ESS9GB](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/stevedata/ESS9GB.html) | 1905 | 1473 | 1471 | 18 | 834 | `imbgeco>=6` | European Social Survey 9, Великобритания. Оценка экономических эффектов иммиграции выше середины шкалы |
| anes84 | [stevedata/anes_vote84](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/stevedata/anes_vote84.html) | 2257 | 1435 | 1189 | 6 | 1198 | `vote=1` | ANES 1984, США. Респондент голосовал |
| ecoapple | [wooldridge/apple](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/wooldridge/apple.html) | 660 | 660 | 659 | 8 | 412 | `ecolbs>0` | Опрос Дж. Бленда. Ненулевой заявленный спрос на экопродукт при заданных ценах |
| union94 | [wooldridge/beauty](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/wooldridge/beauty.html) | 1260 | 1260 | 1150 | 10 | 343 | `union=1` | Hamermesh и Biddle 1994. Членство в профсоюзе |
| sleep75 | [wooldridge/sleep75](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/wooldridge/sleep75.html) | 706 | 706 | 706 | 9 | 629 | `gdhlth=1` | Biddle и Hamermesh 1990. Хорошее здоровье по анкете |
| nass | [DAAG/nassCDS](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/DAAG/nassCDS.html) | 26217 | 14596 | 13718 | 17 | 718 | `dead=dead` | США, NASS CDS 1997–2002. Смерть человека в ДТП |
| flchain | [survival/flchain](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/survival/flchain.html) | 7874 | 6524 | 6522 | 6 | 2932 | `sex=M` | Исследование свободных лёгких цепей, Dispenzieri и Therneau. Мужской пол по записи |
| charter | [camerondata/fishing](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/camerondata/fishing.html) | 1182 | 1182 | 913 | 9 | 452 | `mode=4` | Опрос Thomson и Crooke. Выбор арендованной рыболовной лодки |
| rwm84 | [COUNT/rwm1984](https://github.com/vincentarelbundock/Rdatasets/blob/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/doc/COUNT/rwm1984.html) | 3874 | 3874 | 3600 | 7 | 2263 | `docvis>0` | Германский регистр реформы здравоохранения 1984. Зафиксирован визит к врачу |

## Что ещё рассматривалось

При просмотре карточек и примеров CSV отложены следующие варианты. В части случаев возможен другой дизайн эксперимента.

* Для VietNamH, MathAchieve, big_word_club, climbers_sub, ilri.sheep и book_banning понадобились бы дополнительные решения о группах по коммунам, школам, экспедициям, родству или книгам. В Arrests возможны повторные задержания.
* Для epa2021, cpu и coffee_ratings требуется контроль семейств моделей товаров, выпусков или производителей. В UnempDur, cricketer, nwtco и Melanoma вопросы связаны со временем до события, цензурированием и выбором исхода. В SuicideChina отложена реконструкция порядка событий и медицинской помощи.
* Отложены близкие к прежним задачам или источникам mm_nhis, smoke, alcohol и attend. В частности, NHIS уже фигурирует в обсуждении SmokeBan. Дополнительно просмотренные birthwt, Insurance и Melanoma не достигают порога 500 исходных строк.

[Автоматические проверки](../../tests/test_external074_panel.py) включают сопоставление реестров, проверку хеша, разделение повторов и выбор одного участника на ДТП. Полный аудит включает 75 разбиений, обе метки в каждой части, поиск идеального одномерного порога и общую контрольную сумму матриц. Выполнить из корня проекта в окружении регуляризации можно командами

```powershell
$env:PYTHONPATH = 'src;.'
$env:BOOSTPATHS_074_AUDIT = '1'
env\regularization\.venv\Scripts\python.exe -m pytest -q tests/test_external074_panel.py
```
