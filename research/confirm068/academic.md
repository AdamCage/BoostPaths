# Академические источники 068

**13 задач допущены из 14** по [рамке](academic_plan.md). Получилось 13 100 строк в отдельных матрицах с 2–20 признаками. Первая загрузка наблюдений была после локальной фиксации плана. Это локальная фиксация без регистрации в независимом сервисе. Качество моделей на этом этапе не измерялось. Вывод об эффективности алгоритма по этой проверке делать нельзя.

[Манифест](academic_sources.csv) даёт происхождение каждой таблицы, указанные в словарях метки, тот же перечень признаков, условия пакета и SHA-256 исходных байтов. В [статистике](academic_stats.csv) сохранены отсев, оба класса, доля сжатия через пару unique/complete, число профилей с разными ответами и SHA-256 массива X в little-endian float64 с последующим y в int8. Функция panels() возвращает y в int64. Файлы наблюдений остаются в локальном кэше.

|Словарь и имя задачи|Исход класса 1|Полных|Различных X|n|p|Единиц класса 1|
|---|---|---:|---:|---:|---:|---:|
|[kakadu](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Kakadu.html)|посещение природной зоны за год|1826|1823|1823|20|1317|
|[calcprof](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Mathlevel.html)|владение иностранным языком|609|549|549|18|59|
|[hghpat](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/PatentsHGH.html)|научный сектор|исключена|—|—|—|—|
|[school76](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Schooling.html)|обучался в 1976 году|2997|1463|1463|18|109|
|[profdisc](https://vincentarelbundock.github.io/Rdatasets/doc/carData/Salaries.html)|прикладная дисциплина|397|393|393|8|212|
|[wvsdegree](https://vincentarelbundock.github.io/Rdatasets/doc/carData/WVS.html)|университетский диплом|5381|1718|1718|12|355|
|[beps97](https://vincentarelbundock.github.io/Rdatasets/doc/carData/BEPS.html)|женщина|1525|1523|1523|11|810|
|[slid94](https://vincentarelbundock.github.io/Rdatasets/doc/carData/SLID.html)|женщина|3987|3924|3000|6|1504|
|[rossi](https://vincentarelbundock.github.io/Rdatasets/doc/carData/Rossi.html)|арест в течение 52 недель|432|389|389|15|100|
|[leafshape](https://vincentarelbundock.github.io/Rdatasets/doc/DAAG/leafshape.html)|ортотропное ветвление|286|286|286|10|94|
|[elephant](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/ElephantsMF.html)|самка|288|285|285|2|149|
|[compown](https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/discrim.html)|ресторан в собственности компании|340|340|340|14|115|
|[phdpub](https://vincentarelbundock.github.io/Rdatasets/doc/AER/PhDPublications.html)|состоит в браке|915|864|864|6|580|
|[resumecall](https://www.openintro.org/data/index.php?data=labor_market_discrimination)|работодатель перезвонил|1301|467|467|20|47|

## Проверки и ограничения

* **Исключение hghpat.** В 1730 строках значения year равны 1–5, а поле числа патентов pat содержит отрицательные дробные значения. Это не согласуется со словарём и заданным годом 1979. Не подменяли столбцы и не восстанавливали год по положению в панели. В Kakadu одно значение future=9 вне опубликованной шкалы 1–5 исключено как пропуск. Для tvenv авторская шкала допускает 9.
* **Изменение состава.** В SLID полная информация есть у 3987 из 7425 человек. Это ограничивает выводы о населении. В эксперименте [Bertrand и Mullainathan](https://doi.org/10.3886/E116023V1) сначала оставлена одна случайная заявка на каждое из 1323 объявлений, затем удалено 22 анкеты без уровня образования. Один работодатель мог дать разные объявления. У Rossi исключены срок до ареста и еженедельные сведения о работе после освобождения. У compown используются только показатели первой волны. Поперечные ассоциации не позволяют судить о причинности и не обосновывают применение алгоритмов к людям.
* **Доля разных X ниже 80%** у school76 (48,8%), wvsdegree (31,9%) и resumecall (35,9%). В 141, 605 и 50 профилях соответственно ответы внутри профиля различаются. Случайный представитель выбран без метки. У таких задач меняется вес распространённых профилей. Для интерпретации нужен отдельный результат без этой тройки. Лишь slid94 потребовал дополнительной подвыборки до 3000.
* **Происхождение.** По [списку 067](../explore067/source_candidates.md) проверены 93 задачи до 064, 13 прикладных в 065 и 13 в 066. Код проверяет имена и хеши на доступных открытых манифестах. Закрытые коллекции не читали. Разные публикации по одному исходному сбору исключались на этапе поиска. NLSYM отличается от High School and Beyond, а опрос студентов Butler и коллег от материалов MathPlacement и econmath. SLID в Онтарио отличается от американского PSID. Измерения слонов Lee отличаются от данных по ястребам, пингвинам и грызунам. WVS и BEPS описаны в одной работе Fox и Andersen, но происходят из двух разных опросов. Записей первичных лиц для межтабличной сверки нет. Совпадения отдельных участников не исключены.
* **Зависимость.** Составленный ряд представляет учебные пакеты и ширины до 20, поэтому он не репрезентативен для всех малых выборок. В анализе чувствительности полезно объединять задачи о студентах и научных работниках, выделять опросы и данные о труде, проверять общие пакеты. Идентификаторы площадок, факультетов, семей и работодателей доступны не во всех первичных источниках. Случайное разделение по профилям характеризует новые профили внутри того же сбора. Перенос на новые учреждения и места сбора здесь не проверяется.

## Права и цитирование

Снимок [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) служит способом извлечения учебных таблиц. Автор конвертера отдельно оговаривает неопределённость прав на исходные массивы. Условия проверяли по [правилам CRAN для компонентов пакетов](https://cran.r-project.org/web/packages/policies.html) и карточкам [Ecdat](https://cran.r-project.org/web/packages/Ecdat/index.html), [carData](https://cran.r-project.org/web/packages/carData/index.html), [DAAG](https://cran.r-project.org/web/packages/DAAG/index.html), [Stat2Data](https://cran.r-project.org/web/packages/Stat2Data/index.html), [wooldridge](https://cran.r-project.org/web/packages/wooldridge/index.html), [AER](https://cran.r-project.org/web/packages/AER/index.html) и [openintro](https://cran.r-project.org/web/packages/openintro/index.html). GPL в манифесте относится к редакции пакета. Исходные анкеты и первичные файлы не распространяем.

Для wvsdegree соблюдать [условия WVSA](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp) о некоммерческом исследовании, запрете перераспространения файлов, обязательной ссылке и направлении библиографических сведений о публикации в ассоциацию при выходе статьи. Цитировать [третью волну](https://www.worldvaluessurvey.org/WVSNewsShow.jsp?ID=362) и редакцию Fox и Andersen (2006). Inglehart R., Haerpfer C., Moreno A., Welzel C., Kizilova K., Diez-Medrano J., Lagos M., Norris P., Ponarin E., Puranen B. et al. (eds.), 2018. [World Values Survey, Round Three, Country-Pooled Datafile](https://doi.org/10.14281/18241.5). JD Systems Institute and WVSA Secretariat.

## Воспроизведение

Из корня в PowerShell. Первый запуск получает недостающие файлы закреплённого коммита с контролем SHA-256. С готовым кэшем у первой команды можно добавить `--offline`.

```powershell
& env/regularization/.venv/Scripts/python.exe -B -W error research/confirm068/academic68.py
& env/regularization/.venv/Scripts/python.exe -B -W error research/confirm068/academic_check.py
```

Проверено на Python 3.13.1, NumPy 2.3.2 и pandas 3.1.2. Второй скрипт восстанавливает все матрицы из исходных CSV стандартным модулем csv, выбирает профили через словарь и независимо проверяет фильтры, форму, отсутствие полного разделения, полное равенство X и y и причину единственного исключения. Все проверки прошли.
