# Академические источники 068. План до загрузки строк

На момент фиксации прочитаны каталог Rdatasets с размерами и типами, страницы описаний и лицензий, реестры 001–067. Строки кандидатов и качество на них не просматривались. Закрытые панели не нужны. Сверяем первичный сбор, включая альтернативные названия, с [реестром 067](../explore067/source_candidates.md) и его источниками. Один авторский сбор даёт одну задачу. Не берём спорт, медицинские данные, UCI, data.gov, FiveThirtyEight, симуляции, искусственное разбиение непрерывных исходов или другие представления прежних серий. В частности, Hsb82 связан с CollegeDistance, UnempDur с Benefits, Workinghours с PSID. Тематическая близость при новом первичном сборе допустима. Никаких замен, дополнительных волн и обучения по данным рамки.

Источник каждой строки — CSV в [снимке Rdatasets](https://github.com/vincentarelbundock/Rdatasets/tree/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv) по пакету и имени ниже. Используем открытые учебные редакции пакетов для локальной исследовательской проверки согласно [условиям CRAN](https://cran.r-project.org/web/packages/policies.html). Условия пакета и словарь каждой задачи фиксируем в academic_sources.csv вместе с SHA-256. Сырые таблицы и строки людей не публикуем. Лицензия самого конвертера Rdatasets не доказывает прав на первичные анкеты. При неясном разрешении на исследовательское использование конкретной редакции, содержании исхода, ключе или совпадении исследования с историческим корпусом фиксируем исключение.

## Рамка

После имени исхода указан положительный класс. Поля в последней колонке кодируются индикаторами. Все остальные столбцы, включая ключи и имена строк, запрещены в X.

|i|Задача и источник|Единица и исход|Числа|Категории|
|---:|---|---|---|---|
|1|kakadu Ecdat/Kakadu|человек, посещение парка или природной зоны за год vparks yes|recparks jobs lowrisk wildlife future aboriginal finben mineparks moreparks gov tvenv age schooling income|sex envcon conservation|
|2|calcprof Ecdat/Mathlevel|студент, владение иностранным языком language yes|sat mathcourse physiccourse chemistcourse|mathlevel sex major|
|3|hghpat Ecdat/PatentsHGH|фирма obsno в 1979 (79), научный сектор scisect yes|logk logr logr1 logr2 logr3 logr4 logr5 pat pat1 pat2 pat3 pat4|—|
|4|school76 Ecdat/Schooling|участник NLSYM, учеба в 1976 enroll76 yes|age76 ed66|smsa66 south66 momdad14 sinmom14 step14 nearc2 nearc4 libcrd14|
|5|profdisc carData/Salaries|преподаватель, прикладная дисциплина discipline B против A|yrs.since.phd yrs.service salary|rank sex|
|6|wvsdegree carData/WVS|участник опроса 1995–97, университетский диплом degree yes|age|country poverty gender religion|
|7|beps97 carData/BEPS|анкета BEPS 1997–2001, gender female|age economic.cond.national economic.cond.household Blair Hague Kennedy Europe political.knowledge|vote|
|8|slid94 carData/SLID|участник SLID 1994, sex Female|wages education age|language|
|9|rossi carData/Rossi|участник эксперимента, arrest 1 в течение 52 недель|age prio|fin wexp mar paro educ|
|10|leafshape DAAG/leafshape|запись измерения, ортотропная архитектура arch 1|bladelen petiole bladewid latitude|location|
|11|elephant Stat2Data/ElephantsMF|животное, Sex F|Age Height|—|
|12|compown wooldridge/discrim|ресторан, собственность компании compown 1|psoda pfries pentree wagest nmgrs nregs hrsopen emp|chain state|
|13|phdpub AER/PhDPublications|участник исследования Long, married yes|articles kids prestige mentor|gender|
|14|resumecall openintro/labor_market_discrimination|одна заявка на объявление ad_id, обратный звонок call 1|education n_jobs years_exp honors volunteer military emp_holes work_in_school email computer_skills special_skills|occup_broad city kind|

## Обработка

1. Единица по словарю, если отдельный ключ отсутствует, одна запись с уникальным rownames. Это техническая проверка выгрузки и допущение о единице, не доказательство независимости. У hghpat сначала срез 1979 по year. Пустые и повторные основные ключи отбросить целиком. У resumecall выбрать одну случайную строку каждого непустого ad_id до пропусков и считывания целевой. Уровень образования 0 означает отсутствие сведений, исключить. Порядок восстанавливать по источнику после каждого выбора.
2. Только полные строки по указанным полям с конечными числами. Исключить пустые, неизвестные и пропущенные значения. Допускаются технические исправления регистра, названий, символов пропуска, формата чисел. Два класса yes/no эквивалентны 1/0, true/false, female/male эквивалентны F/M. Категории раскрыть полностью в лексикографическом порядке без ссылочного уровня. Удалять константы. Не допускать полное разделение по порогу одного признака до и после выбора профилей и ограничения размера.
3. По одному представителю каждого точного профиля X без обращения к y, затем до 3000 без возвращения. Для каждого этапа первая позиция в перестановке NumPy default_rng([680117,i,k]), где i из рамки, k=0 для X, 1 для ограничения и 2 для объявления. Проверять долю уникальных профилей ≥20% среди полных единиц. После отбора n≥256, 2≤p≤600, каждого класса не меньше 20 и 5%. Сохранить число полных, профильных и отобранных строк, мощность классов, все причины исключения. Следовать [условиям 066](../signal066/panel_plan.md). Никаких замен.
4. Это поперечная классификация записей для исследования алгоритмов. Не прогноз во времени, основание для принятия решений о людях или попытка установить причинность. Отметить зависимость внутри учреждений, сетей, мест сбора и возможные повторы без идентификаторов. Перепроверить происхождение и совпадения хешей на доступных открытых манифестах до допуска.
