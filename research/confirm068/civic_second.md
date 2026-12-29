# 068. Вторая волна реестров США

Фиксация до открытия файлов этих восьми источников. По первой волне уже известны пропуски и частоты исходов, в частности редкость нескольких признаков и отсутствие меток у ресторанов в одном срезе. Оценка моделей не проводилась. Ни один источник первой волны не заменять. Обе волны показывать раздельно и вместе по всем технически допущенным задачам. Это расширение после проверки выполнимости первого списка. Завершить сбор после этой волны при любом результате.

Правила [первого протокола](civic_plan.md) без изменений, нумерация с 17 до 24, те же пределы и направления проверок. Используются карточки и словари полей. Дополнительно обязательна группировка по источнику для Cambridge, NYC Parks и по теме доступного жилья. Зависимость возможна даже при разных реестрах. Первичное сравнение утверждается отдельно. Для SomerStat применима [ODbL](https://opendatacommons.org/licenses/odbl/1-0/), для реестра жилья Остина [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Первичные и обработанные базы данных в пакет не включать.

17. **somtransit** · survey · [Somerville Happiness Survey Responses](https://data.somervillema.gov/d/wmeh-zuz2) · [Open Data Commons Open Database License](https://data.somervillema.gov/api/views/wmeh-zuz2). Использует ли респондент общественный транспорт. Выбрать только опрос 2025 года. Ключ — id. Язык анкеты, способ опроса, возрастная категория, тип проживания, стаж в городе, категории числа людей и машин в домохозяйстве. Без медицинских полей и других отметок о транспорте. Самоотчёт. © SomerStat по ODbL.

   `https://data.somervillema.gov/resource/wmeh-zuz2.csv?$select=id,year,survey_language,survey_method,age,housing_status,tenure,household_size,cars,transportation_public_transit_yn&$order=id&$limit=100000`

18. **brorder** · procurement · [Purchase Orders and Contracts](https://data.brla.gov/d/2ung-w7t4) · [Public Domain](https://data.brla.gov/api/views/2ung-w7t4). Тип документа P (заказ, класс 1) или C (договор, 0). Только заголовки H по фильтру сервера. Ключ — номер документа. Месяц и год оформления, номер ведомства как категория, общая сумма и положительное число позиций. Без производных кодов и описаний типа. Ведомства могут повторяться.

   `https://data.brla.gov/resource/2ung-w7t4.csv?$select=record_type,source_document,input_date,dept_num,total_amount,total_items,source_doc_type&$order=source_document&$limit=50000&$where=record_type%3D%27H%27`

19. **ormeeting** · administration · [Oregon Public Meetings](https://data.oregon.gov/d/gs36-7t8m) · [Public Domain U.S. Government](https://data.oregon.gov/api/views/gs36-7t8m). Встреча в формате вебинара по флагу записи. Ключ — идентичные ведомство и время начала, исключить все повторы. Ведомство, год и месяц, день недели, час начала, положительная запланированная длительность в минутах. Без места, ссылок, телефона и темы.

   `https://data.oregon.gov/resource/gs36-7t8m.csv?$select=agency,start_date_time,end_date_time,webinar&$order=start_date_time,agency&$limit=50000`

20. **camroof** · building · [Roof - Building Permit](https://data.cambridgema.gov/d/79ih-g44d) · [Open Data Commons Public Domain Dedication and License](https://data.cambridgema.gov/api/views/79ih-g44d). Занимает ли собственник здание, на крышу которого подано разрешение. Ключ — id, одно заявление на mbl. Назначение, тип конструкции, стоимость и год с месяцем подачи. Без данных ассоциаций и собственников. Возможны общие участки с camsun и перестройками 066.

   `https://data.cambridgema.gov/resource/79ih-g44d.csv?$select=id,mbl,applicant_submit_date,building_use,construction_type,building_cost,owner_occupied&$order=id&$limit=100000`

21. **nyhousing** · housing · [Affordable Housing Production by Building](https://data.cityofnewyork.us/d/hg8x-zxpr) · [NYC Open Data](https://www.nyc.gov/content/dam/nycgov/opendata/downloads/open-data-coordinators/NYC_OpenData_TechnicalStandardsManual.pdf#page=6). Категория HPD New Construction (1) либо Preservation (0). Уникальная пара здание и проект, затем одно на здание и одно на проект. Год и месяц начала, боро, координаты и положительное число помещений. Без дат завершения и субсидий. Статистическая категория агентства может включать продление договоров.

   `https://data.cityofnewyork.us/resource/hg8x-zxpr.csv?$select=building_id,project_id,project_start_date,borough,latitude,longitude,total_units,reporting_construction_type&$order=building_id,project_id&$limit=50000`

22. **atxcredit** · housing · [Affordable Housing Inventory](https://datahub.austintexas.gov/d/ifzc-3xz8) · [Creative Commons Attribution | Share Alike 4.0 International](https://datahub.austintexas.gov/api/views/ifzc-3xz8). Участие в субсидировании LIHTC. Ключ — уникальный проект, один на участок. Год и месяц начала периода доступности, тип владения, тип застройки, общее число единиц жилья больше нуля. Без кодов финансирования. City of Austin, изменения — выборка и кодирование. Для производной базы действует CC BY-SA 4.0.

   `https://datahub.austintexas.gov/resource/ifzc-3xz8.csv?$select=project_id,parcel_id,affordability_start_date,housing_tenure,development_type,total_units,lihtc&$order=project_id&$limit=100000`

23. **nygarden** · parks · [GreenThumb Site Visits](https://data.cityofnewyork.us/d/xqbk-beh5) · [NYC Open Data](https://www.nyc.gov/content/dam/nycgov/opendata/downloads/open-data-coordinators/NYC_OpenData_TechnicalStandardsManual.pdf#page=6). Наличие компостирования по полю compostsystem. Уникальный осмотр, один на сад. Длина ограды, площадь и длина тротуара, наличие сбора дождевой воды, общего газона и мощения. Без иных полей о компосте. Возможны общие территории с другими городскими объектами.

   `https://data.cityofnewyork.us/resource/xqbk-beh5.csv?$select=inspectionid,parksid,totalfencelength,totalsidewalkarea,totalsidewalklength,rainharvesting,openlawnorcommunalarea,pavedarea,compostsystem&$order=inspectionid&$limit=100000`

24. **nyshore** · parks · [Parks Properties](https://data.cityofnewyork.us/d/enfh-gkve) · [NYC Open Data](https://www.nyc.gov/content/dam/nycgov/opendata/downloads/open-data-coordinators/NYC_OpenData_TechnicalStandardsManual.pdf#page=6). Признак прибрежной собственности ведомства. Только действующие участки (retired=false). Ключ — objectid, одна запись на gispropnum. Год и месяц приобретения, площадь в акрах, боро и класс земель. Без наименования и описания водных объектов. Некоторые участки могут содержать спортивные площадки или сады.

   `https://data.cityofnewyork.us/resource/enfh-gkve.csv?$select=objectid,gispropnum,retired,acquisitiondate,acres,borough,class,waterfront&$order=objectid&$limit=100000`
