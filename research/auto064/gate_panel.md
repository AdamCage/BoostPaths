# 064. Можно ли добавить 12–20 новых публичных задач?

**Да, как открытое исследование переноса после фиксации алгоритма.** Прежде чем обещать 12 пригодных семейств, нужен аудит. По [индексу Rdatasets](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/datasets.csv) из 3 648 карточек 652 имеют минимум 328 строк, пять столбцов и хотя бы одно бинарное поле. Последние два фильтра служат для поиска. Бинарным полем может оказаться признак. Из карточек вручную выбраны 16 возможных задач ниже. Перечень иллюстративный, с большим весом социально-экономических опросов. Строки новых таблиц, модели на них и состав закрытой панели не изучались.

Имена, названия, пути и адреса документации проверены по [публичному реестру](../../src/boostpaths/development_registry.py), названия и имена — также по [12 источникам 061](../maxbias/novel_sources.json). Прямых совпадений нет. [Проверка по именам недостаточна](../development-registry.md). [Авторы каталога](https://vincentarelbundock.github.io/Rdatasets/) отдельно предупреждают о неопределённости лицензий данных. Нужна проверка первоисточника, права использования, доступности признаков до события, связанных объектов и остатка хотя бы 200 тестовых единиц после 128 обучающих.

| Карточка | Строк до очистки | Цель | Главный вопрос до допуска |
|---|---:|---|---|
| [SwissLabor](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SwissLabor.html) | 872 | participation | Одна запись на респондента, проверить дизайн опроса |
| [HMDA](https://vincentarelbundock.github.io/Rdatasets/doc/AER/HMDA.html) | 2 380 | deny | Исключить поздние решения о страховании, проверить повторы заявителя |
| [PSID1976](https://vincentarelbundock.github.io/Rdatasets/doc/AER/PSID1976.html) | 753 | participation | Исключить часы, заработок и производные, варианты Mroz объединить |
| [HealthInsurance](https://vincentarelbundock.github.io/Rdatasets/doc/AER/HealthInsurance.html) | 8 802 | insurance | Проверить связи внутри семей в MEPS |
| [SmokeBan](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | 10 000 | smoker | Проверить волны NHIS и место работы |
| [College](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/College.html) | 777 | Private | Классификация типа учреждения, исключить имя и явные коды статуса |
| [smoking](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/smoking.html) | 1 691 | smoke | Исключить объём курения и тип сигарет, включая индикаторы пропуска |
| [ncbirths](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/ncbirths.html) | 1 000 | premie | Исключить срок родов, вес и поздние признаки, проверить многоплодность |
| [HELPrct](https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/HELPrct.html) | 453 | linkstatus | Столбец link дублирует ответ, нужны только исходные измерения |
| [indo_rct](https://vincentarelbundock.github.io/Rdatasets/doc/medicaldata/indo_rct.html) | 602 | outcome | Зафиксировать момент прогноза, исключить поздние осложнения, проверить центры |
| [k401ksubs](https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/k401ksubs.html) | 9 275 | p401k | Разделить право участия и само участие, проверить активы и семьи |
| [RecreationDemand](https://vincentarelbundock.github.io/Rdatasets/doc/AER/RecreationDemand.html) | 659 | userfee | Проверить временной порядок расходов и поездок |
| [Benefits](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Benefits.html) | 4 877 | ui | Документация неоднозначна о годах, сверить источник и события |
| [Wells](https://vincentarelbundock.github.io/Rdatasets/doc/carData/Wells.html) | 3 020 | switch | Общие колодцы, пространственная зависимость |
| [Caravan](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Caravan.html) | 5 822 | Purchase | Профиль по почтовому индексу общий для нескольких клиентов |
| [dataCar](https://vincentarelbundock.github.io/Rdatasets/doc/insuranceData/dataCar.html) | 67 856 | clm | Исключить numclaims и claimcst0, проверить повторные полисы и экспозицию |

## Какой вывод допустим

Для изучения открытых карточек координация не требуется. Для заявления о скрытой независимой проверке нужна сверка вне среды разработчика. В [рекомендациях 061, §4](../review-061/roadmap.md) допустимы отдельный хранитель или изолированная процедура. [Порядок 062](../gate062/pool.md) предлагает передать широкую рамку и правила отбора, получить только агрегированное заключение без запросов по отдельным именам. Для открытой репликации после этого обзора составлен [отдельный план](public_plan.md). Её назначение — перенос на другие публичные задачи.

По [сценариям 062](../gate062/pool.py) при 12–20 действительно независимых семействах мощность отдельных двусторонних сравнений с уровнем 0,025 составляет около 14–24% при эффекте 0,006 и SD 0,01622, около 8–13% при эффекте 0,001 и SD 0,00375. Это аргумент за ограниченный вывод о переносе. Данные 064 могут иметь другие дисперсии. Срез публичного индекса по SHA-256 — `1e9ef466be15c70e8779d9324f74f7691c8beba68af40a8c93f2f6f2a35c9d9d`.
