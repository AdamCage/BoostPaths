# BoostPaths

[English overview](OVERVIEW.md) · [Карта экспериментов](#карта-проекта) · [Воспроизведение](#проверка-готовых-результатов)

## Что даёт траектория предсказания в градиентном бустинге?

Исследуем, что промежуточные прогнозы бустинга говорят об устойчивости, почему модель необычно реагирует на повышение суммы и можно ли улучшить её обучение, меняя траекторию поправок.

[Программа исследования](research/programme.md) · [Релиз v0.1.0 с опытами 001–012](https://github.com/AdamCage/BoostPaths/releases/tag/v0.1.0)

## Когда похожие разбиения меняют прогноз?

[058. Близкие копии и риск](research/058.md) · [Решения по циклу 054–058](research/after-058.md) · [Англоязычная рукопись](output/pdf/BoostPaths-058.pdf) · [Короткий пример](research/example_058.py)

При одинаковых выигрышах общий шум устраняет преимущество точных дублей. Если каждая пара из 16 вариантов различается на 16 из 512 строк, при слабом сигнале группа выигрывает с вероятностью 62,39% у линейного правила и 67,50% у квадратичного. У независимых добавок вероятность составляет 94,12%. Влияние на тестовую потерю зависит от того, где находится сигнал. Доказательство относится к одному фиксированному корню. Преимущество ансамбля на малых данных не подтверждено.

## Сколько случайности оставлять при редком событии?

[057. Адаптация по балансу классов](research/057.md) · [Решения по контролям](results/057/gate.csv)

На новых историях увеличение случайности при сбалансированных классах снизило ожидаемую потерю относительно 056 на 0,009190. При 128 метках и 40 шагах устойчивого преимущества над случайными порогами и CatBoost не получилось. Разработка этой версии остановлена. Внешние наборы не открывали.

## Помогает ли общий шум при выборе порогов?

[056. Условный риск и дубликаты](research/056.md) · [Прототип](src/boostpaths/noise_tree.py) · [Численные результаты](results/056)

На 384 синтетических историях при 128 метках и 40 деревьях средняя потеря ниже обычного поиска на 0,001564, но выше случайных порогов на 0,008315. В отдельном опыте на фиксированных корнях общий шум устранил преимущество точных копий порога.

## Что остаётся после замены одного порога?

[055. Механизм штрафа](research/055.md) · [Нативная проверка](native/trace.md) · [Данные](results/055)

На одинаковых состояниях LightGBM штраф за историю изменил 183 из 1 063 решений с доступным разбиением. В отдельном опыте с пнями одиночная замена обычно меняла порядок двух соседних шагов. Полный путь со штрафом задерживал переход ко второму полезному признаку примерно на один шаг.

## Какой бустинг нужно превзойти при 128 метках?

[054. Бюджет разметки](research/054.md) · [Научное ревью 001–053](research/scientific_review/README.md) · [План](research/scientific_review/plan.md) · [Реестр источников](research/development-registry.md)

На 42 знакомых задачах минимальную среднюю Log Loss дал стандартный CatBoost (0,364611). Внутренний выбор трёх бустингов получил 0,367792, LightGBM со штрафом за траекторию — 0,381310. Все 128 меток включают подбор. Проверили 336 разбиений и отдельно измерили, сколько точности дают дополнительные семена.

## Можно ли сделать LightGBM стабильнее при выборе каждого разбиения?

**Сильное снижение кривизны не гарантирует стабильности скоринга.** При 1 000 обучающих строк и 80 деревьях штраф уменьшил разброс четырёх Log Loss на 1,34% в симуляции со сдвигом признаков, на 0,83% у SBA и на 3,04% у Prosper. После выбора длины по Validation разброс на обоих реальных источниках слегка увеличился. Дополнительная польза именно истории заёмщика относительно контрольных вариантов не установлена.

[053. Реальные выдачи SBA и Prosper](research/053.md) · [Интерактивный отчёт в ZIP](https://github.com/AdamCage/BoostPaths/releases/download/v0.34.0/BoostPaths-v0.34.0-053.zip) · [Выборки и дрейф](research/penalty-data.md)

В распакованном архиве откройте `results/053/explorer.html`. Сравните LightGBM, CatBoost, XGBoost и sklearn HistGradientBoosting при 1 000, 3 000, 5 000 и 10 000 наблюдений. Переключатель «Показать разность» помогает видеть небольшие изменения на Train, Validation, Test и Holdout.

![Влияние штрафа на качество по календарям SBA и Prosper](results/053/stability.png)

[051. Нативный штраф, сборка и проверка](research/051.md) · [Код патча](native/lightgbm-4.7.0.patch) · [Сравнение четырёх движков](research/penalty-engines.md)

[052. Стабильность на 1 000–10 000 строк](research/052.md) · [Парные сравнения](results/052/intervals.csv)

![Штраф и разброс потерь на симуляциях](results/052/stability.png)

## Когда мало меток, что важнее для прогноза деградации?

[Итоги 048–050](research/factorial-findings.md) · [Скачать интерактивный отчёт](https://github.com/AdamCage/BoostPaths/releases/download/v0.31.0/BoostPaths-v0.31.0-050.zip) · [Пример для двух моделей LightGBM](research/050.md)

![Разложение ошибки и повторная проверка выигрыша 047](results/049/noise.png)

В архиве откройте `results/050/explorer.html`. Меняйте по отдельности размеры обучения, подбора, калибровки и диагностики. Внизу сравните два прогноза до созревания исходов — изменение собственной потери и изменение отставания от другой модели.

## Можно ли заметить ухудшение скоринга до появления меток?

[Итоги 042–046](research/early-findings.md) · [Малые выборки 047](research/047.md) · [Общий протокол](research/early-plan.md) · [Скачать интерактивный отчёт 045](https://github.com/AdamCage/BoostPaths/releases/download/v0.26.0/BoostPaths-v0.26.0-045.zip)

![Сопоставление прогнозов до меток с результатами после раскрытия](results/045/prediction.png)

В архиве откройте `results/045/monitor.html` локально. Переключите закон риска при тех же признаках. В 65 из 96 историй знак относительного изменения ожидаемых потерь поменялся при полностью одинаковых входах.

**[042. Почему получалось 0,5](research/042.md)**. При общем начальном логите на всех 62 комбинациях исчезли расхождения встроенной и пользовательских целей при нулевом штрафе. Постоянных прогнозов не осталось.

**[043. Скоринг при сдвиге долговой нагрузки](research/043.md)**. После калибровки консервативный профиль прошёл совместную проверку устойчивости в 96 новых историях. Разброс четырёх потерь ниже на 0,01098, потеря на дальнем горизонте ниже на 0,00658.

**[044. Выбор старта до новых выдач](research/044.md)**. На 96 новых историях правило с кривизной увеличило дальний Log Loss на 0,001301 относительно выбора по валидации. Полезный выигрыш против обоих контролей исключён.

**[045. Прогноз до появления исходов](research/045.md)**. При сдвиге долговой нагрузки RMSE изменения относительного качества двух моделей составила 0,007230 с учётом порядка деревьев, 0,007202 без него и 0,004163 по оценке вероятности события. Из десяти условий переноса выполнено ноль.

**[046. Два календаря SBA 504](research/046.md)**. В серии B после калибровки разброс потерь свободной модели снизился с 0,1863 до 0,0895, а дальний Log Loss вырос с 0,0201 до 0,1199. В обоих холдаутах B всего 16 событий, что ограничивает выводы.

**[047. Малые выборки от 1 000 до 10 000 строк](research/047.md)**. При 1 000 доступных меток разрыв AUC Train–H вырос до 0,292 против 0,116 при 10 000. Добавление порядка деревьев к базовой регрессии снизило RMSE на 3,13% только на самом малом бюджете. Прогноз нулевого изменения оказался почти вдвое точнее.

**[048. Четыре независимых размера выборки](research/048.md)**. В 288 новых историях прежний выигрыш от порядка деревьев не воспроизвёлся. При всех малых объёмах RMSE прогноза относительной деградации 0,022684 без порядка и 0,022794 с ним.

**[049. Чувствительность к меткам диагностики](research/049.md)**. При 150 метках на их случайность приходится 84,8% MSE прямого прогноза с порядком деревьев. При повторном розыгрыше меток исходного опыта 047 выигрыш не ниже первоначального получился 58 раз из 10 000.

**[050. Что можно предсказать до появления меток](research/050.md)**. На 192 новых историях компактный прогноз относительной деградации дал RMSE 0,008323, добавка формы пути — 0,008536. Общий выигрыш против нулевого прогноза сосредоточен в одном из трёх миров.

## Насколько устойчив скоринг во времени?

[Предложение для 042–046](research/temporal-agenda.md) · [Рецензия на 036–041](research/peer-review-036-041.md) · [Записка научного руководителя](research/supervision-after-041.md) · [Проверка расчётов](research/temporal-review-checks.md)

[Итоги 036–041](research/temporal-findings.md) · [План проверки](research/temporal-plan.md) · [Что измеряем](research/temporal-metrics.md) · [Данные и интерактивный отчёт](https://github.com/AdamCage/BoostPaths/releases/download/v0.22.0/BoostPaths-v0.22.0-041.zip)

![Разрыв ROC-AUC на двух кредитных выборках](results/041/ranking.png)

Для сравнения по годам распакуйте архив и откройте `results/041/credit.html` локально. Выберите период теста и «Профили LightGBM», чтобы увидеть помесячную динамику на тесте и двух холдаутах.

**[036. Четыре периода без дрейфа](research/036.md)**. У LightGBM в консервативном режиме разрыв Train–Holdout уменьшился с 0,1416 до 0,0659. При одинаковых параметрах большая кривизна связана с дополнительным разрывом Test–Train на 0,000613.

**[037. Дрейф признаков](research/037.md)**. При сильном сдвиге X средний риск в консервативном режиме оказался занижен на 7,51 п.п. В сопоставленных парах дополнительную деградацию по кривизне выявить не удалось.

**[038. Прогноз будущего разрыва](research/038.md)**. Избыточная длина траектории и её кривизна почти не улучшили прогноз модуля изменения Test–Holdout по сравнению с обычными сведениями о модели.

**[039. Прямой штраф в LightGBM](research/039.md)**. Кривизна снизилась на 81%. Разрыв с обучением сократился при ухудшении потерь и на обучении, и на холдауте. Совместный критерий устойчивости не выполнен.

**[040. Случайные приоритеты при дрейфе](research/040.md)**. Одна перестановка несколько снизила тестовую и будущую потери относительно среднего 64 штрафов. Убедительного уменьшения разброса четырёх потерь нет.

**[041. Выдачи SBA и Prosper](research/041.md)**. Свободный LightGBM терял в среднем 0,098 и 0,124 ROC-AUC между обучением и дальним холдаутом. Связь кривизны с нестабильностью зависит от источника и от первого дерева.

## Почему помогла перестановка поправок?

**[Итоги экспериментов 029–035](research/random-findings.md)** · [Прямой опыт с перестановками](research/034.md) · [Сравнение на 42 задачах](research/035.md)

Перестановка меняет приоритеты разбиений, сохраняя распределение поправок прошлого дерева. На первых 22 задачах уменьшение случайности при том же среднем штрафе ухудшило качество. На следующих 20 результат менее определён. В практическом сравнении на этих 20 задачах настроенный LightGBM выиграл у shuffle 15 раз.

![Эффект одной перестановки относительно усреднения 64 штрафов](results/035/permutation.png)

<details>
<summary>Семь опытов о роли случайности и настроек</summary>

**[029. Роль случайного запуска и настроек](research/029.md)**. На тех же блоках и при выбранных в 028 параметрах shuffle выиграл у LightGBM по среднему для 22 задач в 64 из 64 повторов. При перевыборке задач интервал включает ноль.

**[030. Повторный подбор и новые разбиения](research/030.md)**. После трёх новых разбиений и подбора всех методов shuffle и LightGBM выиграли по 11 задач. Разность −0,000620 меняет знак без diabetes.

**[031. Шум без памяти](research/031.md)**. При сопоставимой частоте смены разбиений шум без истории выиграл у shuffle на 0,000961 ожидаемого Log Loss в 192 симуляциях.

**[032. Случайный выбор и средний штраф](research/032.md)**. На 192 новых симуляциях шум снизил ожидаемый Log Loss относительно выбора по среднему штрафу на 0,000753. Парный 95%-й интервал снижения от 0,000298 до 0,001214.

**[033. Проверка на 20 других задачах UCI](research/033.md)**. LightGBM опередил shuffle на 15 задачах из 20. Шум тоже выиграл у среднего штрафа на 15 задачах, но 97,5%-й интервал разности включает ноль. [График по задачам](results/033/random.png)

**[034. Одна перестановка или среднее 64 штрафов](research/034.md)**. На первых 22 задачах подавление случайности ухудшило Log Loss на 0,003075. Без diabetes эффект сохранился. На следующих 20 при фиксированных настройках интервал включает ноль.

**[035. Обе панели в одинаковых режимах](research/035.md)**. При фиксированных параметрах одна перестановка снизила среднюю потерю на 0,000958 и 0,000387, при параметрах из подбора — на 0,003075 и 0,002851. На второй панели оба интервала включают ноль.

</details>

## Когда полезна история поправок?

**[Итоги экспериментов 021–028](research/leafwise-findings.md)** · [Сравнение на 22 новых задачах](research/028.md) · [Источники и лицензии](research/holdout-sources.md)

История предыдущей поправки изменила около 40% решений при выборе разбиений. Преимущество перед настроенным LightGBM на новых данных не подтвердилось. В отдельном опыте притяжение к прошлому шагу дало более гладкие траектории и худшее качество, чем сжатие к нулю.

![Разность тестового Log Loss на 22 задачах UCI](results/028/holdout.png)

<details>
<summary>Восемь опытов по выбору моделей и обучению деревьев</summary>

[Внутренняя рецензия на 001–020](research/peer-review-001-020.md) · [План и формулы](research/leafwise-agenda.md) · [Численная проверка](research/leafwise-checks.md) · [Выпуски на GitHub](https://github.com/AdamCage/BoostPaths/releases)

**[021. Выбор при близком Train Log Loss](research/021.md)**. Выбор модели с меньшей кривизной изменил тестовую потерю на +0,000034 у CatBoost и на −0,000106 у LightGBM. Для обеих оценок 95%-й интервал включает ноль.

**[022. Выбор при близкой потере на валидации](research/022.md)**. Меньшая кривизна сменила лидера в 20 из 96 историй CatBoost и в 21 из 96 историй LightGBM. Выигрыш на тесте не подтверждён.

**[023. Размер выборки и глубина](research/023.md)**. На 72 новых историях не установили, что снятие ограничения глубины меняет пользу выбора по кривизне сильнее на малой выборке.

**[024. Штраф C в LightGBM](research/024.md)**. Кривизна уменьшилась на 64%. Изменение тестовой потери относительно настроенной модели составило +0,000572 с интервалом от −0,003158 до +0,004106.

**[025. Память строки и сжатие](research/025.md)**. При раздельном подборе притяжение к прошлой поправке проиграло сжатию к нулю на 0,004220 Log Loss. Парный 95%-й интервал от +0,001006 до +0,007848.

**[026. История при выборе разбиения](research/026.md)**. При неизменной формуле значений листьев история изменила 39,73% решений. Сглаживание траекторий не принесло подтверждённого выигрыша относительно контроля с нулевым центром.

**[027. Два правила роста дерева](research/027.md)**. При бюджете восемь листьев разность эффектов истории между ростом по выигрышу и ростом по уровням составила +0,000223 с интервалом от −0,000897 до +0,001288.

**[028. Новые задачи UCI](research/028.md)**. На 22 задачах критерий с историей выиграл у LightGBM 8 раз и проиграл 14. Интервал для средней разности исключает заранее заданное улучшение на 0,001.

</details>

## Ранее в проекте

**[Шестой цикл. Перенос между двумя расширениями лимита](research/rollout-findings.md)**. Обучили диагностику только по наблюдаемым исходам перехода с 12,5 до 25 млн и проверили на 25–50 млн. В симуляции с повторным ростом риска и 600 историческими исходами расхождение со второй, логистической моделью помогло найти 62,53% крупнейших ошибок. Отношение суммы к выручке дало 53,33%, диагностика с траекторией — 31,02%. На пороговых зависимостях и при малой выборке преимущество второй модели оказалось гораздо слабее.

[Интерактивная проверка первых девяти заявок](results/020/review.html) · [Разбор примера](research/first-nine.md) · [Аудит EpistemeOS](integration/rollout.md)

Сохраните файл `review.html` из GitHub и откройте его в браузере. Внутри 576 синтетических групп. Выберите заявку до раскрытия ошибок и сравните свой выбор с результатами девяти методов в двух возможных сценариях.

![Как часто диагностика указывает на крупнейшую ошибку из первых девяти](results/020/first-nine.png)

**[Пятый цикл. Когда сумма скрыта за коэффициентами](research/support-findings.md)**. В [примере с двумя компаниями](research/credit-twins.md) заявки на 25 и 50 млн имеют одинаковые входы. Совпадают все промежуточные оценки и TreeSHAP. Если у первой компании удвоить только сумму запроса, сменятся листья 27 деревьев и прогноз вырастет с 16,14% до 24,39%.

![Промежуточные прогнозы при удвоении суммы и при изменении масштаба компании](results/016/paths.png)

При поиске крупных ошибок в симуляции с дополнительным ростом риска и типичными коэффициентами полнота с исходным порядком деревьев составила 36,30%, с перемешанным — 34,88%. Более простая диагностика по входам, прогнозу, расстояниям и сумме дала 36,49%. Эффект зависит от механизма риска. [Повторная проверка](research/protocols/017.md) · [Аудит EpistemeOS](integration/support.md)

**[Четвёртый цикл. Ошибки в метках и калибровка](research/calibration-findings.md)**. Когда ошибки концентрировались в одной области признаков, штраф A за избыточную длину траектории снизил ожидаемый Log Loss во всех 96 парных симуляциях до калибровки и в 52 из 96 после калибровки на 50 дополнительных метках. На [четырёх открытых таблицах](research/public-calibration.md) со случайными ошибками при том же бюджете калибровки преимущество тоже не подтвердилось. Во всех основных сравнениях ещё 150 меток пошли на подбор параметров. [Аудит EpistemeOS](integration/calibration.md)

[Третий цикл. Регуляризация траектории](research/regularization-findings.md) · [Второй цикл. Перенос между моделями](research/transfer-findings.md) · [Первый цикл. CatBoost](research/findings.md)

**Третий цикл.** Реализовали [четыре штрафа при обучении](research/trajectory-method.md) и сопоставили с обычной регуляризацией при равном бюджете настройки. В кредитном сценарии с девятью повышенными запросами адаптивный штраф уменьшил кривизну в 16 повторах из 16, ожидаемая потеря снизилась в 8 из 16. При 20% ошибочных меток штраф за взаимную компенсацию поправок улучшил ожидаемый Log Loss в 71 из 72 новых сравнений. После отдельной калибровки преимущество исчезло. [Исследование шума](research/noise-findings.md) · [Обзор научных аналогов](research/trajectory-prior-art.md) · [Аудит EpistemeOS](integration/regularization.md)

**Второй цикл.** На четырёх открытых таблицах с CatBoost, XGBoost и LightGBM сведения о заполнении и сходстве листьев повысили полноту обнаружения нестабильных прогнозов с 32,08% до 37,54%. Добавление порядка деревьев дало 37,33%. В кредитной симуляции с девятью повышенными запросами из 3 000 сведения о листьях дали прибавку 4,67 п.п. при поиске нестабильных прогнозов и 0,67 п.п. при поиске крупных ошибок вероятности.

![Разбор скрытого снижения вероятности в кредитном сценарии](results/006/case.png)

**Первый цикл.** В 48 синтетических задачах с CatBoost при проверке 10% объектов по итоговому прогнозу удалось найти 23,7% наиболее нестабильных случаев. С учётом вкладов деревьев, наполненности листьев и расстояний до соседей полнота выросла до 37,0%. Добавление формы траектории дало 36,9%. В кредитном примере траектория помогла установить, какие два дерева вызвали снижение прогноза при увеличении суммы.

![Доля найденных нестабильных объектов](results/001/retrieval.png)

## Карта проекта

| Эксперимент | Протокол | Численные результаты |
|---|---|---|
| 001. Устойчивость после переобучения | [Синтетические задачи](research/protocols/001.md) | [Сводка](results/001/summary.json), [по повторам](results/001/metrics.csv), [пересчёт EpistemeOS](results/001/episteme-receipt.json) |
| 002. Диагностика реакции на сумму | [Повышение потолка с 25 до 50 млн](research/protocols/002.md) | [По числу повышенных запросов](results/002/credit_summary.csv), [разбор случая](results/002/case.json) |
| 003. Поддержка по листьям и обычные соседи | [South German Credit](research/protocols/003.md) | [Восемь разбиений](results/003/public_replicates.csv), [сводка](results/003/manifest.json) |
| 004. Чувствительность к размеру эталонного ансамбля | [Дополнительная проверка](research/protocols/004.md) | [По повторам](results/004/sensitivity.csv), [сводка](results/004/manifest.json) |
| 005. Перенос на новую таблицу и алгоритм | [План сравнения](research/protocols/005.md) | [96 групп](results/005/metrics.csv), [сводка](results/005/manifest.json), [пересчёт EpistemeOS](results/005/episteme-receipt.json) |
| 006. Перенос на повышенные суммы | [0, 9 и 100 запросов](research/protocols/006.md) | [По целям](results/006/shift_metrics.csv), [отклик по суммам](results/006/shift_scenarios.csv), [разбор случая](results/006/hidden-drops.json) |
| 007. Сложность и переобучение | [Контроль числа листьев и ошибки обучения](research/protocols/007.md) | [По повторам](results/007/metrics.csv), [сводка](results/007/manifest.json) |
| 008. Ошибки в метках | [Контролируемый шум](research/protocols/008.md) | [По повторам](results/008/metrics.csv), [график](results/008/noise.png) |
| 009. Полезные и вредные поправки | [Риск на разворотах](research/protocols/009.md) | [По повторам](results/009/metrics.csv), [сводка](results/009/manifest.json) |
| 010. Изменение обучения | [Семь источников](research/protocols/010.md) | [Качество](results/010/metrics.csv), [подбор](results/010/tuning.csv) |
| 011. Адаптивный штраф | [Дефицит высоких сумм](research/protocols/011.md) | [Качество](results/011/metrics.csv), [подбор](results/011/tuning.csv), [аудит](results/011/episteme-receipt.json) |
| 012. Избыточная длина и калибровка | [Дополнительная проверка](research/protocols/012.md) | [Качество](results/012/metrics.csv), [подбор](results/012/tuning.csv) |
| 013. Механизм ошибок и размер калибровочной выборки | [Три симуляции](research/protocols/013.md) | [Качество](results/013/metrics.csv), [сводка](results/013/manifest.json), [аудит](results/013/episteme-receipt.json) |
| 014. Калибровка на открытых таблицах | [Четыре таблицы UCI](research/protocols/014.md) | [По парам](results/014/paired.csv), [сводка](results/014/manifest.json), [анализ](research/public-calibration.md) |
| 015. Редкость суммы и коэффициентов | [0, 9 и 100 дополнительных заявок](research/protocols/015.md) | [Полнота](results/015/metrics.csv), [девятки](results/015/batches.csv), [сводка](results/015/manifest.json), [аудит](results/015/episteme-receipt.json) |
| 016. Совпадение траекторий | [128 пар компаний](research/protocols/016.md) | [Прогнозы](results/016/predictions.csv), [путь по деревьям](results/016/traces.csv), [разбор](research/credit-twins.md) |
| 017. Проверка эффекта порядка | [16 повторных обучений диагностики](research/protocols/017.md) | [По блокам](results/017/blocks.csv), [сводка](results/017/manifest.json), [рисунок](results/017/order.png) |
| 018. Перенос по наблюдаемым исходам | [Два последовательных расширения](research/protocols/018.md) | [Попадания](results/018/metrics.csv), [сводка](results/018/manifest.json), [аудит](results/018/episteme-receipt.json) |
| 019. Объём разметки и масштаб компаний | [75–600 исторических исходов](research/protocols/019.md) | [Сводка](results/019/manifest.json), [график](results/019/budgets.png) |
| 020. Выбор одной из девяти | [Пороговые зависимости](research/protocols/020.md) | [Выбор методов](results/020/choices.csv), [разбор](research/first-nine.md), [интерактив](results/020/review.html) |
| 021. Сопоставимое обучение | [Протокол](research/protocols/021.md) | [Отчёт](research/021.md), [численные результаты](results/021) |
| 022. Выбор при близкой потере на валидации | [Протокол](research/protocols/022.md) | [Отчёт](research/022.md), [численные результаты](results/022) |
| 023. Размер выборки и глубина | [Протокол](research/protocols/023.md) | [Отчёт](research/023.md), [численные результаты](results/023) |
| 024. Штраф C в LightGBM | [Протокол](research/protocols/024.md) | [Отчёт](research/024.md), [численные результаты](results/024) |
| 025. Память строки и сжатие | [Протокол](research/protocols/025.md) | [Отчёт](research/025.md), [численные результаты](results/025) |
| 026. История при выборе разбиения | [Протокол](research/protocols/026.md) | [Отчёт](research/026.md), [численные результаты](results/026) |
| 027. Два правила роста дерева | [Протокол](research/protocols/027.md) | [Отчёт](research/027.md), [численные результаты](results/027) |
| 028. Новые задачи UCI | [Протокол](research/protocols/028.md) | [Отчёт](research/028.md), [численные результаты](results/028) |
| 029. Роль случайного запуска и настроек | [Протокол](research/protocols/029.md) | [Отчёт](research/029.md), [результаты](results/029), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.10.0) |
| 030. Повторный подбор и новые разбиения | [Протокол](research/protocols/030.md) | [Отчёт](research/030.md), [результаты](results/030), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.11.0) |
| 031. Шум без памяти | [Протокол](research/protocols/031.md) | [Отчёт](research/031.md), [результаты](results/031), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.12.0) |
| 032. Случайный выбор и средний штраф | [Протокол](research/protocols/032.md) | [Отчёт](research/032.md), [результаты](results/032), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.13.0) |
| 033. Проверка на 20 других задачах UCI | [Протокол](research/protocols/033.md) | [Отчёт](research/033.md), [результаты](results/033), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.14.0) |
| 034. Одна перестановка или среднее 64 штрафов | [Протокол](research/protocols/034.md) | [Отчёт](research/034.md), [результаты](results/034), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.15.0) |
| 035. Обе панели в одинаковых режимах | [Протокол](research/protocols/035.md) | [Отчёт](research/035.md), [результаты](results/035), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.16.0) |
| 036. Четыре периода без дрейфа | [Протокол](research/protocols/036.md) | [Отчёт](research/036.md), [результаты](results/036), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.17.0) |
| 037. Дрейф признаков | [Протокол](research/protocols/037.md) | [Отчёт](research/037.md), [результаты](results/037), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.18.0) |
| 038. Прогноз будущего разрыва | [Протокол](research/protocols/038.md) | [Отчёт](research/038.md), [результаты](results/038), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.19.0) |
| 039. Прямой штраф в LightGBM | [Протокол](research/protocols/039.md) | [Отчёт](research/039.md), [результаты](results/039), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.20.0) |
| 040. Случайные приоритеты при дрейфе | [Протокол](research/protocols/040.md) | [Отчёт](research/040.md), [результаты](results/040), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.21.0) |
| 041. Выдачи SBA и Prosper | [Протокол](research/protocols/041.md) | [Отчёт](research/041.md), [результаты](results/041), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.22.0) |
| 042. Почему получалось 0,5 | [Протокол](research/protocols/042.md) | [Отчёт](research/042.md), [результаты](results/042), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.23.0) |
| 043. Скоринг при сдвиге долговой нагрузки | [Протокол](research/protocols/043.md) | [Отчёт](research/043.md), [результаты](results/043), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.24.0) |
| 044. Выбор старта до новых выдач | [Протокол](research/protocols/044.md) | [Отчёт](research/044.md), [результаты](results/044), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.25.0) |
| 045. Прогноз до появления исходов | [Протокол](research/protocols/045.md) | [Отчёт](research/045.md), [результаты](results/045), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.26.0) |
| 046. Два календаря SBA 504 | [Протокол](research/protocols/046.md) | [Отчёт](research/046.md), [результаты](results/046), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.27.0) |
| 047. Малые выборки от 1 000 до 10 000 строк | [Протокол](research/protocols/047.md) | [Отчёт](research/047.md), [результаты](results/047), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.28.0) |
| 048. Четыре независимых размера выборки | [Протокол](research/protocols/048.md) | [Отчёт](research/048.md), [результаты](results/048), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.29.0) |
| 049. Чувствительность к меткам диагностики | [Протокол](research/protocols/049.md) | [Отчёт](research/049.md), [результаты](results/049), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.30.0) |
| 050. Что можно предсказать до появления меток | [Протокол](research/protocols/050.md) | [Отчёт](research/050.md), [результаты](results/050), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.31.0) |
| 051. Штраф в C++ при выборе порога LightGBM | [Протокол](research/protocols/051.md) | [Отчёт](research/051.md), [результаты](results/051), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.32.0) |
| 052. Четыре движка и малые выборки | [Протокол](research/protocols/052.md) | [Отчёт](research/052.md), [результаты](results/052), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.33.0) |
| 053. Штраф на реальных выдачах SBA и Prosper | [Протокол](research/protocols/053.md) | [Отчёт](research/053.md), [результаты](results/053), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.34.0) |
| 054. Бюджет 128 меток и случайность бустинга | [Протокол](research/protocols/054.md) | [Отчёт](research/054.md), [результаты](results/054), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.35.0) |
| 055. Порог, очередь, остановка и повтор корня | [Протокол](research/protocols/055.md) | [Отчёт](research/055.md), [результаты](results/055), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.36.0) |
| 056. Общий шум при выборе почти лучших порогов | [Протокол](research/protocols/056.md) | [Отчёт](research/056.md), [результаты](results/056), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.37.0) |
| 057. Адаптация по балансу классов | [Протокол](research/protocols/057.md) | [Отчёт](research/057.md), [результаты](results/057), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.38.0) |
| 058. Близкие копии разбиений и риск пня | [Протокол](research/protocols/058.md) | [Отчёт](research/058.md), [доказательства](research/058-theory.md), [результаты](results/058), [релиз](https://github.com/AdamCage/BoostPaths/releases/tag/v0.39.0) |
| Дополнительный анализ с SHAP и без него | [Сравнение наборов](research/ablation.md), [время](research/lean.md) | [Полнота](results/ablation/metrics.csv), [замеры](results/lean-timing.json) |
| Стоимость вычислений | [Описание замеров](research/benchmark.md) | [Медианы, квартильные интервалы и отдельные измерения](results/timing.json) |

В проект включены формулы [синтетических миров](research/worlds.md), [диагностических признаков](research/features.md), описание [четырёх открытых таблиц UCI](research/cohorts.md) и [трёх алгоритмов](research/engines.md). Все опыты с расширением лимита проведены на синтетических данных.

## Проверка готовых результатов

Для 029–035 см. [отчёты и релизы](research/random-findings.md#отчёты-и-релизы), для 021–028 — [проверку седьмого цикла](research/leafwise-findings.md#проверка-и-границы). Команды для каждого опыта есть в его отчёте. Первые четыре опыта проверяются ниже.

Команды выполняются из корня проекта в PowerShell. Эталонное окружение — Windows, CPython 3.13.1 и зависимости из uv.lock.

```powershell
uv sync --frozen --python 3.13
uv run --frozen python -m pytest -q
foreach ($id in '001','002','003','004') {
    uv run --frozen boostpaths verify $id
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $id" }
}
```

Для полной проверки EpistemeOS нужен локальный клон с [зафиксированной ревизией](https://github.com/AdamCage/EpistemeOS/tree/98bfdde732a2122796313b62c6d8ecbeb532a92d). По умолчанию ожидается соседний каталог `../EpistemeOS`. Интеграционный тест пропускается, если клона нет. Обычные вычисления и проверка сводок от него не зависят.

При повторном локальном запуске всех четырёх протоколов совпали байты 56 файлов, включая все 48 архивов с прогнозами из 001. [Список контрольных сумм](results/replay.json) исключает замеры времени, изображения и манифесты с датами. Проверка 004 опирается на тот же фиксированный снимок 001. Эти результаты подтверждают воспроизводимость на данном окружении с теми же seed.

## Регуляризация траектории

Для нового алгоритма добавлено окружение с Numba. Нужные пакеты устанавливаются в `env/regularization/.venv`. Выполняйте команды из корня проекта. Проверка 007–009 и 012–014 заново обучает модели. Проверка 010–011 восстанавливает таблицы и основные сравнения по сохранённым прогнозам. Первый вызов функций Numba включает компиляцию.

```powershell
uv sync --project env/regularization --frozen --python 3.13
uv run --project env/regularization --frozen python -m pytest -q
foreach ($id in '008','007','009') {
    uv run --project env/regularization --frozen python -m boostpaths.noise verify $id --jobs 4
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $id" }
}
foreach ($id in '010','011') {
    uv run --project env/regularization --frozen python -m boostpaths.cycle3 verify $id
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $id" }
}
uv run --project env/regularization --frozen python -m boostpaths.length_check verify --jobs 7
uv run --project env/regularization --frozen python -m boostpaths.calibration_budget verify --jobs 6
uv run --project env/regularization --frozen python -m boostpaths.public_calibration verify --jobs 4
```

Для полного переобучения 010 и 011 выберите новые каталоги и пройдите три шага ниже. При повторном запуске совпали [180 численных файлов](results/regularization-replay.json). [Аудит 011](integration/regularization.md) проверяет выбор конфигураций и пять разностей по CSV в отдельном локальном пакете EpistemeOS.

```powershell
foreach ($id in '010','011') {
    $out = "outputs/new-$id"
    foreach ($action in 'freeze','run','verify') {
        uv run --project env/regularization --frozen python -m boostpaths.cycle3 $action $id --out $out --jobs 9
        if ($LASTEXITCODE -ne 0) { throw "$action failed for $id" }
    }
}
```

Восстановить [сводные таблицы](results/regularization-tables.json) и три рисунка в исходных каталогах можно командами ниже. Модуль 012 опирается на закреплённый план 010 и при новом пути вывода использует те же профили параметров.

```powershell
uv run --project env/regularization --frozen python -m boostpaths.noise_plot
uv run --project env/regularization --frozen python -m boostpaths.regularization_report
```

Для [двух графиков 013–014](research/calibration-findings.md) запустите `uv run --project env/regularization --frozen python -m boostpaths.budget_report`. [Пересчёт 013 через EpistemeOS](integration/calibration.md) выполняется отдельно.

Для [замера времени обучения](results/regularization-timing.json) используйте свободный путь, например `uv run --project env/regularization --frozen python -m boostpaths.trajectory_timing --out outputs/new-fit-times.json`. Измерения зависят от машины и её загрузки.

Пример обучения D с нулевым исходным логитом. Модель ожидает конечные числовые признаки и бинарные метки. Индексы листьев имеют смысл в пределах дерева.

```python
from boostpaths.trajectory import fit

model = fit(X_train, y_train, mode="adaptive", lam=5, eta=0.14, rounds=40)
leaf_ids, increments = model.trace(X_test)
logits_by_step = increments.cumsum(axis=1)
```

## Перенос между расширениями лимита

Для [018–020](research/rollout-findings.md) проверка повторно обучает скоринги и диагностики, сверяет численные архивы, таблицы и сводки. Используйте из корня проекта окружение с тремя библиотеками бустинга.

```powershell
uv sync --project env/transfer --frozen --python 3.13
foreach ($module in 'historical_transfer','historical_budget','first_nine') {
    uv run --project env/transfer --frozen python -m "boostpaths.$module" verify --jobs 9
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $module" }
}
uv run --project env/transfer --frozen python -m boostpaths.rollout_figures
uv run --project env/transfer --frozen python -m boostpaths.review_nine --verify
```

Для нового расчёта каждый из трёх модулей принимает действия `freeze`, `run`, `verify` с одинаковым для этих действий параметром `--out` и отдельным каталогом для каждого опыта. Команда `uv run --project env/transfer --frozen python -m boostpaths.review_nine` заново собирает интерактивную страницу из [шаблона](templates/review_nine.html) и [записей 020](results/020/scores.csv). [Пересчёт 018 в EpistemeOS](integration/rollout.md) запускается отдельно.

## Расширение кредитного лимита

Для [015–017](research/support-findings.md) используется окружение с тремя библиотеками бустинга. Проверка заново обучает модели и сопоставляет файлы расчётов. Команды [аудита 015 через EpistemeOS](integration/support.md) выполняются отдельно.

```powershell
uv sync --project env/transfer --frozen --python 3.13
uv run --project env/transfer --frozen python -m boostpaths.support_study verify --jobs 6
uv run --project env/transfer --frozen python -m boostpaths.credit_twins verify
uv run --project env/transfer --frozen python -m boostpaths.order_replication verify --jobs 9
uv run --project env/transfer --frozen python -m boostpaths.credit_figures
```

## Перенос между алгоритмами и таблицами

Для 005 и 006 используется отдельное окружение с XGBoost и LightGBM. Команды ниже выполняются из корня проекта и сохраняют исходное окружение первого цикла.

```powershell
uv sync --project env/transfer --frozen --python 3.13
uv run --project env/transfer --frozen python -m pytest -q
foreach ($id in '005','006') {
    uv run --project env/transfer --frozen python -m boostpaths.cycle2 verify $id
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $id" }
}
uv run --project env/transfer --frozen python -m boostpaths.ablation --verify
```

Для полного повтора используйте свободные каталоги. При прерывании сохраните неполный расчёт и выберите новый путь. 006 использует проверенные исходные группы из `results/005` при любом каталоге вывода. Дополнительный анализ читает исходные результаты обоих экспериментов.

```powershell
foreach ($id in '005','006') {
    $out = "outputs/new-$id"
    foreach ($action in 'freeze','run','verify') {
        uv run --project env/transfer --frozen python -m boostpaths.cycle2 $action $id --out $out --jobs 8
        if ($LASTEXITCODE -ne 0) { throw "$action failed for $id" }
    }
}
uv run --project env/transfer --frozen python -m boostpaths.ablation --out outputs/new-ablation
uv run --project env/transfer --frozen python -m boostpaths.lean --out outputs/new-timing.json
```

Команда `uv run --project env/transfer --frozen python -m boostpaths.transfer_report` заново строит два рисунка и разбор случая в исходных каталогах результатов. Для этого заново обучается одна модель LightGBM и проверяются шесть точек профиля. [Сверка повторного запуска](results/transfer-replay.json) охватывает численные CSV и архивы 005–006. [Отдельная инструкция EpistemeOS для 005](integration/transfer.md) описывает пересчёт трёх разниц полноты без переобучения.

## Новое воспроизведение первого цикла

Для каждого нового запуска задайте отдельный пустой каталог. Сохранённые результаты защищены от повторного запуска в ту же папку. Lock фиксирует байты протокола, параметров, численного кода и uv.lock. Для 003 включено содержимое таблицы, для 004 — исходный снимок 001. Это локальная фиксация, которую можно проверить на согласованность. Независимую отметку времени она не предоставляет.

```powershell
$id = '001'
$out = "outputs/new-$id"
uv run --frozen boostpaths freeze $id --out $out
uv run --frozen boostpaths run $id --out $out --jobs 4
uv run --frozen boostpaths report $id --out $out
uv run --frozen boostpaths verify $id --out $out
```

Подставьте 002, 003 или 004 для другого протокола. Параллельные задания доступны для 001 и 004. После прерывания 001 повторите команду run для того же снимка, готовые панели читаются из кэша. Для остальных протоколов при прерывании сохраните неполную папку и используйте новый путь. 004 по дизайну перепроверяет исходные прогнозы из `results/001`, даже при другом пути вывода. report для 002 переобучает одну модель и сверяет все шесть точек иллюстрации с CSV.

```powershell
uv run --frozen python -m boostpaths.benchmark --out outputs/timing.json
uv run --frozen python -X utf8 integration/run_episteme.py results/001/scores.csv --work .research/new-audit
uv run --frozen python -X utf8 integration/run_episteme.py --verify --work .research/new-audit
```

EpistemeOS регистрирует отдельный протокол пересчёта по готовому CSV, выполняет анализ и повторный подсчёт, формирует локальный экспорт и проверяет его. Здесь используются детерминированные роли. Научное рецензирование и проверка на другой популяции остаются отдельными задачами.

## Получение пути из собственной модели

```python
from boostpaths.paths import extract_path

path = extract_path(model, X)
raw_prefixes = path.raw
per_tree = path.increments
leaves = path.leaf
```

Ожидается обученный бинарный CatBoost со скалярными листьями без построчного baseline. Для сценарного сравнения подготовьте две матрицы одной и той же группы в одинаковом порядке, пересчитав все зависимые признаки. Разность двух матриц вкладов даёт точное разложение разрыва в логитах по деревьям одной модели.
