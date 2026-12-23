# Охват суточной температуры ECA&D за 1940–2025 годы

Срез от 11.12.2026. Сравнение охватывает доступные для скачивания ряды TG. Одна строка в stations.csv соответствует одному STAID. В eligible.csv включены станции, прошедшие порог хотя бы в одном наборе. Оба файла используют точку с запятой и десятичную запятую.

- Non-blended — максимум числа полных лет одного SOUID на станцию. При равенстве выбран меньший SOUID. Все отдельные ряды сохранены в nonblend.csv.
- Blended — число полных лет объединённого ряда по STAID. В него могут входить соседние пункты и сообщения международного обмена. Результаты по каждому ряду сохранены в blend.csv.
- Полный год содержит все календарные дни, включая 29 февраля в високосном году. У каждого дня есть TG с Q_TG = 0 и значением, отличным от −9999. Годы могут идти с перерывами.
- Years_NB и Years_B перечисляют полные годы. Common_years показывает размер их пересечения для выбранной пары, Pass_NB и Pass_B — выполнение порога 50 лет.
- Координаты и высоты взяты из stations.txt по STAID. У источников внутри одной станции могут быть свои координаты. Совпадающие координаты и общие исходные наблюдения требуют проверки перед пространственным анализом.
- Для NO, DK, SE и FI использован код CN из каталога, включая острова. Для RU выбраны 11 субъектов СЗФО по Natural Earth Admin 1. Для точек вне полигонов в пределах 10 км использован ближайший субъект округа. Такие случаи отмечены Coastal_match и звёздочкой в исходных сводках. KR обозначает Карелию.

## Повторение расчёта таблиц

Использованы Python 3.12, pandas, numpy, pyshp и shapely. Поместите три архива в одну папку с указанными именами. Выполните `python inventory.py путь_к_папке`. Сводки CSV сохраняются рядом со скриптом.

| Архив | SHA-256 для проверенного среза |
|---|---|
| [nonblend.zip](https://knmi-ecad-assets-prd.s3.amazonaws.com/download/ECA_nonblend_tg.zip) | 509F7BA12DA3B679AB2112E5B5AD8C82D24CF15A655128084C80BAE6DB5ED22A |
| [blend.zip](https://knmi-ecad-assets-prd.s3.amazonaws.com/download/ECA_blend_tg.zip) | 18B69E8942E9F3C1D148FDE3B0EA3E5EF43A531C2F0D50F2B503DD64871BE58E |
| [admin.zip](https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip) | EFC59726337323058F9446210ADC96673179CD344E053666EE3D28CB58BA2B05 |

## География по протоколу 1.0

К трём архивам выше добавьте [coastline.zip](https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_coastline.zip) и [minor.zip](https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_minor_islands_coastline.zip) из Natural Earth 1:10 млн. В проверенном срезе внутренние версии слоёв — 5.0.0-pre9 и 4.1.0. Команды из корня проекта для папки архивов data

```sh
python -m pip install -r eca_inventory/requirements.txt
python eca_inventory/inventory.py data --protocol --output eca_inventory/protocol
python eca_inventory/geography.py data --output eca_inventory/protocol
```

Флаг --protocol включает код SJ и арктические STAID 1067 и 2958, исключает Фареры. В geography.csv одна строка на STAID, проходящий 50 лет хотя бы в одной версии. Candidate_NB и Candidate_B учитывают 10 км вокруг разведочных точек и 50 последовательных пар декабрь → январь, между отдельными парами допускаются пропуски. Это кандидаты до проверки дублей.

Elevation_m и координаты станции взяты из stations.txt. Поля Source_* описывают выбранный SOUID Non-blended по sources.txt, включая строки, где порог прошёл только Blended. Для Blended это сравнение с опорным пунктом, остальные источники внутри ряда требуют отдельной проверки. Height_delta_m — высота источника минус высота станции. Check_metadata отмечает пропуск, отличие координат свыше метра или различающиеся высоты.

Coast_km — расстояние от станции до основной линии. Minor_km — до берегов малых островов. Nearest_km — минимум двух расстояний. Check_island отмечает сокращение более чем на 1 км, это ориентир при проверке карты. Расчёт ведётся на сфере радиуса 6371 км до ближайшей точки дуги между соседними вершинами либо до конца дуги. Точность картографической линии ограничена масштабом. Дополнительный слой служит для проверки чувствительности.

## Дубли и происхождение наблюдений

После geography.py выполните из корня проекта

```sh
python eca_inventory/audit.py data --output eca_inventory/protocol
```

Для каждой версии отдельно сравниваем кандидатов за 1940–2025 годы. Дубль совпадает по всем прошедшим контроль дням, включая дни неполных лет, и TG в десятых долях градуса. Сохраняем меньший STAID. Если после отбора только полных лет появляются дополнительные совпадения, отмечаем их отдельно. Для расчёта долей источников и пересечений используем только полные годы. В выпуске 11.12.2026 суточные номера источников Blended ниже 900000 приводим к каталогу прибавлением 100000. Для каждой пары STAID и SOUID проверяем наличие в sources.txt.

| Файл | Содержание |
|---|---|
| sample.csv | Отобранные ряды по версиям NB и B. Paired отмечает общую выборку с 50 переходами через Новый год. Shared_B означает пересечение с другим оставленным рядом Blended. |
| audit.csv | Все кандидаты. Keep_STAID — представитель группы полных дублей. Full_only_STAID — представитель при сравнении исключительно полных лет. Other_share — доля дней из источников, отличных от выбранного Non-blended. |
| origins.csv | Дни и доля каждого источника внутри ряда. Первая и последняя даты задают крайние наблюдения с возможными перерывами. |
| shared_B.csv и shared_NB.csv | Пары рядов с общими днями одного SOUID. Share_common — доля от общих дат, Share_shorter — от числа дней более короткого ряда. |
| paired.csv | Совпадающие STAID двух версий, число общих полных лет и переходов (Pairs), число дней со сменой источника и температуры. Для анализа берём Pairs ≥ 50. |
| source_checks.csv | Сверка источников Blended с индивидуальными файлами Non-blended. Повторно использованный день учитывается для каждого получателя. |

## Зафиксированные выборки

В [samples.json](samples.json) записаны номера STAID и контрольные суммы пяти архивов. После audit.py выполните проверку на Python 3.12

```sh
python eca_inventory/verify.py data --output eca_inventory/protocol
```

Основная выборка NB содержит 235 станций, расширенная B — 621 после удаления 78 дублей из 699 кандидатов. В парную выборку paired вошли 227 общих станций с минимум 50 переходами декабрь → январь на пересечении полных лет. Для неё тренды обеих версий оцениваются заново по общим годам. Выборки пересекаются.

Ссылки на архивы могут со временем отдавать новый выпуск. При несовпадении контрольных сумм проверка остановится. Исходные наблюдения и промежуточные файлы каталога `protocol` в репозиторий не входят. Производные таблицы и рисунки для проверок [пространственных весов](../research/weighting_results.md) и [временных окон](../research/time_results.md) опубликованы в [results](../results/).

## Расчёты после проверки выборок

Используйте Python 3.12 и зависимости из этой папки. В командах ниже data обозначает каталог архивов инвентаризации, maps — каталог с land.zip и lakes.zip из [описания рельефа](TERRAIN.md). Команды выполняются из корня проекта.

```sh
python eca_inventory/water.py maps --output eca_inventory/protocol
python eca_inventory/analyze.py data --output eca_inventory/protocol
python eca_inventory/coast.py
python eca_inventory/spatial_checks.py data
python eca_inventory/heatmap.py
python eca_inventory/coast_plot.py
```

Для H4 после analyze.py выполните три команды из [инструкции по рельефу](TERRAIN.md), затем

```sh
python eca_inventory/h4.py
python eca_inventory/h4_plot.py
```

Результаты сохраняются в eca_inventory/protocol. В CSV разделитель полей — точка с запятой, десятичный знак — запятая. В парной выборке P сохраняется один набор аномалий после проверки тождества двух версий на общих полных годах. Если наблюдения разойдутся, скрипт остановится.

| Файлы | Содержание |
|---|---|
| water.csv, station_results.csv | Доли воды, география, веса и сезонные показатели |
| anomalies.csv, correlations.csv, regional.csv | Месячные температуры, аномалии, корреляции станций и региональные средние |
| paired_check.csv | Сравнение версий на общих датах |
| coast_intervals.csv, weight_intervals.csv | Интервалы H1–H3 и проверка выбора весов |
| diagnostics.csv, distance_groups.csv, spatial_checks.csv, water_models.csv | Остатки регрессий, группы расстояний, проверки сети и модели с долями воды |
| h4_checks.csv, h4_stations.csv | Оценки H4 и влияние станций. SW — разность летнего и зимнего наклонов в первой таблице и разность сезонных корреляций во второй |
| heatmap.html, coast.html, terrain.html, h4.html | Автономные графики |

Основные выводы и ограничения приведены в [сводке результатов](../research/results.md).

## Проверки D и E после рецензирования

После `coast.py` из корня проекта выполните следующие команды. В папке `data` нужны `coastline.zip` для расчёта и `land.zip`, `lakes.zip` для карт.

```sh
python eca_inventory/correlation_check.py
python eca_inventory/sea_checks.py data
python eca_inventory/sea_plot.py data
```

[Сравнение корреляций](../research/correlation_check.md) даёт [таблицу оценок](../results/correlation_check.csv). [Географический анализ](../research/sea_results.md) сохраняет [таблицы и рисунки](../results/sea/). Обе проверки используют исходную выборку NB.

## Дополнительные анализы по разделу 7

После analyze.py выполните команды из корня проекта. Расчёт рельефа для этих этапов не требуется.

```sh
python eca_inventory/persistence_tables.py
python eca_inventory/persistence_plot.py
python eca_inventory/annual.py
python eca_inventory/annual_plot.py
```

Для NB выполняются 5000 общих пятилетних блочных повторов с переоценкой трендов и границ групп в каждом повторе. Для двух этапов используются отдельные потоки PCG64 с SeedSequence([19402025, 7]) и SeedSequence([19402025, 8]). Для B и P сохраняются точечные оценки. Интервалы 95% поисковые, без поправок на множественные сравнения.

| Файлы в eca_inventory/protocol | Содержание |
|---|---|
| persistence_station.csv | Границы терцилей стартового месяца, девять численностей переходов и превышения над фоном для каждой станции |
| persistence_matrix.csv | Both из Starts — число переходов из начальной группы в целевую. Targets из Pairs — число попаданий в целевую группу среди всех тех же пар. Проценты усредняются с пространственными весами, численности суммируются без весов |
| persistence_summary.csv, persistence_intervals.csv | Частоты, разности в процентных пунктах и интервалы. Band обозначает нижнюю границу группы в км (0, 25, 100, 200, 300), All — всю сеть, per100km — наклон с поправкой на широту и высоту. Сезон задан стартовым месяцем |
| annual_years.csv, annual_station.csv | Годовые аномалии, категории лет, помесячные вклады в °C и оценки по станциям. Centered — отклонение от постоянной нормы, Detrended — остаток после удаления тренда |
| annual_summary.csv, annual_contrasts.csv | Оценки по сети и парные разности. Month=0 — годовое среднее в группе, R11 — корреляция с остальными месяцами, R9 — с январём и маем–декабрём. Change — результат после удаления тренда минус исходный |
| persistence.html, annual.html | Автономные интерактивные таблицы |

Необязательная команда `python eca_inventory/annual_pilot.py` повторяет сравнение на шести исходных выгрузках Taranix. Для неё в корне проекта нужен ровно один файл с окончанием `station-ID.csv` для каждого ID из групп (6602, 6626, 6845) и (6617, 6824, 6565). Общие годы определяются внутри каждой тройки. Результат — annual_pilot.csv. Эти выгрузки не входят в репозиторий.

## Проверка F после рецензирования

После `persistence_tables.py` выполните из корня проекта

```sh
python eca_inventory/repeat_checks.py
python -m pip install matplotlib==3.11.2
python eca_inventory/repeat_plot.py
```

[Отчёт F](../research/repeat_results.md) сопоставляет пороги температурных групп, два определения сезона и ожидаемые частоты при наблюдаемой корреляции. [Таблицы и рисунки](../results/repeat/) относятся к исходной сети NB. [Обзор по февралю](../research/february_literature.md) обсуждает возможные физические объяснения и направления дальнейшей работы.

## Иллюстрации для статьи

[Инструкция по сборке](FIGURES.md) описывает обе редакции. Для второй подготовлены пять рисунков основного текста, пять рисунков приложений, таблицы и альбом с подписями. [Альбом второй редакции](../results/edition2/figures.pdf) и [таблицы](../results/edition2/tables.md) доступны в репозитории.

## Источники

We acknowledge the data providers in the ECA&D project. Klein Tank, A.M.G. and Coauthors, 2002. Daily dataset of 20th-century surface air temperature and precipitation series for the European Climate Assessment. Int. J. of Climatol., 22, 1441–1453. Data and metadata available at https://www.ecad.eu.

[Условия использования ECA&D](https://www.ecad.eu/documents/ECAD_datapolicy.pdf) · [Natural Earth](https://www.naturalearthdata.com/) · [Leaflet](https://leafletjs.com/)

