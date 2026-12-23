# Temperature anomalies in northwestern Eurasia

This project studies the persistence of monthly temperature anomalies in northwestern Eurasia over 1940–2025. The main analysis uses ECA&D daily observations and compares detrended temperatures one and two months apart.

See the [study protocol](research/protocol.md), [post-review addendum](research/protocol_addendum_1_2.md), [results including warm and cold persistence and annual extremes](research/results.md), [reproduction guide](eca_inventory/README.md) and [terrain methods](eca_inventory/TERRAIN.md). These documents are in Russian.

The [first-draft audit](research/audit_draft_1.md) records the numerical checks, figure comparisons and remaining protocol issues. After generating the tables, run `python eca_inventory/check_manuscript.py` to cross-check the estimates.

## Post-review sensitivity checks

| Stage | Methods and findings (Russian) | Derived results |
|---|---|---|
| B. Spatial weights | [Plan](research/weighting_plan.md) and [report](research/weighting_results.md) | [Tables and figure](results/weighting/) and [interactive map](results/weighting/map.html) |
| C. Observation periods and month boundaries | [Plan](research/time_plan.md) and [report](research/time_results.md) | [Tables](results/time/), [calendar windows](results/time/calendar.png) and [intervals](results/time/time.png) |
| D. Pearson, Fisher and Spearman | [Methods and findings](research/correlation_check.md) | [Estimates and paired differences](results/correlation_check.csv) |
| E. Coastal geography | [Plan](research/sea_plan.md) and [report](research/sea_results.md) | [Tables](results/sea/), [coastal gradient](results/sea/coast.png), [sensitivity](results/sea/sensitivity.png) and [residual maps](results/sea/residuals.png) |
| F. Warm and cold persistence | [Plan](research/repeat_plan.md), [report](research/repeat_results.md) and [February literature review](research/february_literature.md) | [Tables](results/repeat/), [monthly transitions](results/repeat/months.png) and [seasonal contrasts](results/repeat/seasons.png) |
| G. Interpretation (in progress) | [Literature review](research/literature.md) and [bibliography](research/references.bib) | [Physical interpretation and proposed article outline](research/interpretation.md) |

Download the map and open it locally in a browser. Each report includes reproduction commands. We acknowledge the [ECA&D data providers](eca_inventory/README.md#источники). The repository excludes raw daily observations.

## Exploratory analysis of Taranix exports

Use Python 3.12 and install the dependency from the repository root.

```sh
python -m pip install -r requirements.txt
```

Supply one UTF-8 CSV per station in the Taranix monthly export format. Use Russian month names, a semicolon delimiter and a decimal point. Each year and month pair must be unique. This example illustrates the format with synthetic values.

```csv
Год;Месяц;Температура (°C)
1940;Январь;-2.5
1940;Февраль;-1.3
```

To inspect a single station across all available years, run the following command. The annual column averages the available months, including in partial years.

```sh
python temperature_parser.py station_a.csv table.csv
```

For comparison, supply a label and a file path for each station.

```sh
python temperature_analysis.py results --station A station_a.csv --station B station_b.csv
```

## Reading the results

The comparison uses years with all 12 months present at every supplied station. Adding a station can change the reference years and all calculated values. The scripts write UTF-8 CSV files with semicolons and decimal commas.

| Output | Contents |
| --- | --- |
| `temperature_table.csv` | Monthly observations, annual means for complete years and monthly means over the common years |
| `temperature_anomalies.csv` | Each observation minus that station's mean for the same calendar month, in °C, and the annual mean anomaly |
| `temperature_correlations.csv` | Pearson correlation between each month's anomaly and the mean anomaly of the other 11 months, plus the number of common years |

The correlations include long-term trends and use months both before and after the month of interest, where available within the year. A blank coefficient indicates an undefined correlation. Check the common year count against the study's 50-year selection criterion before interpreting the results. The script accepts shorter series for exploratory use.
