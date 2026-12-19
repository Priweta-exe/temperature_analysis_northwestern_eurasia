import argparse
import sys
from pathlib import Path

import pandas as pd

from temperature_parser import (
    ANNUAL_MEAN,
    MONTHLY_MEAN,
    MONTHS,
    YEAR,
    read_temperatures,
)


STATION = "Станция"
YEAR_COUNT = "Полных общих лет"
YEARS = pd.RangeIndex(1940, 2026, name=YEAR)
OUTPUT_FILES = (
    "temperature_table.csv",
    "temperature_anomalies.csv",
    "temperature_correlations.csv",
)


def create_tables(stations: dict[str, Path], output_dir: Path) -> int:
    destinations = [output_dir / name for name in OUTPUT_FILES]
    source_paths = {path.resolve() for path in stations.values()}
    if any(path.resolve() in source_paths for path in destinations):
        raise ValueError("Выходной CSV совпадает с исходным файлом.")

    temperatures = {
        name: read_temperatures(source).reindex(YEARS)
        for name, source in stations.items()
    }
    common_years = YEARS
    for table in temperatures.values():
        common_years = common_years.intersection(table.dropna().index)
    if len(common_years) < 2:
        raise ValueError("Для корреляции нужно не менее двух общих полных лет.")

    temperature_tables = {}
    anomaly_tables = {}
    correlations = []
    for name, table in temperatures.items():
        complete = table.loc[common_years]
        normals = complete.mean()

        temperature_table = table.assign(
            **{ANNUAL_MEAN: table.mean(axis=1, skipna=False)}
        )
        temperature_table.loc[MONTHLY_MEAN, MONTHS] = normals
        temperature_tables[name] = temperature_table

        anomalies = complete - normals
        anomaly_tables[name] = anomalies.assign(
            **{ANNUAL_MEAN: anomalies.mean(axis=1)}
        )

        row = {STATION: name, YEAR_COUNT: len(common_years)}
        for month in MONTHS:
            rest_of_year = anomalies.drop(columns=month).mean(axis=1)
            if complete[month].nunique() > 1 and rest_of_year.nunique() > 1:
                row[month] = anomalies[month].corr(rest_of_year)
            else:
                row[month] = float("nan")
        correlations.append(row)

    tables = (
        pd.concat(temperature_tables, names=[STATION, YEAR]),
        pd.concat(anomaly_tables, names=[STATION, YEAR]),
        pd.DataFrame(correlations).set_index(STATION),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for table, destination in zip(tables, destinations):
        table.to_csv(
            destination, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.4f"
        )
    return len(common_years)


def main() -> None:
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Анализ температур станций за 1940–2025 годы.")
    parser.add_argument("output_dir", type=Path, help="Папка для трёх выходных CSV")
    parser.add_argument(
        "--station", action="append", nargs=2, required=True, metavar=("НАЗВАНИЕ", "CSV"),
        help="Название станции и путь к исходной выгрузке. Укажите для каждой станции.",
    )
    args = parser.parse_args()
    stations = {name: Path(source) for name, source in args.station}
    if len(stations) != len(args.station):
        parser.error("Названия станций должны быть уникальными.")
    if len({source.resolve() for source in stations.values()}) != len(stations):
        parser.error("Укажите отдельную выгрузку для каждой станции.")

    try:
        year_count = create_tables(stations, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Общих полных лет: {year_count}. Таблицы сохранены в {args.output_dir}.")


if __name__ == "__main__":
    main()
