import argparse
from pathlib import Path

import pandas as pd


MONTHS = [
    "Январь", "Февраль", "Март", "Апрель", "Май", "Июнь",
    "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь",
]
YEAR = "Год"
MONTH = "Месяц"
TEMPERATURE = "Температура (°C)"
ANNUAL_MEAN = "Средняя за год"
MONTHLY_MEAN = "Средняя по годам"


def read_temperatures(source: Path) -> pd.DataFrame:
    data = pd.read_csv(
        source,
        sep=";",
        encoding="utf-8-sig",
        usecols=[YEAR, MONTH, TEMPERATURE],
        dtype={YEAR: "int64", MONTH: "string", TEMPERATURE: "float64"},
    )
    if data.empty:
        raise ValueError("В исходном CSV нет строк с данными.")
    if not data[MONTH].isin(MONTHS).all():
        raise ValueError("В исходном CSV есть пустые или неизвестные названия месяцев.")
    if data.duplicated([YEAR, MONTH]).any():
        raise ValueError("В исходном CSV повторяются пары «год — месяц».")

    return (
        data.pivot(index=YEAR, columns=MONTH, values=TEMPERATURE)
        .sort_index()
        .reindex(columns=MONTHS)
    )


def convert_temperatures(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("Укажите другой путь для выходного CSV.")

    temperatures = read_temperatures(source)
    monthly_means = temperatures.mean(axis=0)
    temperatures[ANNUAL_MEAN] = temperatures.mean(axis=1)
    temperatures.loc[MONTHLY_MEAN, MONTHS] = monthly_means
    temperatures.to_csv(
        destination, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.2f"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводная таблица температур по годам и месяцам.")
    parser.add_argument("source", type=Path, help="Исходный CSV")
    parser.add_argument("destination", type=Path, help="Выходной CSV")
    args = parser.parse_args()
    try:
        convert_temperatures(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
