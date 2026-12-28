"""Aggregate the MetroPT-3 CSV to minutes and load it into SQLite.

    python -m pipelines.load_compressor PATH_TO_CSV

Failure reports are never written to the database.
"""

import argparse

from pathlib import Path

import pandas as pd

from database.connection import (
    get_connection,
    initialize_database
)


EQUIPMENT_ID = "C0001"

SOURCE = "MetroPT-3 (UCI 791, CC BY 4.0)"

# "DV_eletric" is spelled this way in the published file.
AGGREGATIONS = {
    "sample_count": ("TP2", "size"),
    "tp2_mean": ("TP2", "mean"),
    "tp3_mean": ("TP3", "mean"),
    "tp3_min": ("TP3", "min"),
    "reservoirs_mean": ("Reservoirs", "mean"),
    "dv_pressure_mean": ("DV_pressure", "mean"),
    "motor_current_mean": ("Motor_current", "mean"),
    "oil_temp_mean": ("Oil_temperature", "mean"),
    "oil_temp_max": ("Oil_temperature", "max"),
    "load_ratio": ("DV_eletric", "mean"),
    "lps_active": ("LPS", "max")
}

COLUMNS = ["timestamp", *sorted(
    {source for source, _ in AGGREGATIONS.values()}
)]


def aggregate_minutes(raw: pd.DataFrame) -> pd.DataFrame:

    missing = set(COLUMNS) - set(raw.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if raw[COLUMNS].isna().any().any():
        raise ValueError("Missing values in source data")

    timestamps = pd.to_datetime(raw["timestamp"])

    if timestamps.duplicated().any():
        raise ValueError("Duplicate timestamps")

    result = raw.groupby(
        timestamps.dt.floor("min").rename("minute")
    ).agg(**AGGREGATIONS)

    result["lps_active"] = result["lps_active"].astype(int)

    return result.reset_index()


def save_minutes(minutes: pd.DataFrame) -> int:

    initialize_database()

    data = minutes.copy()

    data.insert(0, "equipment_id", EQUIPMENT_ID)

    data["minute"] = data["minute"].dt.strftime("%Y-%m-%dT%H:%M")

    names = ", ".join(data.columns)

    marks = ", ".join("?" * len(data.columns))

    conn = get_connection()

    try:

        # One transaction: a failed run keeps the old data.
        with conn:

            conn.execute(
                "INSERT OR IGNORE INTO equipment VALUES (?, ?, ?)",
                (EQUIPMENT_ID, "compressor", SOURCE)
            )

            conn.execute(
                "DELETE FROM compressor_minutes "
                "WHERE equipment_id = ?",
                (EQUIPMENT_ID,)
            )

            conn.executemany(
                f"INSERT INTO compressor_minutes ({names}) "
                f"VALUES ({marks})",
                data.astype(object).values.tolist()
            )

    finally:
        conn.close()

    return len(data)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Load the MetroPT-3 compressor data"
    )

    parser.add_argument("csv", type=Path)

    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    minutes = aggregate_minutes(
        pd.read_csv(args.csv, usecols=COLUMNS)
    )

    count = save_minutes(minutes)

    print("===== COMPRESSOR ETL RESULT =====")
    print("Equipment:", EQUIPMENT_ID)
    print("Minutes:", count)
    print("Start:", minutes["minute"].min())
    print("End:", minutes["minute"].max())


if __name__ == "__main__":
    main()
