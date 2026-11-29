
from pathlib import Path

import numpy as np
import pandas as pd

from database.connection import (
    get_connection,
    initialize_database,
)
from pipelines.validate_data import main as validate_data


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"

KEYS = ["battery_id", "cycle"]

COLUMNS = [
    "battery_id",
    "cycle",
    "ambient_temperature",
    "mean_voltage",
    "min_voltage",
    "max_voltage",
    "mean_current",
    "mean_temperature",
    "max_temperature",
    "discharge_time",
    "capacity",
    "soh",
]


def load_data() -> None:

    # 1. Extract
    validate_data()

    features = pd.read_csv(
        DATA_DIR / "multi_battery_features.csv"
    )

    soh = pd.read_csv(
        DATA_DIR / "multi_battery_soh.csv"
    )

    # 2. Transform
    df = features[COLUMNS].copy()

    shared = [
        "ambient_temperature",
        "capacity",
        "soh",
    ]

    aligned = df[KEYS + shared].merge(
        soh[KEYS + shared],
        on=KEYS,
        validate="one_to_one",
        suffixes=("_feature", "_soh"),
    )

    for column in shared:
        if not np.allclose(
            aligned[f"{column}_feature"],
            aligned[f"{column}_soh"],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(
                f"Dataset mismatch: {column}"
            )

    print("Shared columns consistency: PASSED")

    df = df.sort_values(KEYS)

    initial = (
        df.groupby("battery_id", as_index=False)
        .first()
    )

    battery_records = [
        (
            row.battery_id,
            "NASA Battery Aging Dataset",
            float(row.capacity),
        )
        for row in initial.itertuples(index=False)
    ]

    cycle_records = [
        (
            str(row.battery_id),
            int(row.cycle),
            *[
                float(getattr(row, column))
                for column in COLUMNS[2:]
            ],
        )
        for row in df.itertuples(index=False)
    ]

    # 3. Load
    initialize_database()

    conn = get_connection()

    try:
        with conn:

            conn.execute(
                "DELETE FROM battery_cycles"
            )

            conn.execute(
                "DELETE FROM batteries"
            )

            conn.executemany(
                """
                INSERT INTO batteries (
                    battery_id,
                    source,
                    initial_capacity
                )
                VALUES (?, ?, ?)
                """,
                battery_records,
            )

            conn.executemany(
                """
                INSERT INTO battery_cycles (
                    battery_id,
                    cycle,
                    ambient_temperature,
                    mean_voltage,
                    min_voltage,
                    max_voltage,
                    mean_current,
                    mean_temperature,
                    max_temperature,
                    discharge_time,
                    capacity,
                    soh
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                cycle_records,
            )

            battery_count = conn.execute(
                "SELECT COUNT(*) FROM batteries"
            ).fetchone()[0]

            cycle_count = conn.execute(
                "SELECT COUNT(*) FROM battery_cycles"
            ).fetchone()[0]

            if battery_count != len(battery_records):
                raise ValueError("Battery count mismatch")

            if cycle_count != len(cycle_records):
                raise ValueError("Cycle count mismatch")

        print("\n===== ETL RESULT =====")
        print("Batteries:", battery_count)
        print("Cycle records:", cycle_count)
        print("ETL completed successfully")

    finally:
        conn.close()


if __name__ == "__main__":
    load_data()

