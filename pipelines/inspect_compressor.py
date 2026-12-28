"""Profile the MetroPT-3 CSV before designing the final loader.

    python -m pipelines.inspect_compressor PATH_TO_CSV

Prints a short report only. The CSV is not modified.
"""

import argparse

from pathlib import Path

import pandas as pd


# Windows from the UCI page. Evaluation only: never load
# these into the Agent database or knowledge base.
FAILURE_WINDOWS = {
    "F1": ("2020-04-18 00:00", "2020-04-18 23:59"),
    "F2": ("2020-05-29 23:30", "2020-05-30 06:00"),
    "F3": ("2020-06-05 10:00", "2020-06-07 14:30"),
    "F4": ("2020-07-15 14:30", "2020-07-15 19:00")
}


def profile(data: pd.DataFrame) -> dict:

    if "timestamp" not in data.columns:
        raise ValueError("Missing column: timestamp")

    data = data.drop(
        columns=[
            name for name in data.columns
            if name.startswith("Unnamed") or name == "index"
        ]
    ).copy()

    data["timestamp"] = pd.to_datetime(data["timestamp"])

    ordered = data["timestamp"].is_monotonic_increasing

    data = data.sort_values("timestamp")

    step = data["timestamp"].diff().dt.total_seconds().dropna()

    gaps = step[step > 600]

    failures = {}

    for name, (start, end) in FAILURE_WINDOWS.items():

        inside = data["timestamp"].between(start, end)

        failures[name] = int(inside.sum())

    return {
        "rows": len(data),
        "columns": list(data.columns),
        "start": data["timestamp"].min(),
        "end": data["timestamp"].max(),
        "sorted_by_time": bool(ordered),
        "duplicate_timestamps": int(
            data["timestamp"].duplicated().sum()
        ),
        "missing_values": int(data.isna().sum().sum()),
        "step_seconds": step.quantile(
            [0.01, 0.5, 0.99]
        ).round(1).tolist(),
        "gaps_over_10_min": len(gaps),
        "longest_gap_hours": round(
            gaps.max() / 3600, 1
        ) if len(gaps) else 0.0,
        "rows_in_failure_windows": failures,
        "rows_per_month": data["timestamp"]
        .dt.strftime("%Y-%m")
        .value_counts()
        .sort_index()
        .to_dict(),
        "summary": data.select_dtypes("number")
        .describe()
        .T[["min", "50%", "mean", "max"]]
        .round(3)
    }


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Profile the MetroPT-3 dataset"
    )

    parser.add_argument("csv", type=Path)

    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    print("===== METROPT-3 PROFILE =====")

    for key, value in profile(pd.read_csv(args.csv)).items():

        if key == "summary":
            print("\nsummary:\n" + value.to_string())
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
