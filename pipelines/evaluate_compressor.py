"""Select compressor detectors on March-April, then test on May-August.

    python -m pipelines.evaluate_compressor --split dev
    python -m pipelines.evaluate_compressor --split test

Selection rule, fixed before the test period was scored:
among settings that detect F1 within two hours, keep the one with
the fewest unreported alerts; ties go to the lower threshold, then
to the shorter window.
"""

import argparse

import pandas as pd

from database.connection import get_connection

from pipelines.inspect_compressor import FAILURE_WINDOWS
from pipelines.load_compressor import EQUIPMENT_ID

from services.compressor_detection import (
    build_alerts,
    fit_forest,
    forest_scores,
    rolling_features,
    score_alerts
)


TRAIN_END = pd.Timestamp("2020-03-01")

DEV_END = pd.Timestamp("2020-05-01")

MAX_DELAY_MINUTES = 120

WINDOWS = [60, 120, 180]

THRESHOLDS = {
    "load_threshold": [
        0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95
    ],
    "isolation_forest": [
        0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80
    ]
}

SPLIT_FAILURES = {
    "dev": ["F1"],
    "test": ["F2", "F3", "F4"]
}


def load_minutes() -> pd.DataFrame:

    conn = get_connection()

    try:

        data = pd.read_sql_query(
            "SELECT * FROM compressor_minutes "
            "WHERE equipment_id = ? ORDER BY minute",
            conn,
            params=(EQUIPMENT_ID,)
        )

    finally:
        conn.close()

    if data.empty:
        raise RuntimeError("Run pipelines.load_compressor first")

    data["minute"] = pd.to_datetime(data["minute"])

    return data


def compute_scores(
    minutes: pd.DataFrame,
    method: str,
    window: int
) -> pd.Series:

    features = rolling_features(minutes, window)

    if method == "load_threshold":
        return features["load_ratio"]

    model = fit_forest(features[features.index < TRAIN_END])

    return forest_scores(model, features)


def in_split(times, split: str):

    if split == "dev":
        return (times >= TRAIN_END) & (times < DEV_END)

    return times >= DEV_END


def evaluate(minutes, scores, threshold, split) -> dict:

    return score_alerts(
        build_alerts(
            scores[in_split(scores.index, split)],
            threshold
        ),
        {
            name: FAILURE_WINDOWS[name]
            for name in SPLIT_FAILURES[split]
        },
        int(in_split(minutes["minute"], split).sum())
    )


def select(minutes: pd.DataFrame, method: str) -> dict:

    # Test data is removed before anything is computed.
    minutes = minutes[minutes["minute"] < DEV_END]

    candidates = []

    for window in WINDOWS:

        scores = compute_scores(minutes, method, window)

        for threshold in THRESHOLDS[method]:

            result = evaluate(minutes, scores, threshold, "dev")

            delay = result["events"]["F1"]["delay_minutes"]

            if delay is None or delay > MAX_DELAY_MINUTES:
                continue

            candidates.append((
                result["unreported_alerts"],
                threshold,
                window
            ))

    if not candidates:
        raise RuntimeError(f"No valid setting for {method}")

    _, threshold, window = min(candidates)

    return {"window_minutes": window, "threshold": threshold}


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Evaluate compressor detectors"
    )

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev"
    )

    args = parser.parse_args()

    minutes = load_minutes()

    for method in THRESHOLDS:

        config = select(minutes, method)

        result = evaluate(
            minutes,
            compute_scores(
                minutes, method, config["window_minutes"]
            ),
            config["threshold"],
            args.split
        )

        print(f"\n===== {method} | {args.split} =====")
        print("Selected on dev:", config)

        for name, event in result["events"].items():
            print(name, event)

        print("Alerts:", result["alerts"])
        print("Unreported alerts:", result["unreported_alerts"])
        print("Per observed week:", result["unreported_per_week"])
        print("Unreported hours:", result["unreported_hours"])
        print(result["unreported_detail"].to_string(index=False))


if __name__ == "__main__":
    main()
