"""Compressor anomaly detection on minute-level data.

An alert means unusual behaviour. It is not a confirmed failure.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# Shorter gaps join two alerts into one.
MERGE_GAP = pd.Timedelta(hours=1)

# Hours with fewer observed minutes are not scored.
MIN_COVERAGE = 0.5

FOREST_FEATURES = [
    "load_ratio",
    "motor_current_mean",
    "oil_temp_mean",
    "dv_pressure_mean",
    "tp3_mean",
    "tp3_min"
]


def rolling_features(
    minutes: pd.DataFrame,
    window_minutes: int = 60
) -> pd.DataFrame:
    """Trailing means: only past data is used."""

    indexed = minutes.set_index("minute")[FOREST_FEATURES]

    rolling = indexed.rolling(
        f"{window_minutes}min",
        min_periods=int(window_minutes * MIN_COVERAGE)
    )

    result = rolling.mean()

    result["tp3_min"] = rolling["tp3_min"].min()

    return result.dropna()


def fit_forest(features: pd.DataFrame) -> IsolationForest:

    return IsolationForest(
        n_estimators=200,
        random_state=42,
        n_jobs=1
    ).fit(features[FOREST_FEATURES])


def forest_scores(
    model: IsolationForest,
    features: pd.DataFrame
) -> pd.Series:
    """Higher means more unusual. Not a probability."""

    return pd.Series(
        -model.score_samples(features[FOREST_FEATURES]),
        index=features.index
    )


def build_alerts(
    scores: pd.Series,
    threshold: float
) -> pd.DataFrame:
    """Group minutes at or above the threshold into alerts."""

    active = scores[scores >= threshold]

    if active.empty:

        return pd.DataFrame(
            columns=["start", "end", "peak_score"]
        )

    times = active.index.to_series()

    group = (times.diff() > MERGE_GAP).cumsum()

    return pd.DataFrame({
        "start": times.groupby(group).min(),
        "end": times.groupby(group).max(),
        "peak_score": active.groupby(group).max()
    }).reset_index(drop=True)


def score_alerts(
    alerts: pd.DataFrame,
    failures: dict,
    observed_minutes: int
) -> dict:
    """Compare alerts with failure reports. Evaluation only."""

    matched = np.zeros(len(alerts), dtype=bool)

    events = {}

    for name, (start, end) in failures.items():

        start, end = pd.Timestamp(start), pd.Timestamp(end)

        overlap = (
            (alerts["start"] <= end)
            & (alerts["end"] >= start)
        ).to_numpy(dtype=bool)

        matched |= overlap

        events[name] = {
            "detected": bool(overlap.any()),
            # Negative: the alert began before the reported start.
            "delay_minutes": (
                int(
                    (alerts.loc[overlap, "start"].min() - start)
                    .total_seconds() // 60
                )
                if overlap.any()
                else None
            )
        }

    unreported = alerts[~matched]

    weeks = observed_minutes / (7 * 24 * 60)

    return {
        "events": events,
        "alerts": len(alerts),
        "unreported_alerts": len(unreported),
        "unreported_per_week": round(len(unreported) / weeks, 2),
        "unreported_hours": round(
            (unreported["end"] - unreported["start"])
            .dt.total_seconds().sum() / 3600, 1
        ) if len(unreported) else 0.0,
        "unreported_detail": unreported
    }
