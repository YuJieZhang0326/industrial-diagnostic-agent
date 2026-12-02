import sqlite3
from pathlib import Path
from contextlib import closing


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_ROOT / "data" / "processed" / "battery.db"


def get_connection():
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    conn = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )
    conn.row_factory = sqlite3.Row

    return conn


def get_latest_battery_status(battery_id: str):
    sql = """
        SELECT
            battery_id,
            cycle,
            soh,
            capacity,
            mean_voltage,
            mean_current,
            mean_temperature,
            max_temperature
        FROM battery_cycles
        WHERE battery_id = ?
        ORDER BY cycle DESC
        LIMIT 1
    """

    with closing(get_connection()) as conn:
        row = conn.execute(
            sql, (battery_id,)
        ).fetchone()

    if row is None:
        return None

    return dict(row)

def get_battery_history(
    battery_id: str,
    limit: int = 20
) -> list[dict]:

    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError(
            "limit must be an integer between 1 and 200"
        )

    sql = """
        SELECT
            battery_id,
            cycle,
            soh,
            capacity,
            mean_voltage,
            mean_current,
            mean_temperature,
            max_temperature
        FROM battery_cycles
        WHERE battery_id = ?
        ORDER BY cycle DESC
        LIMIT ?
    """

    with closing(get_connection()) as conn:
        rows = conn.execute(
            sql,
            (battery_id, limit)
        ).fetchall()

    return [dict(row) for row in reversed(rows)]

def get_battery_ranking() -> list[dict]:

    sql = """
        WITH ranked_cycles AS (
            SELECT
                battery_id,
                cycle,
                soh,
                capacity,
                mean_temperature,
                ROW_NUMBER() OVER (
                    PARTITION BY battery_id
                    ORDER BY cycle DESC
                ) AS row_num
            FROM battery_cycles
        )
        SELECT
            battery_id,
            cycle,
            ROUND(soh, 2) AS soh,
            ROUND(capacity, 4) AS capacity,
            ROUND(mean_temperature, 2) AS temperature,
            CASE
                WHEN soh >= 80 THEN 'low'
                WHEN soh >= 70 THEN 'medium'
                WHEN soh >= 60 THEN 'high'
                ELSE 'critical'
            END AS risk_level
        FROM ranked_cycles
        WHERE row_num = 1
        ORDER BY ranked_cycles.soh ASC
    """

    with closing(get_connection()) as conn:
        rows = conn.execute(sql).fetchall()

    return [dict(row) for row in rows]
def get_battery_statistics(battery_id: str) -> dict | None:

    sql = """
        SELECT
            battery_id,
            COUNT(*) AS total_cycles,
            ROUND(AVG(soh), 2) AS avg_soh,
            ROUND(MIN(soh), 2) AS min_soh,
            ROUND(MAX(soh), 2) AS max_soh,
            ROUND(AVG(capacity), 4) AS avg_capacity,
            ROUND(AVG(mean_temperature), 2) AS avg_temperature,
            ROUND(MAX(max_temperature), 2) AS peak_temperature,
            SUM(
                CASE
                    WHEN soh < 80 THEN 1
                    ELSE 0
                END
            ) AS low_soh_cycles,
            ROUND(
                100.0 * SUM(
                    CASE
                        WHEN soh < 80 THEN 1
                        ELSE 0
                    END
                ) / COUNT(*),
                2
            ) AS low_soh_ratio
        FROM battery_cycles
        WHERE battery_id = ?
        GROUP BY battery_id
    """

    with closing(get_connection()) as conn:
        row = conn.execute(sql, (battery_id,)).fetchone()

    return dict(row) if row is not None else None
def detect_soh_anomalies(
    battery_id: str,
    threshold: float = 3.0
) -> list[dict]:

    if not 0 < threshold <= 100:
        raise ValueError(
            "threshold must be between 0 and 100"
        )

    sql = """
        WITH cycle_changes AS (
            SELECT
                battery_id,
                cycle,
                soh,
                LAG(soh) OVER (
                    PARTITION BY battery_id
                    ORDER BY cycle
                ) AS previous_soh
            FROM battery_cycles
            WHERE battery_id = ?
        )
        SELECT
            battery_id,
            cycle,
            ROUND(previous_soh, 2) AS previous_soh,
            ROUND(soh, 2) AS current_soh,
            ROUND(soh - previous_soh, 2) AS soh_change,
            CASE
                WHEN soh > previous_soh
                    THEN 'sudden_increase'
                ELSE 'sudden_decrease'
            END AS anomaly_type
        FROM cycle_changes
        WHERE previous_soh IS NOT NULL
            AND ABS(soh - previous_soh) >= ?
        ORDER BY ABS(soh - previous_soh) DESC
    """

    with closing(get_connection()) as conn:
        rows = conn.execute(
            sql,
            (battery_id, threshold)
        ).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    import json

    result = get_latest_battery_status("B0006")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

def get_latest_model_record(battery_id: str) -> dict | None:
    """Retrieve the latest complete record for model inference."""

    import sqlite3
    from contextlib import closing

    with closing(get_connection()) as conn:

        conn.row_factory = sqlite3.Row

        row = conn.execute(
            """
            SELECT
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
                soh
            FROM battery_cycles
            WHERE battery_id = ?
            ORDER BY cycle DESC
            LIMIT 1
            """,
            (battery_id,)
        ).fetchone()

        if row is None:
            return None

        return dict(row)
