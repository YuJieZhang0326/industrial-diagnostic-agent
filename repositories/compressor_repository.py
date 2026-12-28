from contextlib import closing

import pandas as pd

from repositories.battery_repository import get_connection


TIME_FORMAT = "%Y-%m-%dT%H:%M"


def list_equipment_records() -> list[dict]:

    battery_sql = """
        SELECT battery_id AS equipment_id,
               COUNT(*) AS total_cycles
        FROM battery_cycles
        GROUP BY battery_id
        ORDER BY battery_id
    """

    compressor_sql = """
        SELECT e.equipment_id,
               e.equipment_type,
               MIN(m.minute) AS data_start,
               MAX(m.minute) AS data_end
        FROM equipment e
        JOIN compressor_minutes m USING (equipment_id)
        GROUP BY e.equipment_id
        ORDER BY e.equipment_id
    """

    with closing(get_connection()) as conn:

        batteries = [
            {"equipment_type": "battery", **dict(row)}
            for row in conn.execute(battery_sql)
        ]

        compressors = [
            dict(row)
            for row in conn.execute(compressor_sql)
        ]

    return batteries + compressors


def get_compressor_period(equipment_id: str):
    """Return the first and last minute, or None if unknown."""

    sql = """
        SELECT MIN(minute) AS data_start,
               MAX(minute) AS data_end
        FROM compressor_minutes
        WHERE equipment_id = ?
    """

    with closing(get_connection()) as conn:
        row = conn.execute(sql, (equipment_id,)).fetchone()

    return dict(row) if row["data_start"] else None


def get_compressor_minutes(
    equipment_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp
) -> pd.DataFrame:
    """Return minutes with start <= minute < end."""

    sql = """
        SELECT *
        FROM compressor_minutes
        WHERE equipment_id = ?
          AND minute >= ?
          AND minute < ?
        ORDER BY minute
    """

    with closing(get_connection()) as conn:

        data = pd.read_sql_query(
            sql,
            conn,
            params=(
                equipment_id,
                start.strftime(TIME_FORMAT),
                end.strftime(TIME_FORMAT)
            )
        )

    data["minute"] = pd.to_datetime(data["minute"])

    return data
