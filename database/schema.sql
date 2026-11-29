
CREATE TABLE IF NOT EXISTS batteries (
    battery_id TEXT PRIMARY KEY NOT NULL,
    source TEXT NOT NULL,
    initial_capacity REAL NOT NULL
        CHECK (initial_capacity > 0)
);


CREATE TABLE IF NOT EXISTS battery_cycles (
    battery_id TEXT NOT NULL,
    cycle INTEGER NOT NULL CHECK (cycle >= 1),

    ambient_temperature REAL NOT NULL,

    mean_voltage REAL NOT NULL,
    min_voltage REAL NOT NULL,
    max_voltage REAL NOT NULL,

    mean_current REAL NOT NULL,

    mean_temperature REAL NOT NULL,
    max_temperature REAL NOT NULL,

    discharge_time REAL NOT NULL
        CHECK (discharge_time > 0),

    capacity REAL NOT NULL
        CHECK (capacity > 0),

    soh REAL NOT NULL
        CHECK (soh BETWEEN 0 AND 100),

    PRIMARY KEY (battery_id, cycle),

    FOREIGN KEY (battery_id)
        REFERENCES batteries(battery_id),

    CHECK (
        min_voltage <= mean_voltage
        AND mean_voltage <= max_voltage
    ),

    CHECK (
        mean_temperature <= max_temperature
    )
);


CREATE INDEX IF NOT EXISTS idx_cycles_soh
ON battery_cycles(soh);

