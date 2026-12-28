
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

CREATE TABLE IF NOT EXISTS equipment (
    equipment_id TEXT PRIMARY KEY NOT NULL,
    equipment_type TEXT NOT NULL
        CHECK (equipment_type IN ('compressor')),
    source TEXT NOT NULL
);


-- One row per minute that has data. Missing minutes are not filled.
CREATE TABLE IF NOT EXISTS compressor_minutes (
    equipment_id TEXT NOT NULL,
    minute TEXT NOT NULL,

    sample_count INTEGER NOT NULL CHECK (sample_count > 0),

    tp2_mean REAL NOT NULL,
    tp3_mean REAL NOT NULL,
    tp3_min REAL NOT NULL,
    reservoirs_mean REAL NOT NULL,
    dv_pressure_mean REAL NOT NULL,

    motor_current_mean REAL NOT NULL,

    oil_temp_mean REAL NOT NULL,
    oil_temp_max REAL NOT NULL,

    load_ratio REAL NOT NULL
        CHECK (load_ratio BETWEEN 0 AND 1),

    lps_active INTEGER NOT NULL
        CHECK (lps_active IN (0, 1)),

    PRIMARY KEY (equipment_id, minute),

    FOREIGN KEY (equipment_id)
        REFERENCES equipment(equipment_id)
);
