"""
Seeds a local SQLite database with realistic building-operations data:
assets (AHUs, chillers, pumps) and their alarm history.

Run this once to create/refresh data/agenticos.db:

    python data/seed_db.py
"""

import sqlite3
import os
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "agenticos.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    install_date TEXT NOT NULL,
    last_maintenance TEXT NOT NULL,
    location TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alarms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL,
    alarm_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    triggered_at TEXT NOT NULL,
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);

CREATE TABLE IF NOT EXISTS documentation (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT UNIQUE,
    sop_title TEXT,
    steps TEXT
);

CREATE TABLE IF NOT EXISTS energy (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT,
    consumption_kwh REAL,
    vs_7day_avg_pct REAL,
    peak_demand_kw REAL,
    trend TEXT,
    recorded_at TEXT
);
"""

ASSETS = [
    ("AHU-01", "Air Handling Unit", "2019-03-15", "2026-04-10", "Building A, Rooftop"),
    ("AHU-02", "Air Handling Unit", "2020-07-22", "2026-05-02", "Building A, Rooftop"),
    ("CH-01", "Centrifugal Chiller", "2017-11-01", "2026-02-18", "Building A, Basement Plant Room"),
    ("PMP-04", "Circulation Pump", "2021-01-10", "2026-06-01", "Building B, Mechanical Room"),
]

def _days_ago(n: int) -> str:
    return (datetime.now() - timedelta(days=n)).strftime("%Y-%m-%d %H:%M")

ALARMS = [
    ("AHU-01", "High Supply Air Temp", "Critical", _days_ago(0)),
    ("AHU-01", "Filter Differential Pressure High", "Warning", _days_ago(2)),
    ("AHU-01", "Fan Belt Slip Detected", "Warning", _days_ago(14)),
    ("AHU-02", "Low Supply Air Temp", "Warning", _days_ago(5)),
    ("CH-01", "Condenser Water Flow Low", "Critical", _days_ago(1)),
    ("CH-01", "Refrigerant Pressure High", "Warning", _days_ago(9)),
    ("PMP-04", "Vibration Threshold Exceeded", "Warning", _days_ago(3)),
]

DOCUMENTATION = [
    (
        "High Supply Air Temperature",
        "High Supply Air Temperature Troubleshooting Guide",
        """1. Check chilled water valve position
           2. Inspect cooling coil for fouling
           3. Verify supply air sensor calibration"""
    ),
    (
        "Filter Differential Pressure High",
        "Filter Replacement Procedure",
        """1. Shut down AHU
           2. Remove old filters
           3. Install new filters
           4. Reset alarm"""
    ),
    (
        "Low Supply Air Temp",
        "Low Supply Air Temperature Troubleshooting Guide",
        """1. Check for stuck-open chilled water valve
           2. Verify economizer/damper position
           3. Recalibrate supply air sensor"""
    ),
    (
        "Condenser Water Flow Low",
        "Condenser Water Flow Restoration Procedure",
        """1. Check condenser water pump status
           2. Inspect strainer for blockage
           3. Verify isolation valves are fully open"""
    ),
    (
        "Refrigerant Pressure High",
        "High Refrigerant Pressure Troubleshooting Guide",
        """1. Check condenser fan operation
           2. Inspect for non-condensable gases in system
           3. Verify refrigerant charge against nameplate spec"""
    ),
    (
        "Vibration Threshold Exceeded",
        "Pump Vibration Investigation Procedure",
        """1. Check for cavitation (suction pressure/NPSH)
           2. Inspect coupling alignment and mounting bolts
           3. Check bearing condition and lubrication"""
    ),
]

ENERGY = [
    ("AHU-01", 312, 24, 45, "Increasing", "2026-07-09"),
    ("AHU-02", 201, -5, 31, "Stable", "2026-07-09"),
    ("CH-01", 890, 12, 210, "Increasing", "2026-07-09"),
    ("PMP-04", 48, 3, 9, "Stable", "2026-07-09"),
]

def seed():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA)

    cur.execute("DELETE FROM assets")

    cur.executemany(
        "INSERT INTO assets (asset_id, type, install_date, last_maintenance, location) VALUES (?, ?, ?, ?, ?)",
        ASSETS,
    )

    cur.execute("DELETE FROM alarms")

    cur.executemany(
        "INSERT INTO alarms (asset_id, alarm_type, severity, triggered_at) VALUES (?, ?, ?, ?)",
        ALARMS,
    )

    cur.execute("DELETE FROM documentation")

    cur.executemany(
        """
        INSERT INTO documentation (topic,sop_title,steps) VALUES(?,?,?)
        """,
        DOCUMENTATION,
    )

    cur.execute("DELETE FROM energy")

    cur.executemany(
        """INSERT INTO energy(asset_id,consumption_kwh,vs_7day_avg_pct,
        peak_demand_kw,trend,recorded_at) VALUES (?,?,?,?,?,?)""",
        ENERGY,
    )

    conn.commit()
    conn.close()
    print(
    f"Seeded {len(ASSETS)} assets, "
    f"{len(ALARMS)} alarms, "
    f"{len(DOCUMENTATION)} documentation records and "
    f"{len(ENERGY)} energy records into {DB_PATH}"
    )


if __name__ == "__main__":
    seed()
