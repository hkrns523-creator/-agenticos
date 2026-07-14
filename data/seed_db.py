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


def seed():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA)

    cur.execute("DELETE FROM assets")
    cur.execute("DELETE FROM alarms")

    cur.executemany(
        "INSERT INTO assets (asset_id, type, install_date, last_maintenance, location) VALUES (?, ?, ?, ?, ?)",
        ASSETS,
    )
    cur.executemany(
        "INSERT INTO alarms (asset_id, alarm_type, severity, triggered_at) VALUES (?, ?, ?, ?)",
        ALARMS,
    )

    conn.commit()
    conn.close()
    print(f"Seeded {len(ASSETS)} assets and {len(ALARMS)} alarms into {DB_PATH}")


if __name__ == "__main__":
    seed()
