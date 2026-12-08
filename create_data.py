import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Make sure output directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("knowledge", exist_ok=True)

np.random.seed(42)

# -------------------------------------------------
# 1. MACHINE INFORMATION
# -------------------------------------------------

machines = pd.DataFrame({
    "machine_id": ["M001", "M002", "M003"],
    "machine_name": ["Motor 1", "Pump 1", "Conveyor 1"],
    "machine_type": ["Motor", "Pump", "Conveyor"]
})

machines.to_csv("data/machine_specs.csv", index=False)


# -------------------------------------------------
# 2. SENSOR DATA
# -------------------------------------------------

rows = []
start_time = datetime(2026, 8, 1, 8, 0, 0)

for machine in ["M001", "M002", "M003"]:
    for i in range(1000):
        timestamp = start_time + timedelta(minutes=i)

        # Normal values
        temperature = np.random.normal(70, 4)
        current = np.random.normal(4.0, 0.4)
        vibration = np.random.normal(2.0, 0.3)
        fault = "Normal"

        # Create abnormal periods for Motor 1 (Cooling Failure)
        if machine == "M001" and 700 <= i <= 720:
            temperature = np.random.normal(105, 3)
            current = np.random.normal(8.5, 0.5)
            vibration = np.random.normal(6, 0.5)
            fault = "Cooling System Failure"

        # Create bearing problem for Pump 1 (M002)
        if machine == "M002" and 500 <= i <= 520:
            temperature = np.random.normal(80, 3)
            current = np.random.normal(4.5, 0.3)
            vibration = np.random.normal(8, 0.5)
            fault = "Bearing Failure"

        rows.append([
            timestamp,
            machine,
            round(temperature, 2),
            round(current, 2),
            round(vibration, 2),
            fault
        ])

sensor_data = pd.DataFrame(
    rows,
    columns=[
        "timestamp",
        "machine_id",
        "temperature",
        "current",
        "vibration",
        "actual_condition"
    ]
)

sensor_data.to_csv("data/sensor_data.csv", index=False)


# -------------------------------------------------
# 3. ALARM DATA
# -------------------------------------------------

alarms = pd.DataFrame({
    "alarm_id": ["A001", "A002", "A003"],
    "machine_id": ["M001", "M002", "M001"],
    "alarm": [
        "High Temperature",
        "High Vibration",
        "Motor Overload"
    ],
    "severity": [
        "HIGH",
        "MEDIUM",
        "HIGH"
    ],
    "cause": [
        "Cooling System Failure",
        "Bearing Failure",
        "Excessive Load"
    ],
    "solution": [
        "Inspect cooling fan and ventilation",
        "Inspect motor bearing",
        "Check motor load and current"
    ],
    "date": [
        "2026-08-01 19:40",
        "2026-08-02 16:20",
        "2026-08-03 11:30"
    ]
})

alarms.to_csv("data/alarm_logs.csv", index=False)


# -------------------------------------------------
# 4. MAINTENANCE DATA
# -------------------------------------------------

maintenance = pd.DataFrame({
    "maintenance_id": ["MT001", "MT002", "MT003"],
    "machine_id": ["M001", "M002", "M001"],
    "date": [
        "2026-07-15",
        "2026-07-20",
        "2026-07-30"
    ],
    "problem": [
        "Motor overheating",
        "High vibration",
        "Cooling fan noise"
    ],
    "action_taken": [
        "Cooling fan replaced",
        "Bearing replaced",
        "Fan cleaned and lubricated"
    ],
    "technician_notes": [
        "Fan airflow was reduced",
        "Bearing showed wear",
        "Dust accumulation found"
    ]
})

maintenance.to_csv("data/maintenance_logs.csv", index=False)

print("Industrial data created successfully!")
