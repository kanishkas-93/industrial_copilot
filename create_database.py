import sqlite3
import pandas as pd
import os

DATABASE = "industrial_copilot.db"

# Connect to database (creates if doesn't exist)
connection = sqlite3.connect(DATABASE)

# Read CSV files
sensor_data = pd.read_csv("data/sensor_data.csv")
alarm_data = pd.read_csv("data/alarm_logs.csv")
maintenance_data = pd.read_csv("data/maintenance_logs.csv")
machine_data = pd.read_csv("data/machine_specs.csv")

# Store data in SQLite
sensor_data.to_sql(
    "sensor_data",
    connection,
    if_exists="replace",
    index=False
)

alarm_data.to_sql(
    "alarm_logs",
    connection,
    if_exists="replace",
    index=False
)

maintenance_data.to_sql(
    "maintenance_logs",
    connection,
    if_exists="replace",
    index=False
)

machine_data.to_sql(
    "machine_specs",
    connection,
    if_exists="replace",
    index=False
)

connection.close()
print("Database created successfully!")
