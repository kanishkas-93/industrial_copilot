import pandas as pd
import sqlite3
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Connect to database
conn = sqlite3.connect("industrial_copilot.db")
df = pd.read_sql_query("SELECT temperature, current, vibration, actual_condition FROM sensor_data", conn)
conn.close()

# Prepare features and target
X = df[["temperature", "current", "vibration"]]
y = df["actual_condition"]

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train Random Forest Classifier
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print(f"Model trained successfully! Test accuracy: {accuracy * 100:.2f}%")

# Save model and encoder
os.makedirs("data", exist_ok=True)
with open("data/fault_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("data/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Saved model and label encoder to data/ directory.")
