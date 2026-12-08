import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATABASE = "industrial_copilot.db"
MODEL_PATH = "data/fault_model.pkl"
ENCODER_PATH = "data/label_encoder.pkl"
MANUAL_PATH = "knowledge/motor_manual.txt"

# -------------------------------------------------
# 1. DATABASE ACCESS LAYER
# -------------------------------------------------

def get_connection():
    return sqlite3.connect(DATABASE)

def get_latest_sensor(machine_id):
    conn = get_connection()
    query = """
    SELECT * FROM sensor_data
    WHERE machine_id = ?
    ORDER BY timestamp DESC
    LIMIT 1
    """
    result = pd.read_sql_query(query, conn, params=(machine_id,))
    conn.close()
    return result

def get_sensor_history(machine_id, limit=100):
    conn = get_connection()
    query = """
    SELECT * FROM sensor_data
    WHERE machine_id = ?
    ORDER BY timestamp DESC
    LIMIT ?
    """
    result = pd.read_sql_query(query, conn, params=(machine_id, limit))
    conn.close()
    # Reverse to keep chronological order in plots
    return result.iloc[::-1].reset_index(drop=True)

def get_alarms(machine_id):
    conn = get_connection()
    query = """
    SELECT * FROM alarm_logs
    WHERE machine_id = ?
    ORDER BY date DESC
    """
    result = pd.read_sql_query(query, conn, params=(machine_id,))
    conn.close()
    return result

def get_maintenance(machine_id):
    conn = get_connection()
    query = """
    SELECT * FROM maintenance_logs
    WHERE machine_id = ?
    ORDER BY date DESC
    """
    result = pd.read_sql_query(query, conn, params=(machine_id,))
    conn.close()
    return result

# -------------------------------------------------
# 2. ML INFERENCE LAYER
# -------------------------------------------------

# Cache models
_model = None
_encoder = None

def load_ml_model():
    global _model, _encoder
    if _model is not None:
        return _model, _encoder
    
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            _encoder = pickle.load(f)
        return _model, _encoder
    else:
        return None, None

def predict_fault(temperature, current, vibration):
    model, encoder = load_ml_model()
    if model is None or encoder is None:
        return "Unknown (Model files missing)", 0.0
    
    features = pd.DataFrame([[temperature, current, vibration]], columns=["temperature", "current", "vibration"])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    class_label = encoder.inverse_transform([prediction])[0]
    confidence = probabilities[prediction]
    
    return class_label, confidence

# -------------------------------------------------
# 3. TF-IDF RAG KNOWLEDGE RETRIEVAL
# -------------------------------------------------

# Cache manual content and vectorizer
_manual_chunks = []
_vectorizer = None
_tfidf_matrix = None

def load_and_index_manual():
    global _manual_chunks, _vectorizer, _tfidf_matrix
    if _manual_chunks:
        return _manual_chunks, _vectorizer, _tfidf_matrix
    
    if not os.path.exists(MANUAL_PATH):
        return [], None, None
    
    with open(MANUAL_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Split manual by double newlines to segment sections/paragraphs
    raw_chunks = content.split("\n\n")
    _manual_chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]
    
    if _manual_chunks:
        _vectorizer = TfidfVectorizer(stop_words='english')
        _tfidf_matrix = _vectorizer.fit_transform(_manual_chunks)
        
    return _manual_chunks, _vectorizer, _tfidf_matrix

def retrieve_manual_context(question, top_k=2):
    chunks, vectorizer, tfidf_matrix = load_and_index_manual()
    if not chunks or vectorizer is None:
        return "Machine manual is unavailable."
    
    query_vec = vectorizer.transform([question])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # Get top_k indices sorted by similarity score
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Only keep results that meet a minimum similarity threshold
    results = []
    for idx in top_indices:
        if similarities[idx] > 0.05:
            results.append(chunks[idx])
            
    if not results:
        # Fallback to general manual summary
        return chunks[0] if chunks else "No relevant information found in the machine manual."
    
    return "\n\n".join(results)

# -------------------------------------------------
# 4. LLM & REASONING LAYER
# -------------------------------------------------

def analyze_machine_rules(sensor_row):
    """Generates simple threshold-based alerts."""
    if sensor_row.empty:
        return ["No telemetry available."]
        
    row = sensor_row.iloc[0]
    temp = row["temperature"]
    curr = row["current"]
    vib = row["vibration"]
    
    alerts = []
    if temp > 90.0:
        alerts.append(f"Temperature is critical ({temp}°C, limit 90°C).")
    elif temp > 80.0:
        alerts.append(f"Temperature is warning high ({temp}°C, normal <90°C).")
        
    if curr > 5.0:
        alerts.append(f"Current is overload ({curr} A, rated 5 A).")
        
    if vib > 4.0:
        alerts.append(f"Vibration is high ({vib} mm/s, limit 4 mm/s).")
        
    return alerts

def generate_local_fallback_response(machine_id, question, latest_data, predicted_class, confidence, alerts, context, alarms, maintenance):
    """
    Structured fallback engine to generate an evidence-based answer in the exact desired 
    format if a local Ollama server is offline.
    """
    row = latest_data.iloc[0]
    temp = row["temperature"]
    curr = row["current"]
    vib = row["vibration"]
    
    # Build list of active alerts
    alert_str = "\n".join([f"- ⚠️ {a}" for a in alerts]) if alerts else "- All readings within normal operating limits."
    
    # Analyze query keywords to customize the fallback output slightly
    query_lower = question.lower()
    
    # Determine likely causes and actions
    if predicted_class == "Cooling System Failure" or "temperature" in query_lower or "cooling" in query_lower or "overheating" in query_lower:
        cause = "Cooling System Failure (Cooling Fan or Ventilation issue)"
        explanation = f"The motor temperature is elevated to {temp}°C (normal threshold < 90°C) with elevated current of {curr} A. The ML anomaly classifier predicts a '{predicted_class}' with {confidence*100:.1f}% confidence."
        inspections = [
            "Check cooling fan operation and power connection.",
            "Verify ventilation openings are free of dust or debris.",
            "Inspect physical motor housing for dust accumulation affecting heat dissipation.",
            "Check motor current to verify excessive load isn't causing thermal runaway."
        ]
    elif predicted_class == "Bearing Failure" or "vibration" in query_lower or "bearing" in query_lower:
        cause = "Bearing Failure (Mechanical Wear or Misalignment)"
        explanation = f"Vibration level is {vib} mm/s, which exceeds the safe threshold of 4 mm/s. The ML anomaly classifier predicts a '{predicted_class}' with {confidence*100:.1f}% confidence."
        inspections = [
            "Inspect mechanical bearings for physical wear or noise.",
            "Perform shaft alignment checks.",
            "Verify tightness of motor mounting and foundation bolts."
        ]
    else:
        cause = "Normal / Undetermined"
        explanation = f"Telemetry parameters (Temp: {temp}°C, Current: {curr} A, Vib: {vib} mm/s) are overall stable. ML classifier predicts normal operation."
        inspections = [
            "No urgent actions needed.",
            "Continue periodic monitoring."
        ]

    # Combine maintenance context
    maint_list = []
    for _, mr in maintenance.iterrows():
        maint_list.append(f"- {mr['date']}: {mr['problem']} -> {mr['action_taken']} ({mr['technician_notes']})")
    maint_str = "\n".join(maint_list) if maint_list else "- No recent maintenance actions found in history."
    
    # Combine alarms context
    alarm_list = []
    for _, ar in alarms.iterrows():
        alarm_list.append(f"- {ar['date']}: {ar['alarm']} (Severity: {ar['severity']}) - {ar['solution']}")
    alarm_str = "\n".join(alarm_list) if alarm_list else "- No historical alarms recorded."

    # Build structured response
    response = f"""### 🤖 Edge AI Copilot (Deterministic Fallback Engine)

> [!NOTE]
> The local Ollama server is offline. This response was compiled by the local Edge Reasoning Engine based on real-time data, ML model predictions, RAG manual lookup, and plant databases.

#### 1. Observed Conditions
* **Machine**: {machine_id}
* **Current Telemetry**:
  * Temperature: `{temp} °C` (Normal: 40°C - 90°C)
  * Current: `{curr} A` (Rated: 5 A)
  * Vibration: `{vib} mm/s` (Normal: < 4 mm/s)
* **Active Rule Alerts**:
{alert_str}

#### 2. ML Prediction & Diagnosis
* **Most Likely Cause**: `{cause}`
* **Confidence**: `{confidence*100:.1f}%`
* **Diagnostic Explanation**:
  {explanation}

#### 3. Maintenance & Alarm Context
* **Historical Alarms**:
{alarm_str}
* **Recent Maintenance Logs**:
{maint_str}

#### 4. Reference Manual Context (RAG)
```
{context}
```

#### 5. Recommended Actions
{chr(10).join([f"{i+1}. {act}" for i, act in enumerate(inspections)])}

> [!WARNING]
> **Safety Note**: This AI output is for decision support only. Final troubleshooting actions must be carried out by qualified technicians in accordance with plant safety guidelines.
"""
    return response

def ask_copilot(machine_id, question, ollama_model="llama3.2"):
    """
    Main entry point for Copilot queries.
    Assembles contextual parameters, determines the state, and queries Ollama or falls back.
    """
    # 1. Fetch latest telemetry
    latest_data = get_latest_sensor(machine_id)
    if latest_data.empty:
        return "Error: No machine data found in the SQLite database."
        
    row = latest_data.iloc[0]
    temp = row["temperature"]
    curr = row["current"]
    vib = row["vibration"]
    
    # 2. Get alarms and maintenance logs
    alarms = get_alarms(machine_id)
    maint = get_maintenance(machine_id)
    
    # 3. Get Rule-based warnings
    alerts = analyze_machine_rules(latest_data)
    
    # 4. Run ML fault prediction
    predicted_class, confidence = predict_fault(temp, curr, vib)
    
    # 5. Retrieve Manual Context (RAG)
    manual_context = retrieve_manual_context(question)
    
    # 6. Check if Ollama is available, otherwise run Fallback Engine
    ollama_url = "http://localhost:11434/api/chat"
    
    # Format database histories for prompt
    maint_summary = maint.to_string(index=False) if not maint.empty else "No recent maintenance history."
    alarm_summary = alarms.to_string(index=False) if not alarms.empty else "No alarms found."
    
    system_prompt = """You are an expert Edge AI Industrial Copilot. Your job is to assist plant operators in diagnosing machine faults and recommending maintenance actions.
You must analyze the provided context (current sensor telemetry, rule alerts, machine learning diagnostics, historical alarms, maintenance logs, and machine operating manual sections) to answer the operator's query.

You must format your response exactly as follows:
#### 1. Observed Conditions
* Present current telemetry values (temperature, current, vibration) and state whether they exceed normal ranges.
* Note any active rule-based alerts.

#### 2. Most Likely Cause & Diagnosis
* State the predicted cause and the Machine Learning model confidence percentage.
* Provide an explanation combining the sensor symptoms and the manual's listed failure modes.

#### 3. Evidence
* Summarize the matching facts from history, alarms, and manual that support this diagnosis.

#### 4. Recommended Actions
* List 3-4 specific maintenance steps from the operating manual for the operator to perform.

#### 5. Safety Note
* Provide a warning emphasizing that this is a decision-support system and qualified procedures must be followed.

Be professional, direct, and factual. Do not make up facts outside the provided data.
"""

    user_message = f"""Operator Question: "{question}"

Current Telemetry for {machine_id}:
- Temperature: {temp} °C
- Current: {curr} A
- Vibration: {vib} mm/s

Rule Alerts:
{', '.join(alerts) if alerts else 'None'}

ML Fault Classifier Prediction:
- Predicted fault: {predicted_class}
- Classifier Confidence: {confidence*100:.1f}%

Historical Alarm Logs:
{alarm_summary}

Recent Maintenance History:
{maint_summary}

Relevant Machine Manual Content (RAG):
{manual_context}
"""

    try:
        # Check if Ollama is responsive
        response = requests.post(
            ollama_url,
            json={
                "model": ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False
            },
            timeout=8.0
        )
        if response.status_code == 200:
            result_json = response.json()
            return result_json["message"]["content"]
        else:
            return generate_local_fallback_response(machine_id, question, latest_data, predicted_class, confidence, alerts, manual_context, alarms, maint)
    except Exception:
        # Fallback to local reasoning
        return generate_local_fallback_response(machine_id, question, latest_data, predicted_class, confidence, alerts, manual_context, alarms, maint)
