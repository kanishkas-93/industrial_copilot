import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime
import copilot

# -------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# -------------------------------------------------
st.set_page_config(
    page_title="Industrial AI Copilot",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom modern CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Space+Mono:wght@400;700&display=swap');
    
    /* Font style overrides */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Custom container for dashboard metrics */
    .metric-card {
        background-color: #1e2430;
        border: 1px solid #2e384d;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease-in-out, border-color 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #4a63e6;
    }
    
    .metric-title {
        color: #8f9cae;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .status-ok { background-color: rgba(40, 167, 69, 0.2); color: #28a745; border: 1px solid #28a745; }
    .status-alert { background-color: rgba(220, 53, 69, 0.2); color: #dc3545; border: 1px solid #dc3545; }
    .status-warn { background-color: rgba(255, 193, 7, 0.2); color: #ffc107; border: 1px solid #ffc107; }
    
</style>
""", unsafe_allow_html=True)

# Helper to check Ollama status
def check_ollama_status():
    try:
        r = requests.get("http://localhost:11434/", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_suggestion" not in st.session_state:
    st.session_state.selected_suggestion = None

# -------------------------------------------------
# 2. SIDEBAR CONFIGURATION
# -------------------------------------------------
st.sidebar.image("https://img.icons8.com/nolan/128/factory.png", width=70)
st.sidebar.title("Edge AI Copilot")
st.sidebar.write("⚙️ *Plant Decision Support Engine*")
st.sidebar.markdown("---")

# Machine selection
machine_map = {
    "M001": "Motor 1 (M001)",
    "M002": "Pump 1 (M002)",
    "M003": "Conveyor 1 (M003)"
}
selected_machine_id = st.sidebar.selectbox(
    "Select Plant Machine",
    options=list(machine_map.keys()),
    format_func=lambda x: machine_map[x]
)

# Ollama model configuration
st.sidebar.subheader("Ollama Configuration")
ollama_online = check_ollama_status()
if ollama_online:
    st.sidebar.markdown('<span class="status-badge status-ok">● Ollama Online</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-badge status-warn">▲ Ollama Offline (using Fallback Engine)</span>', unsafe_allow_html=True)

ollama_model = st.sidebar.text_input("Local Model Name", value="llama3.2")

st.sidebar.markdown("---")
st.sidebar.subheader("Quick Suggestions")
suggestions = [
    f"Why is {machine_map[selected_machine_id]} abnormal?",
    f"What is the status of {machine_map[selected_machine_id]}?",
    f"What is the maintenance history of {machine_map[selected_machine_id]}?",
    f"Show active alarms and actions for {machine_map[selected_machine_id]}."
]

for s in suggestions:
    if st.sidebar.button(s, key=s):
        st.session_state.selected_suggestion = s

# Clear Chat button
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.chat_history = []
    st.session_state.selected_suggestion = None
    st.rerun()

# -------------------------------------------------
# 3. MAIN DASHBOARD CONTENT
# -------------------------------------------------
st.title("🏭 Edge AI Industrial Copilot Dashboard")
st.write(f"Real-time operational overview and decision support for **{machine_map[selected_machine_id]}**")

# Get telemetry data
latest_telemetry = copilot.get_latest_sensor(selected_machine_id)
history_df = copilot.get_sensor_history(selected_machine_id, limit=50)

if not latest_telemetry.empty:
    row = latest_telemetry.iloc[0]
    temp = row["temperature"]
    curr = row["current"]
    vib = row["vibration"]
    condition = row["actual_condition"]
    
    # ML Prediction
    predicted_class, confidence = copilot.predict_fault(temp, curr, vib)
    
    # 3.1 METRICS GRID
    col1, col2, col3, col4 = st.columns(4)
    
    # Temperature card
    with col1:
        status_cls = "status-ok" if temp <= 90 else "status-alert"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🌡️ Motor Temperature</div>
            <div class="metric-value">{temp:.1f} °C</div>
            <span class="status-badge {status_cls}">Limit: 90°C</span>
        </div>
        """, unsafe_allow_html=True)
        
    # Current card
    with col2:
        status_cls = "status-ok" if curr <= 5.0 else "status-alert"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">⚡ Line Current</div>
            <div class="metric-value">{curr:.2f} A</div>
            <span class="status-badge {status_cls}">Rated: 5.0 A</span>
        </div>
        """, unsafe_allow_html=True)
        
    # Vibration card
    with col3:
        status_cls = "status-ok" if vib <= 4.0 else "status-alert"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">📳 Vibration Speed</div>
            <div class="metric-value">{vib:.2f} mm/s</div>
            <span class="status-badge {status_cls}">Limit: 4.0 mm/s</span>
        </div>
        """, unsafe_allow_html=True)
        
    # ML Diagnosis card
    with col4:
        status_cls = "status-ok" if predicted_class == "Normal" else "status-alert"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🧠 Edge ML Diagnosis</div>
            <div class="metric-value" style="font-size: 1.1rem; line-height: 2.2rem; color: #ffc107;">{predicted_class}</div>
            <span class="status-badge {status_cls}">Confidence: {confidence*100:.0f}%</span>
        </div>
        """, unsafe_allow_html=True)

    # 3.2 TELEMETRY CHARTS
    st.markdown("### 📈 Real-Time Telemetry Trends")
    if not history_df.empty:
        chart_col1, chart_col2, chart_col3 = st.columns(3)
        with chart_col1:
            st.write("**Temperature Trend (°C)**")
            st.line_chart(history_df.set_index("timestamp")["temperature"], color="#ff4b4b")
        with chart_col2:
            st.write("**Current Trend (A)**")
            st.line_chart(history_df.set_index("timestamp")["current"], color="#4b86ff")
        with chart_col3:
            st.write("**Vibration Trend (mm/s)**")
            st.line_chart(history_df.set_index("timestamp")["vibration"], color="#ffc107")

# 3.3 DATABASE HISTORIES & REFERENCES
st.markdown("### 📁 Plant Databases & Operational Manuals")
tab1, tab2, tab3 = st.tabs(["🔴 Historical Alarm Logs", "🔧 Maintenance Logs", "📖 Technical Manual (RAG Knowledge)"])

with tab1:
    alarms_df = copilot.get_alarms(selected_machine_id)
    if not alarms_df.empty:
        st.dataframe(alarms_df, use_container_width=True, hide_index=True)
    else:
        st.info("No historical alarms recorded for this machine.")

with tab2:
    maint_df = copilot.get_maintenance(selected_machine_id)
    if not maint_df.empty:
        st.dataframe(maint_df, use_container_width=True, hide_index=True)
    else:
        st.info("No maintenance entries recorded for this machine.")

with tab3:
    st.write("**Indexed Reference Manual (TF-IDF Retrieval Chunks):**")
    chunks, _, _ = copilot.load_and_index_manual()
    if chunks:
        for idx, chunk in enumerate(chunks):
            with st.expander(f"Section {idx+1}: {chunk.splitlines()[0] if chunk.splitlines() else 'Doc Chunk'}"):
                st.code(chunk, language="text")
    else:
        st.warning("Technical manual documentation not found or empty.")

st.markdown("---")

# -------------------------------------------------
# 4. CHAT INTERFACE SECTION
# -------------------------------------------------
st.markdown("### 💬 Copilot Assistant")
st.write("Ask the Copilot questions about current metrics, fault diagnostics, manuals, or previous repair operations.")

# Render chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Check if a suggestion was clicked, or a new question was submitted
chat_input = st.chat_input("Ask a question (e.g., 'Why did Motor 1 stop?')")
user_query = None

if st.session_state.selected_suggestion:
    user_query = st.session_state.selected_suggestion
    st.session_state.selected_suggestion = None  # Reset suggestion state
elif chat_input:
    user_query = chat_input

if user_query:
    # Render user message
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Call Copilot reasoning
    with st.spinner("Analyzing plant databases, ML states, and knowledge base..."):
        ai_response = copilot.ask_copilot(selected_machine_id, user_query, ollama_model=ollama_model)
        
    # Render AI response
    with st.chat_message("assistant"):
        st.markdown(ai_response)
    st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
    
    # Force refresh to keep the visual flow smooth
    st.rerun()
