import streamlit as st
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go  # เพิ่ม Plotly สำหรับทำ Gauge Chart

# ===== 1. การตั้งค่าหน้าเว็บ =====
st.set_page_config(
    page_title="Basketball xFG Predictor",
    page_icon="🏀",
    layout="centered"
)

# ===== 2. ฟังก์ชันโหลดโมเดล (แก้ Path ให้ยืดหยุ่น) =====
@st.cache_resource
def load_model():
    path_prefix = "model_artifacts/" if os.path.exists("model_artifacts/xfg_pipeline.pkl") else ""
    pipeline = joblib.load(f"{path_prefix}xfg_pipeline.pkl")
    with open(f"{path_prefix}model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata

try:
    pipeline, metadata = load_model()
except Exception as e:
    st.error(f"❌ ไม่พบไฟล์โมเดล! Error: {e}")
    st.stop()

# ===== 3. ส่วนแสดงผล UI =====
st.title("🏀 Basketball Shot Predictor (xFG)")
st.markdown("ระบบคำนวณโอกาสการยิงประตูบาสเกตบอล (Expected Field Goal)")

with st.sidebar:
    st.header("📊 ข้อมูลโมเดล")
    st.write(f"**Model Type:** {metadata.get('model_type')}")
    st.write(f"**Accuracy:** {metadata.get('accuracy', 0)*100:.2f}%")
    st.divider()
    st.info("โมเดลนี้วิเคราะห์จากการยิงกว่า 36,000 ครั้งในฐานข้อมูล")

# ===== 4. ฟอร์มรับข้อมูล (Input) =====
with st.form("shot_form"):
    st.subheader("📝 กรอกข้อมูลการยิง")
    
    col1, col2 = st.columns(2)
    
    with col1:
        shot_dist = st.number_input("ระยะห่างจากห่วง (SHOT_DIST)", value=15.0, help="หน่วยเป็นฟุต")
        close_def_dist = st.number_input("ระยะห่างจากตัวประกบ (CLOSE_DEF_DIST)", value=4.0, help="หน่วยเป็นฟุต")
        shot_clock = st.number_input("เวลาที่เหลือ (SHOT_CLOCK)", 0.0, 24.0, 12.0)
        dribbles = st.number_input("จำนวนการเลี้ยงบอล (DRIBBLES)", 0, 50, 0)
        touch_time = st.number_input("เวลาที่ถือบอล (TOUCH_TIME)", 0.0, 24.0, 2.0)

    with col2:
        shot_diff = st.slider("ระดับความยาก (Shot Difficulty)", 0.0, 1.0, 0.5)
        open_idx = st.slider("ดัชนีการว่าง (Open Shot Index)", 0.0, 1.0, 0.5)
        def_press = st.slider("แรงกดดันฝ่ายรับ (Defensive Pressure)", 0.0, 1.0, 0.3)
        fatigue = st.slider("ระดับความเหนื่อย (Fatigue Index)", 0.0, 1.0, 0.2)

    submit = st.form_submit_button("คำนวณโอกาสการยิง")

# ===== 5. ส่วนการทำนายและการแสดงผลใหม่ =====
if submit:
    # เตรียมข้อมูล
    features = np.array([[
        shot_dist, close_def_dist, shot_clock, dribbles, touch_time,
        shot_diff, open_idx, def_press, fatigue
    ]])
    
    # คำนวณความน่าจะเป็น
    probabilities = pipeline.predict_proba(features)[0]
    prob_made_percent = probabilities[1] * 100  # แปลงเป็นเปอร์เซ็นต์

    st.divider()
    
    # --- เริ่มส่วนการแสดงผลที่แก้ไข ---
    st.subheader("📊 ความน่าจะเป็นที่จะยิงลง (Expected FG%)")
    
    # สร้าง Gauge Chart ด้วย Plotly
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob_made_percent,
        domain = {'x': [0, 1], 'y': [0, 1]},
        number = {'suffix': "%", 'font': {'size': 60}},
        title = {'text': "Opportunity", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#1f77b4"}, # สีฟ้าสด
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#ffcccc'}, # สีแดงอ่อน (โอกาสน้อย)
                {'range': [30, 70], 'color': '#fff3cd'}, # สีเหลืองอ่อน (ปานกลาง)
                {'range': [70, 100], 'color': '#d4edda'} # สีเขียวอ่อน (โอกาสสูง)
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': prob_made_percent
            }
        }
    ))

    # ปรับแต่ง Layout ของกราฟ
    fig.update_layout(
        paper_bgcolor = "rgba(0,0,0,0)", # พื้นหลังโปร่งใส
        font = {'color': "darkblue", 'family': "Arial"},
        height = 400,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    # แสดงกราฟใน Streamlit
    st.plotly_chart(fig, use_container_width=True)
    # --- จบส่วนการแสดงผลที่แก้ไข ---