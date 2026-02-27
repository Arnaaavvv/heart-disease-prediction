import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

st.markdown("""
    <style>
    .stButton>button {
        width:100%;
        background-color:#e74c3c;
        color:white;
        font-weight:bold;
        padding:0.5rem;
        border-radius:10px;
    }
    
    .prediction-box {
        padding:1.5rem;
        border-radius:10px;
        text-align:center;
        font-size:1.3rem;
        font-weight:bold;
    }
    
    .disease { background-color : #ffebee; color: #c62828;}
    .healthy { background-color : #e8f5e9; color: #2e7d32;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def loadModel():
    try:
        model = joblib.load("heart_model.pkl")
        return model
    except FileNotFoundError:
        st.error("Model file not found. Please run the notebook to generate model files.")
        return None

model = loadModel()

st.title("Heart Disease Prediction")
st.markdown("Fill the clinical details and instantly predict the heart disease risk")
st.markdown("----")

if model is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal Information")
        age = st.slider("Age", 20, 100, 50)
        sex = st.selectbox("Sex", ["M", "F"],
                           format_func=lambda x: "Male" if x == "M" else "Female")

        st.subheader("Heart Metrics")
        chest_pain_type = st.selectbox(
            "Chest Pain Type", ["ATA", "NAP", "ASY", "TA"],
            format_func=lambda x: {
                "ATA": "Atypical Angina",
                "NAP": "Non-anginal Pain",
                "ASY": "Asymptomatic",
                "TA":  "Typical Angina"
            }[x]
        )
        resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
        cholesterol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
        resting_ecg = st.selectbox(
            "Resting ECG", ["Normal", "ST", "LVH"],
            format_func=lambda x: {
                "Normal": "Normal",
                "ST":     "ST-T Wave Abnormality",
                "LVH":    "Left Ventricular Hypertrophy"
            }[x]
        )

    with col2:
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
        oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, 0.1)
        st_slope = st.selectbox(
            "Slope of Peak Exercise ST", ["Up", "Flat", "Down"]
        )

    st.markdown("----")

    if st.button("Predict Heart Disease"):
        input_data = {
            'Age': age,
            'Sex': sex,
            'ChestPainType': chest_pain_type,
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'RestingECG': resting_ecg,
            'MaxHR': max_hr,
            'Oldpeak': oldpeak,
            'ST_Slope': st_slope
        }

        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0]

        st.markdown("----")

        col1, col2, col3 = st.columns(3)

        with col1:
            if prediction == 1:
                st.markdown('<div class="prediction-box disease">⚠️ DISEASE RISK</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="prediction-box healthy">✅ HEALTHY</div>', unsafe_allow_html=True)

        with col2:
            st.metric("Confidence", f"{max(prob) * 100:.2f}%")

        with col3:
            risk = "High" if prob[1] > 0.7 else "Medium" if prob[1] > 0.4 else "Low"
            st.metric("Risk Level", risk)

        fig = go.Figure(data=[
            go.Bar(name='Healthy', x=['Probability'], y=[prob[0]], marker_color="#04ff00"),
            go.Bar(name='Disease Risk', x=['Probability'], y=[prob[1]], marker_color="#ff3c26")
        ])

        fig.update_layout(
            title="Prediction Probabilities",
            yaxis_title="Probability",
            barmode="group",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

        if prediction == 1:
            st.error("**High Risk Detected :** Please consult a medical professional ")
        else:
            st.success("**Low Risk Detected :** Keep up the healthy lifestyle!")

        with st.expander("Input Summary"):
            st.write(input_data)

    with st.sidebar:
        st.header("Risk Factors for Heart Disease")
        st.markdown("""
            - Chest Pain Type
            - Resting Blood Pressure
            - Cholesterol Level
            - Maximum Heart Rate
            - ST Depression
            - ST Slope
        """)

        st.markdown("----")
        st.markdown(
            """
            <div style='position: fixed; bottom: 1.5rem; width: 14rem; font-size: 0.75rem; color: #888;'>
                <b>📋 Dataset Credits</b><br><br>
                <a href='https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction'
                   target='_blank' style='color:#e74c3c;'>Heart Failure Prediction Dataset</a>
                <br><br>
                <b>Original Creators:</b><br>
                • Andras Janosi, M.D.<br>&nbsp;&nbsp;Hungarian Institute of Cardiology<br>
                • William Steinbrunn, M.D.<br>&nbsp;&nbsp;University Hospital, Zurich<br>
                • Matthias Pfisterer, M.D.<br>&nbsp;&nbsp;University Hospital, Basel<br>
                • Robert Detrano, M.D., Ph.D.<br>&nbsp;&nbsp;V.A. Medical Center, Long Beach<br>
                <br>
                <b>Source:</b> UCI ML Repository<br>
            </div>
            """,
            unsafe_allow_html=True
        )
else:
    st.error("Model not found. Run the notebook to generate model files.")