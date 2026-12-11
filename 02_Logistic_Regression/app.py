
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HeartCare | Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. LOAD MODEL AND PREPROCESSORS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "heart_disease_model.pkl")
scaler = joblib.load(BASE_DIR / "heart_disease_scaler.pkl")
model_columns = joblib.load(BASE_DIR / "model_columns.pkl")

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F3F6FA;
}

/* Main content width */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #102A43, #176B70);
    padding: 38px 40px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #D9F0EF;
    font-size: 16px;
    margin-top: 10px;
    margin-bottom: 0;
}

/* Section headings */
.section-heading {
    color: #16324F;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-description {
    color: #718096;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: #334155 !important;
    font-weight: 600 !important;
}

/* Input backgrounds */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: white;
    border-radius: 9px;
}

/* Prediction result */
.result-card {
    background: white;
    border-radius: 16px;
    padding: 25px;
    border: 1px solid #E2E8F0;
    margin-top: 20px;
}

.result-title {
    color: #16324F;
    font-size: 23px;
    font-weight: 750;
}

.result-description {
    color: #64748B;
    font-size: 14px;
}

/* Disclaimer */
.disclaimer {
    background: #FFF8E8;
    border: 1px solid #F4D99B;
    border-radius: 12px;
    padding: 17px;
    color: #795719;
    font-size: 13px;
    margin-top: 25px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>❤️ HeartCare</h1>
    <p>
        Heart Disease Prediction Dashboard
        <br>
        An educational machine learning application powered by Logistic Regression.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 5. INTRODUCTION
# ==========================================

st.markdown("""
<div class="section-heading">Patient Assessment</div>
<div class="section-description">
Enter the patient's information below to generate a model prediction.
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. INPUT FORM
# ==========================================

with st.form("heart_prediction_form"):

    # Patient information
    with st.container(border=True):

        st.markdown("### 👤 Basic Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=45
            )

        with col2:
            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
            )

        with col3:
            cp = st.selectbox(
                "Chest Pain Type",
                [0, 1, 2, 3],
                format_func=lambda x: f"Category {x}"
            )

    # Medical measurements
    with st.container(border=True):

        st.markdown("### 🩺 Medical Measurements")

        col1, col2, col3 = st.columns(3)

        with col1:
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=50,
                max_value=250,
                value=120
            )

        with col2:
            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=50,
                max_value=700,
                value=200
            )

        with col3:
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1],
                format_func=lambda x:
                "No (0)" if x == 0 else "Yes (1)"
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            restecg = st.selectbox(
                "Resting ECG Results",
                [0, 1, 2],
                format_func=lambda x: f"Category {x}"
            )

        with col2:
            thalach = st.number_input(
                "Maximum Heart Rate",
                min_value=40,
                max_value=250,
                value=150
            )

        with col3:
            exang = st.selectbox(
                "Exercise-Induced Angina",
                [0, 1],
                format_func=lambda x:
                "No (0)" if x == 0 else "Yes (1)"
            )

    # Additional features
    with st.container(border=True):

        st.markdown("### 📊 Additional Clinical Features")

        col1, col2, col3 = st.columns(3)

        with col1:
            oldpeak = st.number_input(
                "ST Depression",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

        with col2:
            slope = st.selectbox(
                "ST Segment Slope",
                [0, 1, 2],
                format_func=lambda x: f"Category {x}"
            )

        with col3:
            ca = st.selectbox(
                "Major Vessels",
                [0, 1, 2, 3],
                format_func=lambda x: f"{x}"
            )

        thal = st.selectbox(
            "Thalassemia",
            [0, 1, 2, 3],
            format_func=lambda x: f"Category {x}"
        )

    st.write("")

    submitted = st.form_submit_button(
        "🔍  Generate Prediction",
        use_container_width=True,
        type="primary"
    )

# ==========================================
# 7. PREDICTION
# ==========================================

if submitted:

    input_data = {
        "Age": age,
        "Sex": sex,
        "Chest_Pain_Type": cp,
        "Resting_Blood_Pressure": trestbps,
        "Serum_Cholesterol": chol,
        "Fasting_Blood_Sugar": fbs,
        "Resting_ECG_Results": restecg,
        "Maximum_Heart_Rate": thalach,
        "Exercise_Induced_Angina": exang,
        "ST_Depression": oldpeak,
        "ST_Segment_Slope": slope,
        "Major_Vessels": ca,
        "Thalassemia": thal
    }

    input_df = pd.DataFrame([input_data])

    # One-hot encoding
    input_df = pd.get_dummies(
        input_df,
        columns=[
            "Chest_Pain_Type",
            "Resting_ECG_Results",
            "Thalassemia"
        ],
        dtype=int
    )

    # Match training columns
    input_df = input_df.reindex(
        columns=model_columns,
        fill_value=0
    )

    # DEBUG: Check feature columns
    st.write("Model columns:", model_columns)
    st.write("Input columns:", input_df.columns.tolist())
    
    numerical_cols = [
        "Age",
        "Resting_Blood_Pressure",
        "Serum_Cholesterol",
        "Maximum_Heart_Rate",
        "ST_Depression"
    ]
    
    missing_cols = [
        col for col in numerical_cols
        if col not in input_df.columns
    ]

    st.write("Missing numerical columns:", missing_cols)

    # Standardization
    # numerical_cols = [
    #     "Age",
    #     "Resting_Blood_Pressure",
    #     "Serum_Cholesterol",
    #     "Maximum_Heart_Rate",
    #     "ST_Depression"
    # ]

    input_df[numerical_cols] = scaler.transform(
        input_df[numerical_cols]
    )

    # Model prediction
    prediction = model.predict(input_df)[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0][1]

    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    st.divider()

    st.markdown("""
    <div class="section-heading">Prediction Results</div>
    <div class="section-description">
    Results generated by the trained Logistic Regression model.
    </div>
    """, unsafe_allow_html=True)

    if prediction == 1:

        st.error("⚠️ Model Prediction: Positive class (Heart Disease)")

        st.markdown("""
        The model predicts the positive class for the information entered.
        This result is not a medical diagnosis.
        """)

    else:

        st.success("✓ Model Prediction: Negative class (No Heart Disease)")

        st.markdown("""
        The model predicts the negative class for the information entered.
        This result is not a medical diagnosis.
        """)

    if probability is not None:

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Estimated Probability of Class 1",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Estimated Probability of Class 0",
                f"{(1 - probability) * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "These percentages are model estimates, not a clinical risk assessment."
        )

# ==========================================
# 9. DISCLAIMER AND FOOTER
# ==========================================

st.markdown("""
<div class="disclaimer">
<b>⚕️ Medical Disclaimer</b><br><br>
This application is developed for educational and demonstration purposes.
It is not a medical diagnostic tool and must not be used to make healthcare
decisions. Always consult a qualified healthcare professional for medical advice.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
HeartCare | Machine Learning Project | Logistic Regression
</div>
""", unsafe_allow_html=True)
