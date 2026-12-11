
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "heart_disease_model.pkl")
scaler = joblib.load(BASE_DIR / "heart_disease_scaler.pkl")
model_columns = joblib.load(BASE_DIR / "model_columns.pkl")


# -------------------------------
# 3. CUSTOM CSS
# -------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #17324D;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    color: #17324D;
    font-size: 22px;
    font-weight: 700;
    padding-bottom: 8px;
}

.result-card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border-left: 6px solid #159B80;
    margin-top: 20px;
}

.disclaimer {
    background-color: #FFF7E6;
    padding: 15px;
    border-radius: 10px;
    color: #805B16;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 4. HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">❤️ Heart Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Heart Health Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
This application uses a trained **Logistic Regression model**
to estimate whether the provided patient information is associated
with a predicted heart disease outcome.
""")

st.divider()

# -------------------------------
# 5. INPUT FORM
# -------------------------------

with st.form("prediction_form"):

    st.markdown(
        '<div class="section-title">👤 Patient Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=45
        )

    with col2:
        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
        )

    with col3:
        cp = st.selectbox(
            "Chest Pain Type",
            options=[0, 1, 2, 3]
        )

    st.divider()

    st.markdown(
        '<div class="section-title">🩺 Medical Measurements</div>',
        unsafe_allow_html=True
    )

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
            options=[0, 1],
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)"
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        restecg = st.selectbox(
            "Resting ECG Results",
            options=[0, 1, 2]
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
            "Exercise Induced Angina",
            options=[0, 1],
            format_func=lambda x: "No (0)" if x == 0 else "Yes (1)"
        )

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Additional Clinical Features</div>',
        unsafe_allow_html=True
    )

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
            options=[0, 1, 2]
        )

    with col3:
        ca = st.selectbox(
            "Major Vessels",
            options=[0, 1, 2, 3]
        )

    thal = st.selectbox(
        "Thalassemia",
        options=[0, 1, 2, 3]
    )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Heart Disease",
        use_container_width=True
    )

# -------------------------------
# 6. MAKE PREDICTION
# -------------------------------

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

    # Apply the same One-Hot Encoding columns
    input_df = pd.get_dummies(
        input_df,
        columns=[
            "Chest_Pain_Type",
            "Resting_ECG_Results",
            "Thalassemia"
        ],
        dtype=int
    )

    # Match the exact training feature columns and order
    input_df = input_df.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Apply the previously fitted scaler
    numerical_cols = [
        "Age",
        "Resting_Blood_Pressure",
        "Serum_Cholesterol",
        "Maximum_Heart_Rate",
        "ST_Depression"
    ]

    input_df[numerical_cols] = scaler.transform(
        input_df[numerical_cols]
    )

    # Predict
    prediction = model.predict(input_df)[0]

    st.divider()

    st.markdown(
        '<div class="section-title">📋 Prediction Results</div>',
        unsafe_allow_html=True
    )

    if prediction == 1:

        st.error(
            "⚠️ Model Prediction: Heart Disease"
        )

        st.write(
            "The model predicts the positive class "
            "for the provided information."
        )

    else:

        st.success(
            "✅ Model Prediction: No Heart Disease"
        )

        st.write(
            "The model predicts the negative class "
            "for the provided information."
        )

    # Show model probability if available
    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(input_df)[0][1]

        st.metric(
            "Model Estimated Probability for Class 1",
            f"{probability * 100:.2f}%"
        )

    st.markdown("""
    <div class="disclaimer">
    <b>Medical Disclaimer:</b> This application is an educational
    machine learning project. Its predictions are not a medical
    diagnosis and must not be used to make healthcare decisions.
    Please consult a qualified healthcare professional for medical advice.
    </div>
    """, unsafe_allow_html=True)


