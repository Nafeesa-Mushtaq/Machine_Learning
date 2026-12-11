
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ----------------------------------
# Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ----------------------------------
# Load Saved Model Files
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "heart_disease_model.pkl")
scaler = joblib.load(BASE_DIR / "heart_disease_scaler.pkl")
model_columns = joblib.load(BASE_DIR / "model_columns.pkl")

# ----------------------------------
# Custom Styling
# ----------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.main-title {
    text-align: center;
    color: #12304a;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 30px;
}

div[data-testid="stForm"] {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #e2e8f0;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background-color: #087f8c;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #06616b;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------
# Heading
# ----------------------------------

st.markdown(
    '<div class="main-title">❤️ Heart Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Enter the patient information below to get a prediction.</div>',
    unsafe_allow_html=True
)

# ----------------------------------
# Input Form
# ----------------------------------

with st.form("heart_disease_form"):

    st.subheader("Personal Information")

    col1, col2 = st.columns(2)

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
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

    st.divider()
    st.subheader("Medical Information")

    col1, col2 = st.columns(2)

    with col1:
        cp = st.selectbox(
            "Chest Pain Type",
            options=[0, 1, 2, 3],
            format_func=lambda x: f"Category {x}"
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=50,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Serum Cholesterol",
            min_value=50,
            max_value=700,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        restecg = st.selectbox(
            "Resting ECG Results",
            options=[0, 1, 2],
            format_func=lambda x: f"Category {x}"
        )

    with col2:
        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise-Induced Angina",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "ST Segment Slope",
            options=[0, 1, 2],
            format_func=lambda x: f"Category {x}"
        )

        ca = st.selectbox(
            "Major Vessels",
            options=[0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia",
            options=[0, 1, 2, 3],
            format_func=lambda x: f"Category {x}"
        )

    st.divider()

    submitted = st.form_submit_button("Predict")

# ----------------------------------
# Prediction
# ----------------------------------

if submitted:

    try:
        # Original numerical input values
        input_data = {
            "Age": age,
            "Sex": sex,
            "Rest_BP": trestbps,
            "Chole": chol,
            "B_Sugar": fbs,
            "Max_Heart_Rate": thalach,
            "Exercise_Induced_Angina": exang,
            "ST_Depression": oldpeak
        }

        # Create a DataFrame containing every model feature
        input_df = pd.DataFrame(
            [[0] * len(model_columns)],
            columns=model_columns
        )

        # Add numerical and binary features
        for column, value in input_data.items():
            if column in input_df.columns:
                input_df.at[0, column] = value

        # One-hot encode categorical inputs
        categorical_inputs = {
            "CPain": cp,
            "R_ECG": restecg,
            "Major_Vessels": ca,
            "Thalassemia": thal,
            "ST_Segment_Slope": slope
        }

        for prefix, selected_value in categorical_inputs.items():

            feature_name = f"{prefix}_{selected_value}"

            if feature_name in input_df.columns:
                input_df.at[0, feature_name] = 1
            else:
                raise ValueError(
                    f"Expected model feature not found: {feature_name}"
                )

        # Scale numerical columns
        numerical_cols = [
            "Age",
            "Rest_BP",
            "Chole",
            "Max_Heart_Rate",
            "ST_Depression"
        ]

        # Check that the scaler expects five features
        if scaler.n_features_in_ != len(numerical_cols):
            raise ValueError(
                "The scaler does not expect five numerical features. "
                "Check the preprocessing used during model training."
            )

        scaled_values = scaler.transform(
            input_df[numerical_cols].to_numpy()
        )

        input_df[numerical_cols] = scaled_values

        # Ensure exact model feature order
        input_df = input_df.reindex(
            columns=model_columns,
            fill_value=0
        )

        # Make prediction
        prediction = model.predict(input_df)[0]

        # Display result
        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                "YES — Heart disease predicted"
            )
        else:
            st.success(
                "NO — Heart disease not predicted"
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ----------------------------------
# Disclaimer
# ----------------------------------

st.divider()

st.caption(
    "Disclaimer: This application is an educational machine-learning "
    "project. It is not a medical diagnostic tool and should not be "
    "used to make healthcare decisions."
)
