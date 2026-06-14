"""
Heart Disease Prediction System
A simple Streamlit web app that uses a pre-trained Random Forest model
(heart_disease_model.pkl) to predict the risk of heart disease.
"""

import pickle
import numpy as np
import streamlit as st

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(page_title="Heart Disease Prediction System", page_icon="❤️", layout="centered")

# -------------------------------------------------
# Title and description
# -------------------------------------------------
st.title("❤️ Heart Disease Prediction System")
st.write(
    """
    This application predicts the likelihood of a person having heart disease
    based on key medical attributes. Fill in the details below and click
    **Predict** to see the result.
    """
)

st.markdown("---")

# -------------------------------------------------
# Load the trained model
# -------------------------------------------------
@st.cache_resource
def load_model():
    """Load the trained Random Forest model from a pickle file."""
    with open("heart_disease_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'heart_disease_model.pkl' not found. Please place it in the same folder as app.py.")
    st.stop()

# -------------------------------------------------
# Input fields for all 13 features
# -------------------------------------------------
st.subheader("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=45, step=1)

    sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])

    cp = st.selectbox(
        "Chest Pain Type (cp)",
        options=[
            ("Typical Angina", 0),
            ("Atypical Angina", 1),
            ("Non-anginal Pain", 2),
            ("Asymptomatic", 3),
        ],
        format_func=lambda x: x[0],
    )

    trestbps = st.number_input("Resting Blood Pressure (trestbps) in mm Hg", min_value=60, max_value=250, value=120)

    chol = st.number_input("Serum Cholesterol (chol) in mg/dl", min_value=100, max_value=600, value=200)

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl (fbs)",
        options=[("No", 0), ("Yes", 1)],
        format_func=lambda x: x[0],
    )

    restecg = st.selectbox(
        "Resting ECG Results (restecg)",
        options=[
            ("Normal", 0),
            ("ST-T Wave Abnormality", 1),
            ("Left Ventricular Hypertrophy", 2),
        ],
        format_func=lambda x: x[0],
    )

with col2:
    thalach = st.number_input("Max Heart Rate Achieved (thalach)", min_value=60, max_value=250, value=150)

    exang = st.selectbox(
        "Exercise Induced Angina (exang)",
        options=[("No", 0), ("Yes", 1)],
        format_func=lambda x: x[0],
    )

    oldpeak = st.number_input(
        "ST Depression Induced by Exercise (oldpeak)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        format="%.1f",
    )

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment (slope)",
        options=[
            ("Upsloping", 0),
            ("Flat", 1),
            ("Downsloping", 2),
        ],
        format_func=lambda x: x[0],
    )

    ca = st.selectbox(
        "Number of Major Vessels Colored by Fluoroscopy (ca)",
        options=[0, 1, 2, 3, 4],
    )

    thal = st.selectbox(
        "Thalassemia (thal)",
        options=[
            ("Normal", 1),
            ("Fixed Defect", 2),
            ("Reversible Defect", 3),
        ],
        format_func=lambda x: x[0],
    )

st.markdown("---")

# -------------------------------------------------
# Predict button
# -------------------------------------------------
if st.button("Predict", type="primary"):

    # ---------------------------------------------
    # Basic input validation
    # ---------------------------------------------
    if trestbps <= 0 or chol <= 0 or thalach <= 0:
        st.warning("Please enter valid (non-zero, positive) values for all numeric fields.")
    else:
        # -----------------------------------------
        # Collect inputs in the exact order used
        # during model training
        # -----------------------------------------
        input_data = np.array([[
            age,
            sex[1],
            cp[1],
            trestbps,
            chol,
            fbs[1],
            restecg[1],
            thalach,
            exang[1],
            oldpeak,
            slope[1],
            ca,
            thal[1],
        ]])

        # -----------------------------------------
        # Make prediction
        # -----------------------------------------
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]

        # Probability of class 1 (heart disease present)
        risk_percentage = prediction_proba[1] * 100

        st.markdown("### Prediction Result")

        if prediction == 1:
            st.error("⚠️ Heart Disease Detected")
        else:
            st.success("✅ No Heart Disease Detected")

        # -----------------------------------------
        # Display prediction probability / risk %
        # -----------------------------------------
        st.write(f"**Risk Percentage:** {risk_percentage:.2f}%")
        st.progress(min(int(risk_percentage), 100))

        st.write(f"Probability of No Heart Disease: {prediction_proba[0] * 100:.2f}%")
        st.write(f"Probability of Heart Disease: {prediction_proba[1] * 100:.2f}%")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("---")
st.caption("Disclaimer: This tool is for educational purposes only and is not a substitute for professional medical advice.")
