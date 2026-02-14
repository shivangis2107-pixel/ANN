import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page title
st.title("Insurance Charge Prediction App")

# Load the scaler and model
@st.cache_resource
def load_assets():
    scaler = joblib.load('scaler.joblib')
    model = joblib.load('insurance_model.joblib')
    return scaler, model

scaler, model = load_assets()

# User Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
children = st.number_input("Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

if st.button("Predict"):
    # Manual One-Hot Encoding to match training columns
    processed_data = pd.DataFrame({
        'age': [age],
        'bmi': [bmi],
        'children': [children],
        'sex_male': [1 if sex == 'male' else 0],
        'smoker_yes': [1 if smoker == 'yes' else 0],
        'region_northwest': [1 if region == 'northwest' else 0],
        'region_southeast': [1 if region == 'southeast' else 0],
        'region_southwest': [1 if region == 'southwest' else 0]
    })

    # Scale the input
    scaled_data = scaler.transform(processed_data)

    # Prediction
    prediction = model.predict(scaled_data)

    st.success(f"Predicted Insurance Charges: ${prediction[0][0]:,.2f}")
