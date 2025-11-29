import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Load Resources
model = joblib.load('churn_model.pkl')
encoders = joblib.load('encoders.pkl')
features = joblib.load('features.pkl')

# App Title and Description
st.title("Expresso Churn Prediction App")
st.markdown("""
This app predicts the likelihood of a customer churning based on their consumption behavior.
Fill in the details below and click **Predict**.
""")

# 3. Create Input Fields
with st.form("churn_form"):
    st.header("Customer Information")
    
    col1, col2 = st.columns(2)
    
    input_data = {}
    
    # Iterate through features and generate inputs dynamically
    for feature in features:
        if feature in encoders:
            # It's categorical, create a selectbox
            # We assume the encoder classes are strings we can show
            options = list(encoders[feature].classes_)
            val = col1.selectbox(f"Select {feature}", options) if len(input_data) % 2 == 0 else col2.selectbox(f"Select {feature}", options)
            # Transform immediately using the encoder
            input_data[feature] = encoders[feature].transform([val])[0]
        else:
            val = col1.number_input(f"{feature}", min_value=0.0, value=0.0) if len(input_data) % 2 == 0 else col2.number_input(f"{feature}", min_value=0.0, value=0.0)
            input_data[feature] = val

    # Validation & Prediction Button
    submitted = st.form_submit_button("Predict Churn Status")

# Prediction Logic
if submitted:
    input_df = pd.DataFrame([input_data], columns=features)
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    st.divider()
    
    if prediction == 1:
        st.error(f"High Churn Risk! (Probability: {probability:.2%})")
        st.write("This customer is likely to leave Expresso. Consider offering a retention incentive.")
    else:
        st.success(f"Low Churn Risk (Probability: {probability:.2%})")
        st.write("This customer is likely to stay.")