import streamlit as st
import numpy as np
import joblib

# ====================================
# LOAD TRAINED MODEL
# ====================================

model = joblib.load(
    "model/wildfire_model.pkl"
)

# ====================================
# PAGE TITLE
# ====================================

st.title("🔥 Wildfire Prediction System")

st.write(
    "Predict wildfire risk using Machine Learning"
)

# ====================================
# USER INPUTS
# ====================================

brightness = st.number_input(
    "Enter Brightness",
    min_value=0.0
)

confidence = st.number_input(
    "Enter Confidence",
    min_value=0.0
)

month = st.slider(
    "Select Month",
    1,
    12
)

# ====================================
# PREDICTION BUTTON
# ====================================

if st.button("Predict Fire Risk"):

    features = np.array([
        [brightness, confidence, month]
    ])

    prediction = model.predict(features)

    if prediction[0] == 1:

        st.error("🔥 High Fire Risk")

    else:

        st.success("🟢 Low Fire Risk")