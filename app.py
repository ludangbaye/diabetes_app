# app.py  — minimal Streamlit app
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# load trained model (no scaling; some log-transforms used in training)
model = joblib.load('logistic_model.pkl')
THRESH = 0.53  # your chosen threshold

st.title("🩺 Diabetes Risk Predictor")

# inputs
Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
Glucose = st.number_input("Glucose", 0.0, 300.0, 120.0)
BloodPressure = st.number_input("BloodPressure", 0.0, 200.0, 70.0)
SkinThickness = st.number_input("SkinThickness", 0.0, 100.0, 20.0)
Insulin = st.number_input("Insulin", 0.0, 900.0, 80.0)
BMI = st.number_input("BMI", 0.0, 70.0, 28.0)
DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
Age = st.number_input("Age", 0, 120, 33)

# build row
X = pd.DataFrame([{
    'Pregnancies': Pregnancies,
    'Glucose': Glucose,
    'BloodPressure': BloodPressure,
    'SkinThickness': SkinThickness,
    'Insulin': Insulin,
    'BMI': BMI,
    'DiabetesPedigreeFunction': DiabetesPedigreeFunction,
    'Age': Age
}])

# apply the SAME transforms used in training
for col in ['Pregnancies','Insulin','DiabetesPedigreeFunction']:
    X[col] = np.log1p(X[col])

if st.button("Predict"):
    prob = model.predict_proba(X)[0,1]
    pred = int(prob >= THRESH)
    st.write(f"**Probability of diabetes:** {prob:.2f}")
    st.write("**Prediction:** ", "🟥 Diabetic" if pred==1 else "🟩 Not Diabetic")
