import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Placement Predictor")
st.title("Student Placement Predictor")
st.write("Enter the student's details to estimate the chance of placement.")

model = joblib.load("models/placement_model.joblib")
df = pd.read_csv("data/placement.csv")
features = [c for c in df.columns if c != "PlacementStatus"]

inputs = {}
for col in features:
    if pd.api.types.is_numeric_dtype(df[col]):
        lo, hi = df[col].min(), df[col].max()
        if pd.api.types.is_integer_dtype(df[col]):
            inputs[col] = st.number_input(
                col, min_value=int(lo), max_value=int(hi),
                value=int(df[col].median()), step=1,
            )
        else:
            inputs[col] = st.number_input(
                col, min_value=float(lo), max_value=float(hi),
                value=float(df[col].median()),
            )
    else:
        inputs[col] = st.selectbox(col, sorted(df[col].dropna().unique()))

if st.button("Predict"):
    row = pd.DataFrame([inputs])
    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1]
    if pred == 1:
        st.success(f"Likely to be placed (probability {prob:.0%})")
    else:
        st.error(f"Less likely to be placed (probability {prob:.0%})")
    st.caption("This is a statistical estimate from past data, not a guarantee.")