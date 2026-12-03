import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("diabetes_risk_model.pkl")

bundle = load_model()
model = bundle["model"]
threshold = float(bundle["threshold"])
features = list(bundle["features"])

# Feature labels
labels = {
    "Pregnancies": "Number of pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "Insulin": "Insulin",
    "BMI": "Body Mass Index",
    "DiabetesPedigreeFunction": "Diabetes pedigree function",
    "Age": "Age"
}

defaults = {
    "Pregnancies": 0,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 80,
    "BMI": 25,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30
}

st.title("🩺 Diabetes Risk Prediction")
st.warning("Educational demonstration only. This application does not diagnose diabetes or provide medical advice.")

values = {}

with st.form("prediction_form"):
    columns = st.columns(4)
    for i, feature in enumerate(features):
        with columns[i % 4]:
            values[feature] = st.number_input(
                label=labels.get(feature, feature),
                min_value=0.0,
                value=float(defaults.get(feature, 0)),
                step=1.0,
                key=f"input_{feature}"
            )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    input_data = pd.DataFrame([[values[f] for f in features]], columns=features)
    probability = float(model.predict_proba(input_data)[0, 1])

    st.subheader("Prediction Result")
    st.metric("Model-estimated probability", f"{probability:.2%}")
    st.progress(max(0.0, min(1.0, probability)))
    st.caption(f"Decision threshold: {threshold:.2f}")

    if probability >= threshold:
        st.warning("Higher model-estimated probability (positive class).")
    else:
        st.success("Lower model-estimated probability (negative class).")
    st.caption("This model cannot diagnose diabetes. Consult a qualified healthcare professional.")
