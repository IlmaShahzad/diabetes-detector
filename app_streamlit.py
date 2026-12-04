import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("diabetes_risk_model.joblib")

bundle = load_model()
model = bundle["model"]
threshold = float(bundle["threshold"])
features = list(bundle["features"])
zero_cols = set(bundle.get("zero_cols", []))
valid_ranges = bundle.get("valid_ranges", {})

if "history" not in st.session_state:
    st.session_state.history = []

labels = {
    "Pregnancies": "Number of pregnancies",
    "Glucose": "Glucose (mg/dL; 0 = unknown)",
    "BloodPressure": "Blood pressure (mm Hg; 0 = unknown)",
    "SkinThickness": "Skin thickness (mm; 0 = unknown)",
    "Insulin": "Insulin (mu U/mL; 0 = unknown)",
    "BMI": "Body Mass Index (kg/m^2; 0 = unknown)",
    "DiabetesPedigreeFunction": "Diabetes pedigree function",
    "Age": "Age (years)",
}

defaults = {
    "Pregnancies": 0.0,
    "Glucose": 120.0,
    "BloodPressure": 70.0,
    "SkinThickness": 20.0,
    "Insulin": 80.0,
    "BMI": 25.0,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30.0,
}

def validate_and_prepare(values_dict):
    row = {}
    errors = []
    imputed_notes = []
    for feat in features:
        val = float(values_dict[feat])
        if val < 0:
            errors.append(f"{feat} cannot be negative.")
            continue
        if feat in zero_cols and val == 0:
            row[feat] = np.nan
            imputed_notes.append(feat)
            continue
        if feat in valid_ranges:
            lo, hi = valid_ranges[feat]
            if not (lo <= val <= hi):
                errors.append(f"{feat} must be between {lo} and {hi} (got {val}; enter 0 if unknown).")
                continue
        row[feat] = val
    return pd.DataFrame([row], columns=features), errors, imputed_notes

st.title("🩺 Diabetes Risk Prediction")
st.warning("Educational demonstration only. This application does not diagnose diabetes or provide medical advice.")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Enter Patient Indicators")
    values = {}
    with st.form("prediction_form"):
        columns = st.columns(4)
        for i, feature in enumerate(features):
            lo, hi = valid_ranges.get(feature, (0.0, 1000.0))
            max_val = float(hi)
            step_val = 0.1 if feature in ("BMI", "DiabetesPedigreeFunction") else 1.0
            with columns[i % 4]:
                values[feature] = st.number_input(
                    label=labels.get(feature, feature),
                    min_value=0.0,
                    max_value=max_val,
                    value=float(defaults.get(feature, 0.0)),
                    step=step_val,
                    key=f"input_{feature}"
                )
        submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    input_data, errors, imputed_notes = validate_and_prepare(values)
    if errors:
        for err in errors:
            st.error(err)
    else:
        probability = float(model.predict_proba(input_data)[0, 1])
        risk_status = "High Risk" if probability >= threshold else "Low Risk"

        history_entry = {**values, "Estimated Probability": f"{probability:.2%}", "Prediction": risk_status}
        st.session_state.history.append(history_entry)

        with col2:
            st.subheader("Prediction Result")
            st.metric("Model-estimated probability", f"{probability:.2%}")
            st.progress(max(0.0, min(1.0, probability)))
            st.caption(f"Decision threshold: {threshold:.2f}")
            if imputed_notes:
                st.info(f"0 treated as missing (median-imputed): {', '.join(imputed_notes)}")
            if probability >= threshold:
                st.warning("Higher model-estimated probability (positive class).")
            else:
                st.success("Lower model-estimated probability (negative class).")

st.markdown("---")
st.subheader("📋 Prediction History Log")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()
else:
    st.info("No predictions made yet in this session. Submit the form above to log prediction runs.")
