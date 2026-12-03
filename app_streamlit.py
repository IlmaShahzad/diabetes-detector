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

# Initialize prediction history in Streamlit session state
if "history" not in st.session_state:
    st.session_state.history = []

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

st.title("🩺 Diabetes Risk Prediction with Prediction History")
st.warning("Educational demonstration only. This application does not diagnose diabetes or provide medical advice.")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Enter Patient Indicators")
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
    # Model Inference
    input_data = pd.DataFrame([[values[f] for f in features]], columns=features)
    probability = float(model.predict_proba(input_data)[0, 1])
    risk_status = "High Risk" if probability >= threshold else "Low Risk"
    
    # Save prediction run to history log
    history_entry = {**values, "Estimated Probability": f"{probability:.2%}", "Prediction": risk_status}
    st.session_state.history.append(history_entry)

    # Display Output
    with col2:
        st.subheader("Prediction Result")
        st.metric("Model-estimated probability", f"{probability:.2%}")
        st.progress(max(0.0, min(1.0, probability)))
        st.caption(f"Decision threshold: {threshold:.2f}")

        if probability >= threshold:
            st.warning("Higher model-estimated probability (positive class).")
        else:
            st.success("Lower model-estimated probability (negative class).")

# Run History Section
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
