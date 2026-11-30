import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Set Page Configuration
st.set_page_config(
    page_title="Pima Indians Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

# Load the saved model and imputer locally
@st.cache_resource
def load_models():
    try:
        model = joblib.load('best_diabetes_rf_model.pkl')
        imputer = joblib.load('diabetes_imputer.pkl')
        return model, imputer
    except Exception as e:
        st.error(f"Error loading serialized model components: {e}")
        return None, None

final_model, imputer = load_models()

# App Header
st.title("🩺 Pima Indians Diabetes Risk Predictor")
st.markdown(""""
**Coursework Demonstration (Track A - R&D)**
This interactive dashboard hosts the optimized Random Forest model tuned through 7 methodical experiments. It handles impossible zero values dynamically via median imputation and operates on a high-recall decision threshold of **0.40**.

*Disclaimer: This is coursework only and is not intended for official medical decisions.*
""")

st.subheader("Patient Demographics & Vital Indicators")

# Input Forms
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.slider("Pregnancies", 0, 17, value=3, step=1)
        glucose = st.slider("Glucose Level (mg/dL) - Enter 0 if unknown", 0, 200, value=117, step=1)
        bp = st.slider("Diastolic Blood Pressure (mm Hg) - Enter 0 if unknown", 0, 122, value=72, step=1)
        skin_thickness = st.slider("Skin Fold Thickness (mm) - Enter 0 if unknown", 0, 99, value=23, step=1)
        
    with col2:
        insulin = st.slider("Serum Insulin (mu U/ml) - Enter 0 if unknown", 0, 846, value=30, step=1)
        bmi = st.slider("Body Mass Index (BMI) - Enter 0 if unknown", 0.0, 67.1, value=32.0, step=0.1)
        dpf = st.slider("Diabetes Pedigree Function Score", 0.078, 2.42, value=0.37, step=0.01)
        age = st.slider("Age (Years)", 21, 81, value=29, step=1)
        
    submit_btn = st.form_submit_button("Evaluate Risk Status")

if submit_btn and final_model is not None and imputer is not None:
    # Reconstruct raw input as a dataframe matching training columns
    raw_features = pd.DataFrame([[
        pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age
    ]], columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

    # Mask physically impossible zeros with NaN
    missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in missing_cols:
        if raw_features.loc[0, col] == 0:
            raw_features.loc[0, col] = np.nan

    # Preprocess using the serialized median imputer
    clean_features = imputer.transform(raw_features)

    # Extract prediction probability
    prob_diabetic = final_model.predict_proba(clean_features)[0, 1]

    # Optimal threshold from E7
    threshold = 0.40
    is_diabetic = prob_diabetic >= threshold

    st.markdown("--- ")
    st.subheader("Model Decision Output")
    
    if is_diabetic:
        st.error(f"### ⚠️ High Risk of Diabetes (Probability: {prob_diabetic*100:.1f}%)")
        st.info("**Medical Triage Advice:** Our model flags this patient profile as high risk. Further clinical diagnostics, fasting blood sugar evaluations, or Oral Glucose Tolerance Tests (OGTT) are highly recommended.")
    else:
        st.success(f"### ✅ Low Risk of Diabetes (Probability: {prob_diabetic*100:.1f}%)")
        st.info("**Medical Triage Advice:** Our model flags this patient profile as low risk. Maintain standard healthy nutrition, periodic screenings, and physical activity.")
