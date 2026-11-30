import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# Page setup
st.set_page_config(
    page_title='Pima Indians Diabetes Risk Predictor',
    page_icon='🩺',
    layout='centered'
)

# Initialize session state for prediction history
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# App Header
st.title('🩺 Pima Indians Diabetes Risk Predictor')
st.markdown('''
**Coursework Demonstration (Track A - R&D)**
This interactive dashboard hosts the optimized Random Forest model tuned through 7 methodical experiments. It handles impossible zero values dynamically via median imputation and operates on a high-recall decision threshold of **0.40**.

*Disclaimer: This is coursework only and is not intended for official medical decisions.*
''')

@st.cache_resource
def get_model_and_imputer():
    try:
        model = joblib.load('best_diabetes_rf_model.pkl')
        imputer = joblib.load('diabetes_imputer.pkl')
        test_df = pd.DataFrame([[1, 100, 70, 20, 80, 25.0, 0.5, 30]],
                               columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
        test_imp = imputer.transform(test_df)
        _ = model.predict_proba(test_imp)
        return model, imputer, 'Loaded successfully from pre-trained serialization files (.pkl)'
    except Exception as e:
        try:
            url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
            columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
            df_temp = pd.read_csv(url, names=columns)
            X_temp = df_temp.drop(columns=['Outcome'])
            y_temp = df_temp['Outcome']
            X_train, X_test, y_train, y_test = train_test_split(
                X_temp, y_temp, test_size=0.20, random_state=42, stratify=y_temp
            )
            missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            X_train_nan = X_train.copy()
            for col in missing_cols:
                X_train_nan[col] = X_train_nan[col].replace(0, np.nan)
            imputer = SimpleImputer(strategy='median')
            X_train_clean = imputer.fit_transform(X_train_nan)
            model = RandomForestClassifier(random_state=42, max_depth=6, min_samples_split=5, n_estimators=100)
            model.fit(X_train_clean, y_train)
            return model, imputer, f'Re-trained model dynamically on-the-fly to resolve scikit-learn version mismatch (Error: {str(e)})'
        except Exception as err_fallback:
            st.error(f'Critical Fallback Error during on-the-fly training: {err_fallback}')
            return None, None, 'Failed to load or train model'

final_model, imputer, status_msg = get_model_and_imputer()

with st.expander('⚙️ System Status Logs'):
    st.write(f'**Status:** {status_msg}')

st.subheader('Patient Demographics & Vital Indicators')

with st.form('prediction_form'):
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.slider('Pregnancies', 0, 17, value=3, step=1)
        glucose = st.slider('Glucose Level (mg/dL) - Enter 0 if unknown', 0, 200, value=117, step=1)
        bp = st.slider('Diastolic Blood Pressure (mm Hg) - Enter 0 if unknown', 0, 122, value=72, step=1)
        skin_thickness = st.slider('Skin Fold Thickness (mm) - Enter 0 if unknown', 0, 99, value=23, step=1)
    with col2:
        insulin = st.slider('Serum Insulin (mu U/ml) - Enter 0 if unknown', 0, 846, value=30, step=1)
        bmi = st.slider('Body Mass Index (BMI) - Enter 0 if unknown', 0.0, 67.1, value=32.0, step=0.1)
        dpf = st.slider('Diabetes Pedigree Function Score', 0.078, 2.42, value=0.37, step=0.01)
        age = st.slider('Age (Years)', 21, 81, value=29, step=1)
    submit_btn = st.form_submit_button('Evaluate Risk Status')

if submit_btn:
    if final_model is None or imputer is None:
        st.error('Model components are unavailable. Please check System Status Logs.')
    else:
        raw_features = pd.DataFrame([[
            pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age
        ]], columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

        missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in missing_cols:
            if raw_features.loc[0, col] == 0:
                raw_features.loc[0, col] = np.nan

        try:
            clean_features = imputer.transform(raw_features)
            prob_diabetic = final_model.predict_proba(clean_features)[0, 1]
            threshold = 0.40
            is_diabetic = prob_diabetic >= threshold

            st.markdown('---')
            st.subheader('Model Decision Output')
            
            if is_diabetic:
                st.error(f'### ⚠️ High Risk of Diabetes (Probability: {prob_diabetic*100:.1f}%)')
                st.info('**Medical Triage Advice:** Our model flags this patient profile as high risk. Further clinical diagnostics, fasting blood sugar evaluations, or Oral Glucose Tolerance Tests (OGTT) are highly recommended.')
                status_str = "⚠️ High Risk"
            else:
                st.success(f'### ✅ Low Risk of Diabetes (Probability: {prob_diabetic*100:.1f}%)')
                st.info('**Medical Triage Advice:** Our model flags this patient profile as low risk. Maintain standard healthy nutrition, periodic screenings, and physical activity.')
                status_str = "✅ Low Risk"

            # Save calculation to session history
            history_entry = {
                'Age': age,
                'Glucose': glucose,
                'BMI': bmi,
                'Probability': f'{prob_diabetic*100:.1f}%',
                'Result': status_str
            }
            st.session_state.prediction_history.insert(0, history_entry)

        except Exception as e_predict:
            st.error(f'Error processing inputs or making predictions: {e_predict}')

# Render Active Session History Log
if st.session_state.prediction_history:
    st.markdown('---')
    st.subheader('📜 Active Session Prediction History')
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history_df, use_container_width=True)
