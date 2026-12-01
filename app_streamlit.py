import streamlit as st
import joblib, pandas as pd

st.set_page_config(page_title='Diabetes Risk Prediction', page_icon='🩺', layout='wide')
bundle = joblib.load('diabetes_risk_model.joblib')
model, threshold, features = bundle['model'], float(bundle['threshold']), bundle['features']
labels = {'preg':'Pregnancies','plas':'Glucose','pres':'Blood pressure','skin':'Skin thickness','insu':'Insulin','mass':'BMI','pedi':'Diabetes pedigree function','age':'Age'}
st.title('Diabetes Risk Prediction')
st.warning('Educational research demonstration only. This is not a diagnosis or medical advice.')
values = {}
with st.form('prediction_form'):
    columns = st.columns(4)
    for i, f in enumerate(features):
        with columns[i % 4]: values[f] = st.number_input(labels.get(f,f), min_value=0.0, value=0.0, step=1.0)
    submitted = st.form_submit_button('Estimate model output')
if submitted:
    row = pd.DataFrame([[values[f] for f in features]], columns=features)
    p = float(model.predict_proba(row)[0,1]
    )
    st.metric('Model-estimated probability', f'{p:.1%}')
    st.progress(max(0.0,min(1.0,p)))
    if p >= threshold: st.warning(f'Model output: higher probability at threshold {threshold:.2f}')
    else: st.success(f'Model output: lower probability at threshold {threshold:.2f}')
    st.caption('The model cannot diagnose diabetes. Please consult a qualified healthcare professional.')
