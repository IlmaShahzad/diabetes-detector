import gradio as gr
import joblib
import numpy as np
import pandas as pd

# Load the saved model and imputer locally
try:
    final_model = joblib.load('best_diabetes_rf_model.pkl')
    imputer = joblib.load('diabetes_imputer.pkl')
except Exception as e:
    print(f"Error loading serialized model components: {e}")

def predict_diabetes_risk(pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age):
    raw_features = pd.DataFrame([[
        pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age
    ]], columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

    missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in missing_cols:
        if raw_features.loc[0, col] == 0:
            raw_features.loc[0, col] = np.nan

    clean_features = imputer.transform(raw_features)
    prob_diabetic = final_model.predict_proba(clean_features)[0, 1]

    threshold = 0.40
    is_diabetic = prob_diabetic >= threshold

    if is_diabetic:
        risk_status = "⚠️ High Risk of Diabetes"
        color_theme = "#FF4B4B"
        guidelines = "Our model flags this patient profile as high risk. Further clinical diagnostics, fasting blood sugar evaluations, or Oral Glucose Tolerance Tests (OGTT) are highly recommended."
    else:
        risk_status = "✅ Low Risk of Diabetes"
        color_theme = "#2E7D32"
        guidelines = "Our model flags this patient profile as low risk. Maintain standard healthy nutrition, periodic screenings, and physical activity."

    html_output = f"""
    <div style=\"background-color: {color_theme}; color: white; padding: 15px; border-radius: 8px; text-align: center; margin-bottom: 10px;\">
        <h2 style=\'margin:0;\'>{risk_status}</h2>
        <p style=\'font-size:18px; margin:5px 0 0 0;\'>Predicted Probability: <b>{prob_diabetic*100:.1f}%</b> (Threshold: {threshold*100:.0f}%)</p>
    </div>
    <div style=\"padding: 10px; border: 1px solid #ddd; border-radius: 8px; background-color: #f9f9f9;\">
        <h4>Medical Triage Advice (Disclaimer: Coursework demo only, not for official medical decisions):</h4>
        <p style=\'font-size:14px; color:#333;\'>{guidelines}</p>
    </div>
    """
    return html_output

with gr.Blocks() as demo:
    gr.Markdown(""""
# 🩺 Pima Indians Diabetes Risk Predictor
**Coursework Demonstration (Track A - R&D)**
This interactive dashboard hosts the optimized Random Forest model tuned through 7 methodical experiments. It handles impossible zero values dynamically via median imputation and operates on a high-recall decision threshold of **0.40**.

*Disclaimer: This is coursework only and is not intended for official medical decisions.*
"""
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Patient Demographics & Vital Indicators")
            pregnancies = gr.Slider(0, 17, value=3, step=1, label="Pregnancies")
            glucose = gr.Slider(0, 200, value=117, step=1, label="Glucose Level (mg/dL) - Enter 0 if unknown")
            bp = gr.Slider(0, 122, value=72, step=1, label="Diastolic Blood Pressure (mm Hg) - Enter 0 if unknown")
            skin_thickness = gr.Slider(0, 99, value=23, step=1, label="Skin Fold Thickness (mm) - Enter 0 if unknown")
            insulin = gr.Slider(0, 846, value=30, step=1, label="Serum Insulin (mu U/ml) - Enter 0 if unknown")
            bmi = gr.Slider(0.0, 67.1, value=32.0, step=0.1, label="Body Mass Index (BMI) - Enter 0 if unknown")
            dpf = gr.Slider(0.078, 2.42, value=0.37, step=0.01, label="Diabetes Pedigree Function Score")
            age = gr.Slider(21, 81, value=29, step=1, label="Age (Years)")
            submit_btn = gr.Button("Evaluate Risk Status", variant="primary")

        with gr.Column():
            gr.Markdown("### Model Decision Output")
            output_html = gr.HTML(value="<div style='text-align: center; color: #777; padding: 40px;'>Adjust sliders on the left and click 'Evaluate Risk Status' to view outputs.</div>")

    submit_btn.click(
        fn=predict_diabetes_risk,
        inputs=[pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age],
        outputs=output_html
    )

demo.launch()
