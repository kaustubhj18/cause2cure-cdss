import joblib, json, sys, pandas as pd, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from explainability import explain_patient

demo = {
    'age': 57.0, 'gender': 1, 'bmi': 26.5,
    'hba1c_v1': 7.4, 'glucose_v1': 195.0, 'bp_v1': 132.0,
    'metformin_v1': 1, 'sulfonylurea_v1': 0, 'dpp4_v1': 0, 'sglt2_v1': 0, 'insulin_v1': 0,
    'adherence': 0, 'diet': 0, 'exercise': 0
}

model = joblib.load('models/v1/best_model.pkl')
meta = json.load(open('models/v1/metadata.json'))
features = meta['features']

print("--- PARTIAL DEPENDENCE & SHAP: metformin_v1 = 0, 1, 2, 3 ---")
print("metformin_v1 | P(Effective) [0] | P(Not Effective) [1] | Predicted | Metformin SHAP (Class 0) | Direction")
for val in [0, 1, 2, 3]:
    p_data = demo.copy()
    p_data['metformin_v1'] = val
    
    df_row = pd.DataFrame([[p_data[col] for col in features]], columns=features)
    probs = model.predict_proba(df_row)[0]
    pred_label = int(model.predict(df_row)[0])
    
    expl = explain_patient(model, features, p_data)
    met_shap = [item for item in expl['feature_contributions'] if item['feature'] == 'metformin_v1'][0]
    
    print(f"{val}            | {probs[0]*100:6.2f}%         | {probs[1]*100:10.2f}%        | {pred_label}         | {met_shap['shap_value']:+12.6f}           | {met_shap['direction']}")

