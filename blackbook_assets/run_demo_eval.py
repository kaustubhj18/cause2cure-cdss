import joblib, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from explainability import explain_patient
from causal import DRUGS
from api import PatientInput, causal_patient_result

demo = {
    'age': 57.0, 'gender': 1, 'bmi': 26.5,
    'hba1c_v1': 7.4, 'glucose_v1': 195.0, 'bp_v1': 132.0,
    'metformin_v1': 1, 'sulfonylurea_v1': 0, 'dpp4_v1': 0, 'sglt2_v1': 0, 'insulin_v1': 0,
    'adherence': 0, 'diet': 0, 'exercise': 0
}
p = PatientInput(**demo)
model = joblib.load('models/v1/best_model.pkl')
meta = json.load(open('models/v1/metadata.json'))
features = meta['features']

# Local SHAP
expl = explain_patient(model, features, demo)
print('Demo SHAP results:')
print('Prediction:', expl['prediction'], 'Prob:', expl['predicted_probability'], 'Base:', expl['base_value'])
for item in expl['feature_contributions']:
    print(f"{item['feature']}: val={item['value']}, shap={item['shap_value']:.6f}, dir={item['direction']}")

# CATE for demo patient
print('\nDemo CATE per drug:')
for d in DRUGS:
    res = causal_patient_result(p, d)
    print(f"{d}: cate={res['patient_cate']:.6f}, prop={res['propensity']:.4f}, positivity={res['positivity_flag']}, cluster={res['cluster']}")
