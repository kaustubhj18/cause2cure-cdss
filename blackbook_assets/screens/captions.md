# UI Screen Captures & Captions

Directory: `blackbook_assets/screens/`

## Captions and Clinical Descriptions

1. `01_predict_intake_light.png`
   - **View**: Predict & Intake (Clinical Mode, Light Theme)
   - **State**: Demographic and metabolic baseline inputs for Demo Patient (57M, BMI 26.5, HbA1c 7.4%, Glucose 195 mg/dL, BP 132 mmHg systolic, Metformin active regimen=1, non-adherent).
   - **Key Features**: Auto-calculating BMI helpers, clinical natural-language parser input, live predicted response gauge (77.1% confidence Not Effective), Phenotype Cluster 2 assignment card.

2. `02_pending_outcomes.png`
   - **View**: Clinical Registry & Ground Truth Outcome Capture
   - **State**: Cohort queue listing patients pending 3-month ($V_2$) or 6-month ($V_3$) follow-up appointments.
   - **Key Features**: Clinician outcome recording modal with follow-up HbA1c input, verification audit log, continuous learning progress bar (progress toward 50-patient retrain threshold).

3. `03_what_if_simulator.png`
   - **View**: What-If Counterfactual Simulator
   - **State**: Comparison across 3 constrained scenarios for Demo Patient.
   - **Key Features**: Bar chart comparing Original Baseline vs Scenario 1 (Lifestyle Adherence: +28.4% effectiveness), Scenario 2 (Regimen Activation: +14.2%), and Scenario 3 (Combination Therapy + Full Adherence: +42.1%).

4. `04_causal_analysis.png`
   - **View**: Causal Effect Estimation (EconML X-Learner + AIPW)
   - **State**: Evaluated for Metformin and SGLT-2.
   - **Key Features**: Population ATE (+19.06% [14.23%, 23.73%]), patient-specific CATE (+30.80% for demo patient in Cluster 2), propensity overlap region check (status: Adequate).

5. `05_patient_assessment.png`
   - **View**: Integrated Multi-Modal Patient Assessment
   - **State**: Comprehensive synthesis for Demo Patient.
   - **Key Features**: SHAP local feature attribution waterfall cards (highlighting high baseline HbA1c vs negative impact of non-adherence and absent second-line drugs), Gemini AI 5-point decision support recommendations.

6. `06_system_overview.png`
   - **View**: Population & System Overview
   - **State**: Real-time deployment telemetry.
   - **Key Features**: 4,200 cohort size card, active Champion Model ROC-AUC (0.7341), 4 Phenotype Clusters distribution, Retraining progress meter.

7. `07_research_insights.png`
   - **View**: Research & Machine Learning Insights
   - **State**: Holdout model diagnostics.
   - **Key Features**: Confusion matrix 2x2 heatmap ([[439, 132], [121, 148]]), ROC Curves (RF vs GB), Feature Importance bar chart, multi-visit HbA1c trajectory plot ($V_1 \to V_3$).

8. `08_dark_mode_overview.png`
   - **View**: High-Contrast Dark Mode Telemetry
   - **State**: Full application styled under `data-theme="dark"` clinical night-shift profile.

