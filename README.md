# Cause2Cure CDSS — Clinical Decision Support System
### Type 2 Diabetes Drug Effectiveness Prediction

A research prototype for Type 2 diabetes treatment-effectiveness analysis. It combines predictive modeling, SHAP explanations, causal estimates, and a FastAPI dashboard. It is not a prescribing system and has not been clinically validated.

---

## 🏗️ System Architecture

```
cause2cure-cdss/
├── data/
│   └── diabetes_drug_effectiveness.csv # local input; not committed
├── models/
│   ├── best_model.pkl        # Best trained classifier (Random Forest)
│   ├── RandomForest.pkl
│   ├── GradientBoosting.pkl
│   ├── kmeans.pkl            # KMeans clustering (k=4)
│   ├── cluster_scaler.pkl    # KMeans feature scaler (6 clustering features)
│   ├── scaler.pkl            # Legacy, unused by predictive inference
│   ├── metadata.json         # Model metrics, feature importance, cluster info
│   └── plots/                # All generated charts
├── train_models.py           # Complete ML training pipeline
├── api.py                    # FastAPI backend (6 endpoints)
├── dashboard.html            # React-powered frontend dashboard
├── requirements.txt
└── seed_db.py                # Seed the local SQLite database
```

`data/`, `models/`, `.env`, and SQLite databases are intentionally ignored. The source code and training scripts are committed; the dataset and generated artifacts must be supplied or regenerated locally.

---

## 🚀 Quick Start (Local)

From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Windows cmd:        venv\Scripts\activate.bat
# macOS/Linux:        source venv/bin/activate
python -m pip install -r requirements.txt
```

Place the approved local dataset at `data/diabetes_drug_effectiveness.csv`. It must contain the columns used by `train_models.py` and `seed_db.py`; no patient-level dataset is included in this repository.

Generate the local artifacts and database:

```bash
python train_models.py
python train_causal.py
python seed_db.py
```

Start the API:

```bash
python api.py
```

The API listens on `http://localhost:8001`. Open `dashboard.html` directly in a browser, or use the API documentation at `http://localhost:8001/docs`. Set `GEMINI_API_KEY` in a local `.env` file to enable AI-assisted recommendations; never commit that file. The dashboard login is demonstration-only client-side UI and is not authentication for deployment.

---

## 🤖 ML Pipeline

### Feature Set (Baseline V1 Only — as per clinical constraint)
| Feature | Type | Description |
|---|---|---|
| age | Numeric | Patient age |
| gender | Binary | 0=Female, 1=Male |
| bmi | Numeric | Body Mass Index |
| hba1c_v1 | Numeric | Glycated haemoglobin (%) |
| glucose_v1 | Numeric | Fasting blood glucose (mg/dL) |
| bp_v1 | Numeric | Systolic blood pressure |
| metformin_v1 | Regimen state (0–3) | 0 absent; non-zero indicates baseline presence, not dose |
| sulfonylurea_v1 | Regimen state (0–3) | 0 absent; non-zero indicates baseline presence, not dose |
| dpp4_v1 | Regimen state (0–3) | 0 absent; non-zero indicates baseline presence, not dose |
| sglt2_v1 | Regimen state (0–3) | 0 absent; non-zero indicates baseline presence, not dose |
| insulin_v1 | Regimen state (0–3) | 0 absent; non-zero indicates baseline presence, not dose |
| adherence | Binary | Treatment adherence |
| diet | Binary | Dietary compliance |
| exercise | Binary | Exercise compliance |

### Models & Performance
| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Random Forest (200 trees) | 69.9% | 0.539 | **0.734** |
| Gradient Boosting (200 trees) | 70.4% | 0.536 | 0.730 |

### Imbalance Handling
- SMOTE (Synthetic Minority Over-sampling Technique)
- Pre-SMOTE: 2854 effective / 1346 not effective
- Post-SMOTE: Balanced training set of 4566 samples

### Top Features (Random Forest)
1. HbA1c V1 (20.4%) — most predictive baseline marker
2. Metformin V1 (11.3%) — dosage intensity
3. Adherence (9.2%) — behavioural factor
4. Diet (7.3%)
5. Blood Pressure V1 (6.6%)

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Predict drug effectiveness from baseline |
| POST | `/counterfactual` | Generate 3 what-if scenarios |
| GET | `/clusters` | Cluster summary statistics |
| GET | `/insights` | Model metrics & feature importance |
| GET | `/plot/{name}` | Fetch pre-generated plots as base64 |
| GET | `/` | Health check |
| POST | `/explain` | SHAP explanation for the saved predictive model |
| POST | `/causal/ate` | Baseline-adjusted AIPW add-on ATE for one drug |
| POST | `/causal/cate` | EconML X-Learner conditional add-on estimate |
| POST | `/causal/counterfactual` | Conditional causal contrast for one treatment-state alternative |
| POST | `/causal/recommendation` | Structured, non-ranked causal evidence candidates |
| GET | `/causal/summary` | Machine-readable causal metadata |
| GET | `/causal/refutation` | DoWhy placebo/common-cause/subset refutation outputs |

## Explainability and causal layer

- **SHAP** uses TreeExplainer for the saved best predictive model. It explains prediction contributions and does not establish causality.
- **ATE** uses five-fold cross-fitted AIPW/doubly robust estimation with bootstrap confidence intervals.
- **CATE** uses one EconML X-Learner per drug across the full dataset; it is not trained separately inside KMeans clusters.
- Each drug treatment is binary baseline presence (`drug_v1 > 0`), estimating an **add-on effect** while adjusting for other baseline drug presence and baseline patient covariates.
- `hba1c_v2/v3`, `glucose_v2/v3`, `bp_v2/v3`, and all drug v2/v3 fields are excluded as downstream variables.
- Causal artifacts and metadata are saved under `models/causal/`.

## Limitations

The dataset is synthetic and its generation process is unverified. Causal estimates rely on consistency, exchangeability/no unmeasured confounding, and positivity. About 90.1% of patients have multiple drugs, so estimates are add-on effects. Regimen codes 0/1/2/3 are not doses. Insulin has fewer treated observations. Conditional causal counterfactuals are estimates for similar patients, not ground-truth individual outcomes. This is a research clinical decision-support prototype, not a prescribing system.

## Testing

```bash
pytest -q
```

### Example: POST /predict
```json
{
  "age": 57, "gender": 1, "bmi": 26.5,
  "hba1c_v1": 7.4, "glucose_v1": 195, "bp_v1": 132,
  "metformin_v1": 1, "sulfonylurea_v1": 1,
  "dpp4_v1": 1, "sglt2_v1": 0, "insulin_v1": 0,
  "adherence": 0, "diet": 0, "exercise": 0
}
```

---

## 📊 Dashboard Features

### 1. Login Page
- Demonstration-only client-side login

### 2. Prediction Page
- Full baseline patient form (V1 only)
- Live FastAPI prediction with confidence score
- Cluster assignment with group profile
- Risk indicator summary

### 3. Counterfactual (What-if) Analysis
- 3 evidence-based scenarios:
  - Scenario 1: Improve lifestyle adherence
  - Scenario 2: Increase medication intensity
  - Scenario 3: Combination therapy
- Visual delta comparison chart
- Clinical recommendations per scenario
- These are predictive what-if probabilities, not causal treatment effects

### 4. Research Insights
- Feature importance bar chart
- Model comparison table
- Cluster doughnut chart
- HbA1c trend line chart (V1→V3 by outcome)
- Detailed cluster profiles

---

## 🔬 Patient Clusters (KMeans, k=4)

| Cluster | Profile | Size | Effectiveness |
|---|---|---|---|
| 0 | Young, Low-HbA1c, Non-Adherent | 925 | 57.1% |
| 1 | Young, Low-HbA1c, Adherent | 1326 | 68.2% |
| 2 | Older, High-HbA1c, Non-Adherent | 820 | 65.2% |
| 3 | Older, High-HbA1c, Adherent | 1129 | 78.6% |

---

## 🚢 Deployment

### Backend (local)
```bash
python api.py  # runs on 0.0.0.0:8001
```

### Frontend (Vercel)
1. Create GitHub repository
2. Push `dashboard.html`
3. Import to Vercel — deploys instantly as static site
4. Update `API` constant in dashboard.html to your backend URL

### Backend public URL (ngrok for demo)
```bash
pip install ngrok
ngrok http 8001
# Copy https URL → update API constant in dashboard.html
```

---

## 📝 Citation / Research Use

**Dataset:** 4,200 synthetic Type 2 Diabetes patient records with multi-visit longitudinal data  
**Models:** Scikit-learn RandomForestClassifier, GradientBoostingClassifier  
**Imbalance:** imbalanced-learn SMOTE  
**Frontend:** React 18, Chart.js 4  
**Backend:** FastAPI, Uvicorn  

---

*Cause2Cure CDSS — Research prototype. Not for clinical deployment without independent validation.*
