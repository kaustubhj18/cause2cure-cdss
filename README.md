# Cause2Cure CDSS

Cause2Cure is an explainable clinical decision-support research prototype for analyzing Type 2 diabetes treatment effectiveness.

It combines:

- Predictive modeling with Random Forest, Gradient Boosting, SMOTE, and KMeans clustering
- SHAP explanations for individual predictions
- Causal analysis using cross-fitted AIPW and EconML X-Learner estimates
- A FastAPI backend, SQLite persistence, and a React/Chart.js dashboard

> Built with synthetic data for research and demonstration. It is not a prescribing system and has not been clinically validated.

## Pipeline overview

![Cause2Cure causal and explainability pipeline](blackbook_assets/cause2cure_pipeline.png)

## Why it is interesting

This project separates three different questions instead of treating them as one:

1. What does the predictive model estimate?
2. Which features influenced that prediction?
3. What does the causal analysis estimate for a treatment option?

The dashboard presents these outputs as decision-support evidence, not medical advice.

## Project structure

```text
src/                 FastAPI backend, causal layer, SHAP, database, model registry
scripts/             Training, causal-artifact, database, and cleanup scripts
frontend/            Dashboard HTML and JSX source
tests/               API, recommendation, and continuous-learning tests
blackbook_assets/    Evaluation reports, plots, and supporting scripts
```

## Local setup

From the repository root:

```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Place the approved local dataset at:

```text
data/diabetes_drug_effectiveness.csv
```

Generate the local model artifacts and database:

```bash
python -m scripts.train_models
python -m scripts.train_causal
python -m scripts.seed_db
```

Start the API:

```bash
python -m src.api
```

Open the dashboard at `frontend/dashboard.html` or the API docs at `http://localhost:8001/docs`.

For AI-assisted review points, copy `.env.example` to `.env` and add `GEMINI_API_KEY`. Never commit `.env`.

## Testing

```bash
pytest -q
```

Current test suite: 40 tests covering prediction, explainability, causal endpoints, recommendations, persistence, retraining, rollback, and failure handling.

## Technical notes

- Training uses baseline V1 features; downstream V2/V3 fields are excluded from predictive and causal inputs.
- Treatment variables represent baseline drug presence, not dosage or clinical superiority.
- Reported model metrics are from synthetic data and should not be interpreted as clinical performance.
- The dashboard login is demonstration-only client-side UI, not production authentication.
