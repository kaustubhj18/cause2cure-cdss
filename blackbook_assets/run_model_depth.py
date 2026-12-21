import os, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, brier_score_loss, matthews_corrcoef,
    balanced_accuracy_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve

# Load data and holdout split
df = pd.read_csv('data/diabetes_drug_effectiveness.csv')
from retrain_engine import BASELINE_FEATURES, TARGET, train_classifiers

# Reconstruct 80/20 stratified split with seed=42
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])

X_train, y_train = train_df[BASELINE_FEATURES], train_df[TARGET]
X_test, y_test = test_df[BASELINE_FEATURES], test_df[TARGET]

# Fit Logistic Regression baseline
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

# Models to evaluate
rf = joblib.load('models/v1/RandomForest.pkl')
gb = joblib.load('models/v1/GradientBoosting.pkl')

models = {'RandomForest': rf, 'GradientBoosting': gb, 'LogisticRegression': lr}

print('MODEL COMPARISON TABLE (Frozen Holdout N=840):')
print('Model | ROC-AUC | Accuracy | Precision | Recall | F1 | Specificity | Balanced Acc | MCC | Brier')
for name, m in models.items():
    y_pred = m.predict(X_test)
    y_prob = m.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)
    
    print(f'{name} | {auc:.4f} | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {spec:.4f} | {bal_acc:.4f} | {mcc:.4f} | {brier:.4f}')

# Measure Latency
# 1. Training time
t0 = time.time()
rf_benchmark, _, _, _, _ = train_classifiers(X_train, y_train, seed=42)
rf_train_time = time.time() - t0

# 2. Inference latency per patient (over 1000 single patient predictions)
single_patient_df = X_test.iloc[[0]]
t0 = time.time()
n_iter = 1000
for _ in range(n_iter):
    _ = rf.predict_proba(single_patient_df)
inference_latency_ms = ((time.time() - t0) / n_iter) * 1000.0

print(f'\nTraining Time (RF on SMOTE train set): {rf_train_time:.3f} s')
print(f'Single Patient Inference Latency: {inference_latency_ms:.3f} ms')

