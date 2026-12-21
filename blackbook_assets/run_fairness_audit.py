import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from retrain_engine import BASELINE_FEATURES, TARGET

df = pd.read_csv('data/diabetes_drug_effectiveness.csv')
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])

rf = joblib.load('models/v1/RandomForest.pkl')

test_df['y_pred'] = rf.predict(test_df[BASELINE_FEATURES])
test_df['y_prob'] = rf.predict_proba(test_df[BASELINE_FEATURES])[:, 1]

# Fairness metrics definition
# selection_rate = P(y_pred == 1)
# TPR = recall = P(y_pred == 1 | y_true == 1)

def evaluate_subgroups(sub_col, bins=None, labels=None):
    if bins:
        test_df['group'] = pd.cut(test_df[sub_col], bins=bins, labels=labels)
    else:
        test_df['group'] = test_df[sub_col].map({0: 'Female', 1: 'Male'} if sub_col == 'gender' else str)
    
    records = []
    for g, grp in test_df.groupby('group'):
        n = len(grp)
        y_true = grp[TARGET]
        y_pred = grp['y_pred']
        y_prob = grp['y_prob']
        
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        sel_rate = float((y_pred == 1).mean())
        
        records.append({
            'group': str(g), 'n': n, 'auc': auc, 'prec': prec, 'rec': rec, 'selection_rate': sel_rate
        })
    return pd.DataFrame(records)

print('--- GENDER FAIRNESS AUDIT (Frozen Holdout N=840) ---')
df_gender = evaluate_subgroups('gender')
print(df_gender.to_string(index=False))
tpr_diff_gender = abs(df_gender.loc[df_gender['group']=='Female', 'rec'].values[0] - df_gender.loc[df_gender['group']=='Male', 'rec'].values[0])
dp_diff_gender = abs(df_gender.loc[df_gender['group']=='Female', 'selection_rate'].values[0] - df_gender.loc[df_gender['group']=='Male', 'selection_rate'].values[0])
print(f'Gender TPR difference (Equal Opportunity): {tpr_diff_gender:.4f}')
print(f'Gender Selection Rate difference (Demographic Parity): {dp_diff_gender:.4f}')

print('\n--- AGE BAND FAIRNESS AUDIT (Frozen Holdout N=840) ---')
# Bins: <45, 45-60, >=60
df_age = evaluate_subgroups('age', bins=[0, 45, 60, 120], labels=['<45', '45-60', '>=60'])
print(df_age.to_string(index=False))
tpr_diff_age = df_age['rec'].max() - df_age['rec'].min()
dp_diff_age = df_age['selection_rate'].max() - df_age['selection_rate'].min()
print(f'Age Max TPR difference: {tpr_diff_age:.4f}')
print(f'Age Max Demographic Parity difference: {dp_diff_age:.4f}')

