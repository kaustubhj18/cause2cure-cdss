# Fairness & Subgroup Disparity Audit Report

**Evaluation Split**: 840-Patient Frozen Holdout (20% Stratified Test Split, seed=42)  
**Evaluated Model**: Active Champion `RandomForestClassifier` (`models/v1/best_model.pkl`)  
**Target Variable**: `treatment_effectiveness` (0 = Effective, 1 = Not Effective; evaluation framed for Class 1)

---

## 1. Subgroup Analysis by Gender

| Subgroup | Sample Size ($n$) | ROC-AUC | Precision | Recall (TPR) | Selection Rate ($\hat{P}(Y=1)$) |
|---|---|---|---|---|---|
| **Female ($0$)** | 420 | **0.7384** | **0.5519** | **0.5986** | 0.3667 |
| **Male ($1$)** | 420 | **0.7293** | 0.5000 | 0.4961 | 0.3000 |

### Disparity Metrics:
* **True Positive Rate (TPR) Difference (Equal Opportunity Violation)**: $|0.5986 - 0.4961| = \mathbf{0.1025}$ ($10.25\%$)
* **Selection Rate Difference (Demographic Parity Violation)**: $|0.3667 - 0.3000| = \mathbf{0.0667}$ ($6.67\%$)
* **Disparate Impact Ratio**: $0.3000 / 0.3667 = \mathbf{0.8182}$ (Above the standard 80% four-fifths rule threshold).

---

## 2. Subgroup Analysis by Age Band

| Age Band | Sample Size ($n$) | ROC-AUC | Precision | Recall (TPR) | Selection Rate ($\hat{P}(Y=1)$) |
|---|---|---|---|---|---|
| **Younger ($<45$)** | 156 | **0.6149** | 0.4677 | 0.4833 | 0.3974 |
| **Middle-Aged ($45-60$)** | 478 | **0.7421** | 0.5346 | 0.5629 | 0.3326 |
| **Older ($\ge 60$)** | 206 | **0.7891** | **0.5763** | **0.5862** | 0.2864 |

### Disparity Metrics:
* **Max TPR Difference across Age Bands**: $0.5862 - 0.4833 = \mathbf{0.1029}$ ($10.29\%$)
* **Max Demographic Parity Difference across Age Bands**: $0.3974 - 0.2864 = \mathbf{0.1110}$ ($11.10\%$)
* **Observation**: Predictive performance increases with age (ROC-AUC 0.6149 $\to$ 0.7891) as older patients exhibit stronger clinical signals in baseline glycemic and metabolic degradation.

