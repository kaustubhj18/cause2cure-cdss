# Model Evaluation Depth & Performance Artifacts

Generated during Blackbook Technical Audit on the frozen holdout ($N=840$, 20% stratified test split).

## 1. Model Comparison Table (Frozen Holdout N=840)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 | Specificity | Balanced Accuracy | MCC | Brier Score |
|---|---|---|---|---|---|---|---|---|---|
| **RandomForest (Champion)** | **0.7341** | **0.6988** | 0.5286 | **0.5502** | **0.5392** | 0.7688 | **0.6595** | 0.3157 | 0.1944 |
| **GradientBoosting** | 0.7302 | 0.7036 | 0.5373 | 0.5353 | 0.5363 | 0.7828 | 0.6591 | **0.3185** | 0.1955 |
| **LogisticRegression (Baseline)** | 0.7300 | 0.7262 | **0.6345** | 0.3420 | 0.4444 | **0.9072** | 0.6246 | 0.3076 | **0.1836** |

## 2. Latency Benchmarks
- **Training Time (RandomForest on SMOTE Balanced Set)**: 1.743 seconds
- **Inference Latency per Patient**: 26.546 ms (averaged over 1,000 requests)

