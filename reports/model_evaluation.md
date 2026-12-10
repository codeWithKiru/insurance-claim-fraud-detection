# Insurance Claim Fraud Detection
## Model Evaluation Report

### 1. Project Objective
The objective is to identify potentially fraudulent insurance claims using machine learning classification models.

### 2. Dataset
- Dataset: Fraud Oracle
- Historical data period: 1994–1996
- Target variable: `FraudFound_P`
- Problem type: Imbalanced binary classification

This dataset is historical and is used for research and portfolio demonstration.

### 3. Models Evaluated
Three classification models were compared:

1. Logistic Regression
2. Random Forest
3. XGBoost

### 4. Cross-Validation Results

| Model | Mean PR-AUC | Std PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.1506 | 0.0131 |
| Random Forest | 0.2360 | 0.0394 |
| XGBoost | 0.2404 | 0.0344 |

XGBoost achieved the highest mean PR-AUC, followed closely by Random Forest.

### 5. Final XGBoost Test Results

| Metric | Result |
|---|---:|
| PR-AUC | 0.2510 |
| ROC-AUC | 0.8357 |
| Precision | 0.14 |
| Recall | 0.94 |
| F1-score | 0.24 |

**Confusion Matrix:**

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 1,798 | 1,101 |
| Actual Fraud | 12 | 173 |

### 6. Decision Threshold
A decision threshold of 0.07 was selected using validation data with a relative false-negative cost of 20 and false-positive cost of 1.

The objective was to reduce missed fraudulent claims while accounting for false alarms.

These are illustrative relative costs, not actual financial losses.

### 7. Key Findings
- XGBoost achieved the highest cross-validation PR-AUC.
- Random Forest provided a competitive benchmark.
- The final XGBoost model achieved 94% fraud recall.
- The model identified most fraudulent claims but also generated a substantial number of false positives.
- Precision and the false-positive rate require further improvement.

### 8. Limitations
- The dataset contains historical insurance claims.
- The model may not generalize to current insurance fraud patterns.
- The high false-positive count could create additional investigation workload.
- Results should not be interpreted as evidence of production readiness.
- Test-set results are exploratory because the test data was also used in earlier calibration comparisons.

### 9. Conclusion
XGBoost was selected as the final model based on its cross-validation performance and fraud detection recall.

Further improvements in precision, calibration validation, monitoring, and deployment testing are necessary before real-world use.