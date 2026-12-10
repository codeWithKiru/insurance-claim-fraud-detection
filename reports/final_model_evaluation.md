
# Final Model Evaluation

## Model information

- Model: Early-stage XGBoost
- Dataset: Fraud Oracle (1994-1996)
- Test records: 3084
- Decision threshold: 0.33
- Fraud prevalence: 6.00%

## Performance metrics

| Metric | Result |
|---|---:|
| Accuracy | 0.5126 |
| Balanced Accuracy | 0.6750 |
| Fraud Precision | 0.0972 |
| Fraud Recall | 0.8595 |
| Fraud F1-score | 0.1746 |
| PR-AUC | 0.1521 |
| ROC-AUC | 0.7528 |
| Specificity | 0.4905 |

## Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 1422 | 1477 |
| Actual Fraud | 26 | 159 |

## Operational metrics

- Percentage of claims flagged: 53.05%
- Relative business cost: 1997
- False-negative cost assumption: 20
- False-positive cost assumption: 1

The business cost is a relative scenario measure, not an actual
financial amount.

## Dataset limitations

The dataset contains historical insurance claims from 1994-1996.
Results should not be assumed to represent current insurance
fraud patterns.

The model is intended to prioritise claims for human investigation,
not make final fraud decisions.

These results represent the existing held-out test split and
should not be treated as independent external validation.
