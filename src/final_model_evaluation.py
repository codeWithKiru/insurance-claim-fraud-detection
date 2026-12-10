
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score
)

from src.config import (
    DATA_PATH,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST
)

from src.feature_engineering import add_engineered_features


# --------------------------------------------------
# 1. Load and prepare the dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
df = add_engineered_features(df)

features = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make",
    "AccidentArea", "MonthClaimed", "DayOfWeekClaimed",
    "WeekOfMonthClaimed", "Sex", "MaritalStatus", "Age",
    "PolicyType", "VehicleCategory", "VehiclePrice",
    "Deductible", "DriverRating", "Days_Policy_Accident",
    "Days_Policy_Claim", "PastNumberOfClaims",
    "AgeOfVehicle", "AgeOfPolicyHolder",
    "AddressChange_Claim", "NumberOfCars", "Year",
    "BasePolicy", "Policy_Vehicle_Combination"
]

X = df[features].copy()
y = df["FraudFound_P"]

# Reproduce the original test split
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# --------------------------------------------------
# 2. Load saved model and threshold
# --------------------------------------------------

model = joblib.load(
    MODEL_DIR / "fraud_detection_model_early_stage.pkl"
)

with open(
    MODEL_DIR / "fraud_detection_threshold_early_stage.json"
) as file:
    threshold = json.load(file)["threshold"]


# --------------------------------------------------
# 3. Generate predictions
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)


# --------------------------------------------------
# 4. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

pr_auc = average_precision_score(y_test, probabilities)
roc_auc = roc_auc_score(y_test, probabilities)

balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

fraud_rate = y_test.mean()
flagged_rate = predictions.mean()

relative_cost = (
    fn * FALSE_NEGATIVE_COST
    + fp * FALSE_POSITIVE_COST
)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

metrics = {
    "Model": "Early-stage XGBoost",
    "Dataset": "Fraud Oracle (1994-1996)",
    "Test_Records": len(y_test),
    "Decision_Threshold": threshold,
    "Fraud_Prevalence": fraud_rate,
    "Flagged_Claim_Rate": flagged_rate,
    "Accuracy": accuracy,
    "Balanced_Accuracy": balanced_accuracy,
    "Fraud_Precision": precision,
    "Fraud_Recall": recall,
    "Fraud_F1_Score": f1,
    "PR_AUC": pr_auc,
    "ROC_AUC": roc_auc,
    "Specificity": specificity,
    "True_Negatives": int(tn),
    "False_Positives": int(fp),
    "False_Negatives": int(fn),
    "True_Positives": int(tp),
    "Relative_Business_Cost": int(relative_cost)
}

print("\n========== FINAL MODEL EVALUATION ==========")

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")


# --------------------------------------------------
# 6. Save machine-readable results
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

with open(
    REPORT_DIR / "final_model_metrics.json", "w"
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 7. Generate final Markdown report
# --------------------------------------------------

report = f"""
# Final Model Evaluation

## Model information

- Model: Early-stage XGBoost
- Dataset: Fraud Oracle (1994-1996)
- Test records: {len(y_test)}
- Decision threshold: {threshold:.2f}
- Fraud prevalence: {fraud_rate:.2%}

## Performance metrics

| Metric | Result |
|---|---:|
| Accuracy | {accuracy:.4f} |
| Balanced Accuracy | {balanced_accuracy:.4f} |
| Fraud Precision | {precision:.4f} |
| Fraud Recall | {recall:.4f} |
| Fraud F1-score | {f1:.4f} |
| PR-AUC | {pr_auc:.4f} |
| ROC-AUC | {roc_auc:.4f} |
| Specificity | {specificity:.4f} |

## Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | {tn} | {fp} |
| Actual Fraud | {fn} | {tp} |

## Operational metrics

- Percentage of claims flagged: {flagged_rate:.2%}
- Relative business cost: {relative_cost}
- False-negative cost assumption: {FALSE_NEGATIVE_COST}
- False-positive cost assumption: {FALSE_POSITIVE_COST}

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
"""

with open(
    REPORT_DIR / "final_model_evaluation.md", "w"
) as file:
    file.write(report)

print("\nFinal reports saved:")
print("reports/final_model_metrics.json")
print("reports/final_model_evaluation.md")
