
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from src.config import DATA_PATH, MODEL_DIR, RANDOM_STATE, TEST_SIZE
from src.feature_engineering import add_engineered_features


# 1. Load cleaned data
df = pd.read_csv(DATA_PATH)
df = add_engineered_features(df)

# 2. Use the exact early-stage feature list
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

# 3. Reproduce the original train/validation/test split
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# The validation split is reproduced to preserve the same workflow.
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# 4. Load the saved early-stage model and threshold
model = joblib.load(
    MODEL_DIR / "fraud_detection_model_early_stage.pkl"
)

with open(MODEL_DIR / "fraud_detection_threshold_early_stage.json") as f:
    threshold = json.load(f)["threshold"]

# 5. Predict on the test data
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# 6. Prepare demographic groups
audit_data = X_test.copy()
audit_data["Actual"] = y_test.to_numpy()
audit_data["Predicted"] = predictions

audit_data["Age_Group"] = pd.cut(
    audit_data["Age"],
    bins=[-1, 24, 34, 44, 54, 120],
    labels=["Under 25", "25-34", "35-44", "45-54", "55+"]
).astype("object")

audit_data["Age_Group"] = (
    audit_data["Age_Group"].fillna("Unknown")
)

# 7. Calculate group-level fairness metrics

def calculate_ci(successes, total, confidence=0.95):
    """Calculate an exact Clopper-Pearson confidence interval."""

    if total == 0:
        return np.nan, np.nan

    alpha = 1 - confidence

    lower = (
        0 if successes == 0
        else beta.ppf(alpha / 2, successes, total - successes + 1)
    )

    upper = (
        1 if successes == total
        else beta.ppf(1 - alpha / 2, successes + 1, total - successes)
    )

    return lower, upper


def calculate_group_metrics(data, attribute):

    results = []

    for group, subset in data.groupby(
        attribute, dropna=False, observed=True
    ):

        actual = subset["Actual"]
        predicted = subset["Predicted"]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        total = len(subset)

        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        fpr = fp / (fp + tn) if (fp + tn) else np.nan

        # Calculate 95% confidence intervals
        precision_ci = calculate_ci(tp, tp + fp)
        recall_ci = calculate_ci(tp, tp + fn)
        fpr_ci = calculate_ci(fp, fp + tn)

        results.append({
            "Attribute": attribute,
            "Group": str(group),
            "Total_Claims": total,
            "Actual_Fraud": int(actual.sum()),
            "Flagged_Claims": int(predicted.sum()),

            "Selection_Rate": predicted.mean(),

            "Fraud_Precision": precision,
            "Precision_CI_Lower": precision_ci[0],
            "Precision_CI_Upper": precision_ci[1],

            "Fraud_Recall_TPR": recall,
            "Recall_CI_Lower": recall_ci[0],
            "Recall_CI_Upper": recall_ci[1],

            "False_Positive_Rate": fpr,
            "FPR_CI_Lower": fpr_ci[0],
            "FPR_CI_Upper": fpr_ci[1],

            "Accuracy": (tp + tn) / total if total else np.nan
        })

    return results



all_results = []

for attribute in ["Sex", "Age_Group", "MaritalStatus"]:
    all_results.extend(
        calculate_group_metrics(audit_data, attribute)
    )

results_df = pd.DataFrame(all_results)

# 8. Save results
output_path = (
    MODEL_DIR.parent / "reports" / "fairness_assessment.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(output_path, index=False)

# 9. Display results
print("\n========== FAIRNESS ASSESSMENT ==========")
print("Model: Early-stage XGBoost")
print("Threshold:", threshold)
print("Test records:", len(audit_data))

print("\nGroup-level metrics:")
print(results_df.round(4).to_string(index=False))

print("\nResults saved to:", output_path)
