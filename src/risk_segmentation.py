
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import add_engineered_features


# 1. Load dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Recreate original data split
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)


# 3. Load saved XGBoost model
model = joblib.load(
    "models/fraud_detection_model_v2.pkl"
)


# 4. Generate validation and test probabilities
val_prob = model.predict_proba(X_val)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]


# 5. Fit sigmoid calibrator using validation data
epsilon = 1e-6

val_clipped = np.clip(val_prob, epsilon, 1 - epsilon)
test_clipped = np.clip(test_prob, epsilon, 1 - epsilon)

val_logits = np.log(
    val_clipped / (1 - val_clipped)
).reshape(-1, 1)

test_logits = np.log(
    test_clipped / (1 - test_clipped)
).reshape(-1, 1)

calibrator = LogisticRegression()

calibrator.fit(val_logits, y_val)

val_calibrated = calibrator.predict_proba(
    val_logits
)[:, 1]

test_calibrated = calibrator.predict_proba(
    test_logits
)[:, 1]


# 6. Establish risk boundaries using validation data only
low_boundary = val_calibrated.quantile(0.50) if isinstance(
    val_calibrated, pd.Series
) else np.quantile(val_calibrated, 0.50)

medium_boundary = np.quantile(val_calibrated, 0.80)
high_boundary = np.quantile(val_calibrated, 0.95)

print("\n========== RISK BAND BOUNDARIES ==========")

print(f"Low / Medium: {low_boundary:.4f}")
print(f"Medium / High: {medium_boundary:.4f}")
print(f"High / Very High: {high_boundary:.4f}")


# 7. Assign risk categories to test claims
def assign_risk_band(probability):

    if probability <= low_boundary:
        return "Low Risk"

    elif probability <= medium_boundary:
        return "Medium Risk"

    elif probability <= high_boundary:
        return "High Risk"

    else:
        return "Very High Risk"


test_results = pd.DataFrame({
    "Actual_Fraud": y_test.to_numpy(),
    "Fraud_Probability": test_calibrated
})

test_results["Risk_Category"] = (
    test_results["Fraud_Probability"].apply(assign_risk_band)
)


# 8. Summarize test results by risk category
risk_summary = (
    test_results.groupby("Risk_Category", observed=False)
    .agg(
        Claim_Count=("Actual_Fraud", "count"),
        Fraud_Count=("Actual_Fraud", "sum"),
        Average_Fraud_Probability=("Fraud_Probability", "mean"),
        Actual_Fraud_Rate=("Actual_Fraud", "mean")
    )
)

risk_summary["Claim_Percentage"] = (
    risk_summary["Claim_Count"] /
    len(test_results) * 100
)

risk_summary["Actual_Fraud_Rate"] *= 100
risk_summary["Average_Fraud_Probability"] *= 100

risk_order = [
    "Low Risk",
    "Medium Risk",
    "High Risk",
    "Very High Risk"
]

risk_summary = risk_summary.reindex(risk_order)

print("\n========== TEST RISK SEGMENTATION ==========")

print(
    risk_summary.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)


# 9. Save test predictions
test_results.to_csv(
    "reports/risk_segmentation_test.csv",
    index=False
)

print("\nRisk segmentation completed!")
print("Saved: reports/risk_segmentation_test.csv")
