
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    log_loss
)

from src.feature_engineering import add_engineered_features


# 1. Load dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Recreate the original train/validation/test split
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


# 3. Load the saved model
model = joblib.load(
    "models/fraud_detection_model_v2.pkl"
)


# 4. Predict probabilities on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]


# 5. Calculate calibration metrics
brier = brier_score_loss(
    y_test,
    test_probabilities
)

logloss = log_loss(
    y_test,
    test_probabilities
)

print("\n========== MODEL CALIBRATION ANALYSIS ==========")

print(f"Test Brier Score: {brier:.4f}")
print(f"Test Log Loss: {logloss:.4f}")

print(
    f"Mean Predicted Fraud Probability: "
    f"{test_probabilities.mean():.4f}"
)

print(
    f"Actual Fraud Rate: "
    f"{y_test.mean():.4f}"
)


# 6. Generate calibration curve
actual_fraction, predicted_mean = calibration_curve(
    y_test,
    test_probabilities,
    n_bins=10,
    strategy="quantile"
)


# 7. Plot reliability diagram
plt.figure(figsize=(8, 6))

plt.plot(
    predicted_mean,
    actual_fraction,
    marker="o",
    label="XGBoost Model"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Fraud Probability")
plt.ylabel("Actual Fraud Fraction")

plt.title("Fraud Detection Model Calibration")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/calibration_curve.png",
    dpi=300
)

plt.close()


# 8. Display calibration table
calibration_table = pd.DataFrame({
    "Mean_Predicted_Probability": predicted_mean,
    "Actual_Fraud_Rate": actual_fraction
})

print("\n========== CALIBRATION TABLE ==========")
print(
    calibration_table.to_string(
        index=False,
        float_format="%.4f"
    )
)

print("\nCalibration analysis completed!")
print("Saved: reports/calibration_curve.png")
