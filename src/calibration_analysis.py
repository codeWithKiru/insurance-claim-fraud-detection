
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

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


# 3. Load saved model and calibrator
model = joblib.load(
    "models/fraud_detection_model_v2.pkl"
)

calibrator = joblib.load(
    "models/fraud_probability_calibrator.pkl"
)


# 4. Generate raw test probabilities
raw_probabilities = model.predict_proba(X_test)[:, 1]


# 5. Apply saved calibrator
clipped = np.clip(raw_probabilities, 1e-6, 1 - 1e-6)

logits = np.log(
    clipped / (1 - clipped)
).reshape(-1, 1)

calibrated_probabilities = calibrator.predict_proba(
    logits
)[:, 1]


# 6. Calculate evaluation metrics
results = {
    "Raw XGBoost": {
        "Brier Score": brier_score_loss(
            y_test, raw_probabilities
        ),
        "Log Loss": log_loss(
            y_test, raw_probabilities
        ),
        "Mean Probability": raw_probabilities.mean()
    },
    "Calibrated XGBoost": {
        "Brier Score": brier_score_loss(
            y_test, calibrated_probabilities
        ),
        "Log Loss": log_loss(
            y_test, calibrated_probabilities
        ),
        "Mean Probability": calibrated_probabilities.mean()
    }
}

print("\n========== CALIBRATION EVALUATION ==========")

for name, metrics in results.items():
    print(f"\n{name}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

print(f"\nActual Fraud Rate: {y_test.mean():.4f}")


# 7. Generate calibration curves
raw_actual, raw_predicted = calibration_curve(
    y_test,
    raw_probabilities,
    n_bins=10,
    strategy="quantile"
)

cal_actual, cal_predicted = calibration_curve(
    y_test,
    calibrated_probabilities,
    n_bins=10,
    strategy="quantile"
)


# 8. Plot comparison
plt.figure(figsize=(9, 7))

plt.plot(
    raw_predicted,
    raw_actual,
    marker="o",
    label="Raw XGBoost"
)

plt.plot(
    cal_predicted,
    cal_actual,
    marker="s",
    label="Calibrated XGBoost"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Fraud Probability")
plt.ylabel("Actual Fraud Fraction")

plt.title("Raw vs Calibrated Model Reliability")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/calibration_comparison.png",
    dpi=300
)

plt.close()


# 9. Save calibration comparison table
calibration_table = pd.DataFrame({
    "Raw_Mean_Predicted": raw_predicted,
    "Raw_Actual_Fraud_Rate": raw_actual,
    "Calibrated_Mean_Predicted": cal_predicted,
    "Calibrated_Actual_Fraud_Rate": cal_actual
})

print("\n========== CALIBRATION TABLE ==========")
print(calibration_table.to_string(
    index=False,
    float_format="%.4f"
))

print("\nCalibration evaluation completed!")
print("Saved: reports/calibration_comparison.png")
