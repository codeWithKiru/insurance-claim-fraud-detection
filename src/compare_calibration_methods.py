
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.feature_engineering import add_engineered_features


# 1. Load and prepare dataset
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


# 3. Load existing trained model
model = joblib.load(
    "models/fraud_detection_model_v2.pkl"
)


# 4. Generate validation and test probabilities
val_prob = model.predict_proba(X_val)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]


# 5. Prepare probabilities for sigmoid calibration
epsilon = 1e-6

val_prob_clipped = np.clip(val_prob, epsilon, 1 - epsilon)
test_prob_clipped = np.clip(test_prob, epsilon, 1 - epsilon)

val_logits = np.log(
    val_prob_clipped / (1 - val_prob_clipped)
).reshape(-1, 1)

test_logits = np.log(
    test_prob_clipped / (1 - test_prob_clipped)
).reshape(-1, 1)


# 6. Fit sigmoid calibration using validation data
sigmoid_calibrator = LogisticRegression()

sigmoid_calibrator.fit(
    val_logits,
    y_val
)

sigmoid_test_prob = sigmoid_calibrator.predict_proba(
    test_logits
)[:, 1]


# 7. Fit isotonic calibration using validation data
isotonic_calibrator = IsotonicRegression(
    out_of_bounds="clip"
)

isotonic_calibrator.fit(
    val_prob,
    y_val
)

isotonic_test_prob = isotonic_calibrator.predict(
    test_prob
)


# 8. Compare calibration methods
results = []

experiments = {
    "Original XGBoost": test_prob,
    "Sigmoid Calibration": sigmoid_test_prob,
    "Isotonic Calibration": isotonic_test_prob
}

for name, probabilities in experiments.items():

    results.append({
        "Method": name,
        "Brier Score": brier_score_loss(
            y_test,
            probabilities
        ),
        "Log Loss": log_loss(
            y_test,
            probabilities,
            labels=[0, 1]
        ),
        "Mean Predicted Probability": probabilities.mean(),
        "Actual Fraud Rate": y_test.mean()
    })


results_df = pd.DataFrame(results)

print("\n========== CALIBRATION COMPARISON ==========")

print(
    results_df.to_string(
        index=False,
        float_format="%.4f"
    )
)


# 9. Generate calibration curves
plt.figure(figsize=(9, 7))

for name, probabilities in experiments.items():

    actual_fraction = []
    predicted_mean = []

    from sklearn.calibration import calibration_curve

    actual_fraction, predicted_mean = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        predicted_mean,
        actual_fraction,
        marker="o",
        label=name
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Fraud Probability")
plt.ylabel("Actual Fraud Fraction")

plt.title("Comparison of Probability Calibration Methods")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/calibration_comparison.png",
    dpi=300
)

plt.close()


print("\nCalibration comparison completed!")
print("Saved: reports/calibration_comparison.png")
