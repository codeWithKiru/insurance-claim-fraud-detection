
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.feature_engineering import add_engineered_features


# Load cleaned dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")

# Apply the same feature engineering used during training
df = add_engineered_features(df)

# Separate features and target
X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# Recreate the original 60/20/20 split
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


# Load the saved model
model = joblib.load("models/fraud_detection_model_v2.pkl")

# Generate probabilities on validation data
y_val_prob = model.predict_proba(X_val)[:, 1]


# Relative business cost assumptions
FN_COST = 20
FP_COST = 1

# Thresholds to compare
thresholds = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]

results = []

for threshold in thresholds:

    y_pred = (y_val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "Relative Cost": (fn * FN_COST) + (fp * FP_COST)
    })


results_df = pd.DataFrame(results)

print("\n========== VALIDATION THRESHOLD SENSITIVITY ==========")
print(
    results_df.to_string(
        index=False,
        formatters={
            "Precision": "{:.3f}".format,
            "Recall": "{:.3f}".format,
            "F1 Score": "{:.3f}".format
        }
    )
)
