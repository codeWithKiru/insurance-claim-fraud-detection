
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score
)

from src.feature_engineering import add_engineered_features
from src.config import (
    DATA_PATH,
    MODEL_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST
)


# 1. Load and prepare dataset
df = pd.read_csv(DATA_PATH)
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Recreate original test split
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_temp
)


# 3. Load saved model and threshold
model = joblib.load(
    MODEL_DIR / "fraud_detection_model_v2.pkl"
)

import json

with open(MODEL_DIR / "fraud_detection_threshold.json", "r") as file:
    threshold = json.load(file)["threshold"]


# 4. Generate test predictions
probabilities = model.predict_proba(X_test)[:, 1]

model_predictions = (probabilities >= threshold).astype(int)

# Baseline 1: Flag no claims
flag_none_predictions = np.zeros(len(y_test), dtype=int)

# Baseline 2: Flag all claims
flag_all_predictions = np.ones(len(y_test), dtype=int)


# 5. Define evaluation function
def evaluate_strategy(name, actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    return {
        "Strategy": name,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "Precision": precision,
        "Recall": recall,
        "Total Cost": total_cost
    }


# 6. Evaluate all strategies
results = [
    evaluate_strategy(
        "Flag None",
        y_test,
        flag_none_predictions
    ),
    evaluate_strategy(
        "Flag All",
        y_test,
        flag_all_predictions
    ),
    evaluate_strategy(
        "XGBoost",
        y_test,
        model_predictions
    )
]

results_df = pd.DataFrame(results)


# 7. Calculate cost savings
flag_all_cost = results_df.loc[
    results_df["Strategy"] == "Flag All",
    "Total Cost"
].iloc[0]

flag_none_cost = results_df.loc[
    results_df["Strategy"] == "Flag None",
    "Total Cost"
].iloc[0]

results_df["Savings vs Flag All (%)"] = (
    (flag_all_cost - results_df["Total Cost"])
    / flag_all_cost
) * 100

results_df["Savings vs Flag None (%)"] = (
    (flag_none_cost - results_df["Total Cost"])
    / flag_none_cost
) * 100


# 8. Display results
print("\n========== BUSINESS COST EVALUATION ==========")

print("Raw decision threshold:", threshold)
print("False negative cost:", FALSE_NEGATIVE_COST)
print("False positive cost:", FALSE_POSITIVE_COST)
print("Test records:", len(y_test))
print("Actual fraud cases:", int(y_test.sum()))

print("\n", results_df.to_string(
    index=False,
    float_format="%.4f"
))


# 9. Save report
output_path = "reports/business_cost_evaluation.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("\nEvaluation completed!")
print("Saved:", output_path)
