
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from src.feature_engineering import add_engineered_features
from src.config import (
    DATA_PATH,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    TEST_SIZE
)


# 1. Load and prepare dataset
df = pd.read_csv(DATA_PATH)
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Separate development and test data
X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Test data remains untouched.


# 3. Load existing tuned model
saved_model = joblib.load(
    MODEL_DIR / "fraud_detection_model_v2.pkl"
)

preprocessor_template = saved_model.named_steps["preprocessor"]
classifier_template = saved_model.named_steps["classifier"]

print("Loaded existing tuned XGBoost pipeline.")


# 4. Generate repeated out-of-fold predictions
number_of_folds = 5
number_of_repeats = 5

oof_predictions = np.zeros(
    (len(X_development), number_of_repeats)
)

for repeat in range(number_of_repeats):

    print(f"\nRepeat {repeat + 1}/{number_of_repeats}")

    cv = StratifiedKFold(
        n_splits=number_of_folds,
        shuffle=True,
        random_state=RANDOM_STATE + repeat
    )

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_development, y_development)
    ):

        X_train = X_development.iloc[train_idx]
        X_val = X_development.iloc[val_idx]

        y_train = y_development.iloc[train_idx]

        preprocessor = clone(preprocessor_template)
        classifier = clone(classifier_template)

        # Recalculate class imbalance weight for this fold
        negative_count = (y_train == 0).sum()
        positive_count = (y_train == 1).sum()

        classifier.set_params(
            scale_pos_weight=negative_count / positive_count
        )

        fold_model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        fold_model.fit(X_train, y_train)

        oof_predictions[val_idx, repeat] = (
            fold_model.predict_proba(X_val)[:, 1]
        )

        print(f"  Fold {fold + 1}/{number_of_folds} completed.")


# 5. Average repeated out-of-fold probabilities
average_probabilities = oof_predictions.mean(axis=1)

evaluation_df = pd.DataFrame({
    "Actual_Fraud": y_development.to_numpy(),
    "Fraud_Probability": average_probabilities
})


# 6. Define Precision@K, Recall@K and Lift@K
def calculate_investigation_metrics(data, k):

    sorted_data = data.sort_values(
        "Fraud_Probability",
        ascending=False
    )

    total_claims = len(sorted_data)

    number_to_investigate = max(
        1,
        int(np.ceil(total_claims * k / 100))
    )

    selected_claims = sorted_data.head(
        number_to_investigate
    )

    fraud_found = selected_claims["Actual_Fraud"].sum()

    total_fraud = sorted_data["Actual_Fraud"].sum()

    precision_at_k = (
        fraud_found / number_to_investigate
    )

    recall_at_k = (
        fraud_found / total_fraud
        if total_fraud > 0 else 0
    )

    overall_fraud_rate = (
        total_fraud / total_claims
    )

    lift_at_k = (
        precision_at_k / overall_fraud_rate
        if overall_fraud_rate > 0 else 0
    )

    return {
        "Top_K_Percent": k,
        "Claims_Investigated": number_to_investigate,
        "Fraud_Found": int(fraud_found),
        "Precision_at_K": precision_at_k,
        "Recall_at_K": recall_at_k,
        "Lift_at_K": lift_at_k
    }


# 7. Evaluate investigation capacity
k_values = [1, 2, 5, 10, 15, 20, 25, 30]

results = []

for k in k_values:

    metrics = calculate_investigation_metrics(
        evaluation_df,
        k
    )

    results.append(metrics)


results_df = pd.DataFrame(results)


# 8. Calculate 95% confidence intervals using bootstrap

number_of_bootstrap_samples = 1000
rng = np.random.default_rng(RANDOM_STATE)

bootstrap_results = []

for k in k_values:

    precision_scores = []
    recall_scores = []

    for _ in range(number_of_bootstrap_samples):

        # Sample development observations with replacement
        sample_indices = rng.integers(
            0,
            len(evaluation_df),
            size=len(evaluation_df)
        )

        bootstrap_sample = evaluation_df.iloc[
            sample_indices
        ].reset_index(drop=True)

        metrics = calculate_investigation_metrics(
            bootstrap_sample,
            k
        )

        precision_scores.append(metrics["Precision_at_K"])
        recall_scores.append(metrics["Recall_at_K"])

    bootstrap_results.append({
        "Top_K_Percent": k,

        "Precision_Lower_95": np.percentile(
            precision_scores, 2.5
        ),
        "Precision_Upper_95": np.percentile(
            precision_scores, 97.5
        ),

        "Recall_Lower_95": np.percentile(
            recall_scores, 2.5
        ),
        "Recall_Upper_95": np.percentile(
            recall_scores, 97.5
        )
    })


confidence_df = pd.DataFrame(bootstrap_results)

print("\n========== 95% CONFIDENCE INTERVALS ==========")

print(
    confidence_df.to_string(
        index=False,
        float_format="%.4f"
    )
)

confidence_path = REPORT_DIR / "investigation_confidence_intervals.csv"

confidence_df.to_csv(
    confidence_path,
    index=False
)

print("\nConfidence intervals saved:", confidence_path)



# 8. Display results
print("\n========== INVESTIGATION METRICS ==========")

print(
    results_df.to_string(
        index=False,
        float_format="%.4f"
    )
)


# 9. Save results
output_path = REPORT_DIR / "investigation_metrics.csv"

results_df.to_csv(
    output_path,
    index=False
)


# 10. Completion
print("\nInvestigation metrics completed!")
print("Saved:", output_path)
