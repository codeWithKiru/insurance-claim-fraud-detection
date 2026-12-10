
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from src.feature_engineering import add_engineered_features
from src.config import (
    DATA_PATH,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST
)


# 1. Load and prepare dataset
df = pd.read_csv(DATA_PATH)
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Recreate original development/test split
X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Test data is excluded from this experiment.


# 3. Load the existing tuned pipeline
saved_model = joblib.load(
    MODEL_DIR / "fraud_detection_model_v2.pkl"
)

if not isinstance(saved_model, Pipeline):
    raise TypeError("Saved model is not a scikit-learn Pipeline.")

preprocessor_template = saved_model.named_steps["preprocessor"]
classifier_template = saved_model.named_steps["classifier"]

print("Loaded existing tuned XGBoost pipeline.")


# 4. Define cost calculation
def calculate_cost(actual, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    return total_cost, fp, fn, tp


# 5. Configure repeated stratified cross-validation
number_of_folds = 5
number_of_repeats = 5

thresholds = np.arange(0.01, 1.00, 0.01)

experiment_results = []

for repeat in range(number_of_repeats):

    print(f"\nStarting repeat {repeat + 1}/{number_of_repeats}")

    cv = StratifiedKFold(
        n_splits=number_of_folds,
        shuffle=True,
        random_state=RANDOM_STATE + repeat
    )

    # One out-of-fold probability per record in this repeat
    oof_probabilities = np.zeros(len(y_development))

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_development, y_development)
    ):

        X_train = X_development.iloc[train_idx]
        X_val = X_development.iloc[val_idx]

        y_train = y_development.iloc[train_idx]

        # Clone the original preprocessing and tuned classifier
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

        # Train only on this fold's training records
        fold_model.fit(X_train, y_train)

        # Predict only on this fold's unseen validation records
        oof_probabilities[val_idx] = (
            fold_model.predict_proba(X_val)[:, 1]
        )

        print(f"  Fold {fold + 1}/{number_of_folds} completed.")

    # 6. Find minimum-cost threshold using OOF predictions
    cost_results = []

    for threshold in thresholds:

        cost, fp, fn, tp = calculate_cost(
            y_development,
            oof_probabilities,
            threshold
        )

        cost_results.append({
            "Threshold": threshold,
            "Total_Cost": cost,
            "False_Positives": fp,
            "False_Negatives": fn,
            "True_Positives": tp
        })

    cost_df = pd.DataFrame(cost_results)

    best_row = cost_df.loc[
        cost_df["Total_Cost"].idxmin()
    ]

    experiment_results.append({
        "Repeat": repeat + 1,
        "Best_Threshold": best_row["Threshold"],
        "Minimum_Cost": best_row["Total_Cost"],
        "False_Positives": best_row["False_Positives"],
        "False_Negatives": best_row["False_Negatives"],
        "True_Positives": best_row["True_Positives"]
    })

    print(
        f"Repeat {repeat + 1}: "
        f"Threshold={best_row['Threshold']:.2f}, "
        f"Cost={best_row['Total_Cost']}"
    )


# 7. Summarise threshold stability
results_df = pd.DataFrame(experiment_results)

threshold_mean = results_df["Best_Threshold"].mean()
threshold_std = results_df["Best_Threshold"].std()
threshold_median = results_df["Best_Threshold"].median()

threshold_min = results_df["Best_Threshold"].min()
threshold_max = results_df["Best_Threshold"].max()

print("\n========== REPEATED CV THRESHOLD STABILITY ==========")

print("Folds per repeat:", number_of_folds)
print("Number of repeats:", number_of_repeats)

print(f"Mean threshold:   {threshold_mean:.4f}")
print(f"Median threshold: {threshold_median:.4f}")
print(f"Std deviation:    {threshold_std:.4f}")
print(f"Minimum threshold:{threshold_min:.4f}")
print(f"Maximum threshold:{threshold_max:.4f}")

print(
    "Mean minimum cost:",
    round(results_df["Minimum_Cost"].mean(), 2)
)


# 8. Save results
results_path = REPORT_DIR / "threshold_stability_cv.csv"

results_df.to_csv(
    results_path,
    index=False
)


# 9. Plot threshold distribution
plt.figure(figsize=(9, 6))

plt.hist(
    results_df["Best_Threshold"],
    bins=10,
    edgecolor="black"
)

plt.axvline(
    threshold_mean,
    linestyle="--",
    label=f"Mean: {threshold_mean:.2f}"
)

plt.xlabel("Selected Decision Threshold")
plt.ylabel("Number of Repeats")

plt.title("Threshold Stability - Repeated Stratified CV")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "threshold_stability_cv.png",
    dpi=300
)

plt.close()


# 10. Completion
print("\nRepeated CV threshold analysis completed!")
print("Saved:", results_path)
print("Saved: reports/threshold_stability_cv.png")
