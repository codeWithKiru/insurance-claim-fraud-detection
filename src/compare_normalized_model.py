
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

from src.feature_engineering import add_engineered_features
from src.feature_engineering_experimental import normalize_manufacturer


# 1. Load dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")

TARGET = "FraudFound_P"

# Create two versions
df_original = df.copy()
df_normalized = normalize_manufacturer(df)


# 2. Create identical splits
def prepare_split(data):

    data = add_engineered_features(data)

    X = data.drop(columns=[TARGET, "PolicyNumber"])
    y = data[TARGET]

    X["RepNumber"] = X["RepNumber"].astype(str)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.25,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


original_split = prepare_split(df_original)
normalized_split = prepare_split(df_normalized)


# 3. Train and evaluate one version
def train_and_evaluate(split, experiment_name):

    X_train, X_val, X_test, y_train, y_val, y_test = split

    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns

    categorical_features = X_train.select_dtypes(
        include=["object", "str"]
    ).columns

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # Same tuned parameters for both experiments
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=444,
            max_depth=7,
            learning_rate=0.0367756027452049,
            min_child_weight=1,
            subsample=0.9947547746402069,
            colsample_bytree=0.8170784332632994,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    # Select threshold using validation data only
    val_prob = model.predict_proba(X_val)[:, 1]

    FN_COST = 20
    FP_COST = 1

    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in np.arange(0.01, 1.00, 0.01):

        val_pred = (val_prob >= threshold).astype(int)

        tn, fp, fn, tp = __import__(
            "sklearn.metrics", fromlist=["confusion_matrix"]
        ).confusion_matrix(
            y_val, val_pred, labels=[0, 1]
        ).ravel()

        cost = (fn * FN_COST) + (fp * FP_COST)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    # Final evaluation on untouched test data
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    results = {
        "Experiment": experiment_name,
        "PR-AUC": average_precision_score(y_test, test_prob),
        "ROC-AUC": roc_auc_score(y_test, test_prob),
        "Threshold": best_threshold,
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Recall": recall_score(y_test, test_pred, zero_division=0),
        "F1 Score": f1_score(y_test, test_pred, zero_division=0)
    }

    return results


# 4. Run both experiments
print("\nTraining original manufacturer model...")
original_results = train_and_evaluate(
    original_split,
    "Original Manufacturer Labels"
)

print("\nTraining normalized manufacturer model...")
normalized_results = train_and_evaluate(
    normalized_split,
    "Normalized Manufacturer Labels"
)


# 5. Compare results
comparison = pd.DataFrame([
    original_results,
    normalized_results
])

print("\n========== MANUFACTURER NORMALIZATION COMPARISON ==========")
print(comparison.to_string(index=False, float_format="%.4f"))

print("\nExperiment completed!")
