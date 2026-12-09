
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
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
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier

from src.feature_engineering import add_engineered_features


# 1. Custom rare-category grouping transformer
class RareCategoryGrouper(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None, min_frequency=30):
        self.columns = columns
        self.min_frequency = min_frequency

    def fit(self, X, y=None):

        self.frequent_categories_ = {}

        for column in self.columns:
            counts = X[column].value_counts(dropna=True)

            self.frequent_categories_[column] = set(
                counts[counts >= self.min_frequency].index
            )

        return self

    def transform(self, X):

        X = X.copy()

        for column in self.columns:

            frequent = self.frequent_categories_[column]

            X[column] = X[column].apply(
                lambda value: (
                    value if pd.isna(value)
                    else value if value in frequent
                    else "Other"
                )
            )

        return X


# 2. Load and prepare dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 3. Create identical stratified splits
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


# 4. Identify feature types
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# Only these three features will be grouped
rare_features = [
    "AddressChange_Claim",
    "NumberOfCars",
    "Make"
]


# 5. Build model pipeline
def build_model(use_rare_grouping=False):

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_steps = []

    if use_rare_grouping:
        categorical_steps.append(
            ("rare_grouper", RareCategoryGrouper(
                columns=rare_features,
                min_frequency=30
            ))
        )

    categorical_steps.extend([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    categorical_pipeline = Pipeline(categorical_steps)

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=444,
            max_depth=7,
            learning_rate=0.0367756027452049,
            min_child_weight=1,
            subsample=0.9947547746402069,
            colsample_bytree=0.8170784332632994,
            scale_pos_weight=(
                (y_train == 0).sum() / (y_train == 1).sum()
            ),
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])


# 6. Train and evaluate
def evaluate_model(use_rare_grouping, experiment_name):

    model = build_model(use_rare_grouping)

    model.fit(X_train, y_train)

    # Select threshold using validation data only
    val_prob = model.predict_proba(X_val)[:, 1]

    FN_COST = 20
    FP_COST = 1

    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in np.arange(0.01, 1.00, 0.01):

        val_pred = (val_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, val_pred, labels=[0, 1]
        ).ravel()

        cost = (fn * FN_COST) + (fp * FP_COST)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    # Evaluate on untouched test data
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_pred, labels=[0, 1]
    ).ravel()

    return {
        "Experiment": experiment_name,
        "PR-AUC": average_precision_score(y_test, test_prob),
        "ROC-AUC": roc_auc_score(y_test, test_prob),
        "Threshold": best_threshold,
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Recall": recall_score(y_test, test_pred, zero_division=0),
        "F1 Score": f1_score(y_test, test_pred, zero_division=0),
        "False Positives": fp,
        "False Negatives": fn
    }


# 7. Run both experiments
print("\nTraining baseline model...")

baseline_results = evaluate_model(
    use_rare_grouping=False,
    experiment_name="Original Categories"
)

print("\nTraining rare-category grouping model...")

grouped_results = evaluate_model(
    use_rare_grouping=True,
    experiment_name="Rare Categories Grouped"
)


# 8. Compare results
comparison = pd.DataFrame([
    baseline_results,
    grouped_results
])

print("\n========== RARE CATEGORY EXPERIMENT RESULTS ==========")
print(comparison.to_string(index=False, float_format="%.4f"))

print("\nRare-category experiment completed!")
