# Version 2: Insurance Claim Fraud Detection

import pandas as pd
import numpy as np
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.feature_engineering import add_engineered_features

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV
)

from sklearn.preprocessing import StandardScaler
from scipy.stats import randint, uniform

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Load the cleaned dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")

# Create engineered features
df = add_engineered_features(df)

print("Feature engineering completed!")
print("Updated dataset shape:", df.shape)

# Separate features and target
X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

# Treat RepNumber as a categorical feature
X["RepNumber"] = X["RepNumber"].astype(str)

print("Total features after engineering:", X.shape[1])


# Split data into training, validation and testing sets

# First: Separate 20% for final testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: Separate 25% of the remaining data for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split completed!")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTarget distribution:")
print("Training:\n", y_train.value_counts(normalize=True))
print("Validation:\n", y_val.value_counts(normalize=True))
print("Testing:\n", y_test.value_counts(normalize=True))


# Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Preprocessing for numerical features
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocessing for categorical features
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("\nPreprocessing setup completed!")
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

# Define the three models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# Configure stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nThree models configured successfully!")
print("Cross-validation: 5 folds")

# Store cross-validation results
cv_results = []

# Evaluate each model
for model_name, classifier in models.items():

    print(f"\nEvaluating {model_name}...")

    # Combine preprocessing and model into one pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Perform 5-fold cross-validation
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_jobs=1,
        return_train_score=False
    )

    # Calculate mean and standard deviation
    mean_pr_auc = scores["test_score"].mean()
    std_pr_auc = scores["test_score"].std()

    cv_results.append({
        "Model": model_name,
        "Mean PR-AUC": mean_pr_auc,
        "Std PR-AUC": std_pr_auc
    })

    print(f"Mean PR-AUC: {mean_pr_auc:.4f}")
    print(f"Std PR-AUC:  {std_pr_auc:.4f}")

# Display comparison
results_df = pd.DataFrame(cv_results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.sort_values(
    by="Mean PR-AUC",
    ascending=False
).to_string(index=False))

# Hyperparameter tuning for XGBoost

xgb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

# Define hyperparameter search space
param_distributions = {
    "classifier__n_estimators": randint(100, 501),
    "classifier__max_depth": randint(3, 8),
    "classifier__learning_rate": uniform(0.01, 0.19),
    "classifier__min_child_weight": randint(1, 8),
    "classifier__subsample": uniform(0.6, 0.4),
    "classifier__colsample_bytree": uniform(0.6, 0.4)
}

# Configure randomized search
random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="average_precision",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)

print("\nStarting XGBoost hyperparameter tuning...")

random_search.fit(X_train, y_train)

print("\nBest XGBoost PR-AUC:", random_search.best_score_)
print("\nBest hyperparameters:")
print(random_search.best_params_)


# Validation-based threshold optimization

# Relative business cost assumptions
# These are scenario weights, NOT actual INR costs.
FN_COST = 20
FP_COST = 1

# Generate fraud probabilities on validation data
y_val_prob = random_search.best_estimator_.predict_proba(X_val)[:, 1]

# Test different decision thresholds
thresholds = np.arange(0.01, 1.00, 0.01)

cost_results = []

for threshold in thresholds:

    y_val_pred = (y_val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_val_pred,
        labels=[0, 1]
    ).ravel()

    total_cost = (fn * FN_COST) + (fp * FP_COST)

    cost_results.append({
        "Threshold": threshold,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "Total Cost": total_cost
    })

cost_df = pd.DataFrame(cost_results)

best_cost_row = cost_df.loc[cost_df["Total Cost"].idxmin()]

BEST_THRESHOLD = float(best_cost_row["Threshold"])

print("\n========== VALIDATION THRESHOLD ANALYSIS ==========")
print("Relative missed-fraud cost:", FN_COST)
print("Relative false-alarm cost:", FP_COST)

print("\nSelected threshold:", BEST_THRESHOLD)
print("Minimum validation cost:", best_cost_row["Total Cost"])

print("\nBest 10 threshold results:")
print(
    cost_df.sort_values("Total Cost").head(10).to_string(index=False)
)

# Get the best tuned XGBoost pipeline
best_model = random_search.best_estimator_

# Predict fraud probabilities on unseen test data
y_test_prob = best_model.predict_proba(X_test)[:, 1]

# Initial decision threshold
THRESHOLD = BEST_THRESHOLD

# Convert probabilities into class predictions
y_test_pred = (y_test_prob >= THRESHOLD).astype(int)

# Evaluate model performance
print("\n========== FINAL TEST EVALUATION ==========")

print("\nPR-AUC:", average_precision_score(y_test, y_test_prob))
print("ROC-AUC:", roc_auc_score(y_test, y_test_prob))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Genuine", "Fraudulent"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# Save the tuned model
joblib.dump(best_model, "models/fraud_detection_model_v2.pkl")

print("\nTuned model saved successfully!")

with open("models/fraud_detection_threshold.json", "w") as file:
    json.dump({"threshold": BEST_THRESHOLD}, file)

print("Best threshold saved successfully!")