# Early-Stage: Insurance Claim Fraud Detection

import pandas as pd
import numpy as np
import joblib
import json
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.feature_engineering import add_engineered_features
from src.config import (
    DATA_PATH,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
    CV_FOLDS,
    SCORING_METRIC,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST
)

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
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)


# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Insurance Claim Fraud Detection - Early Stage")

# Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

# Create engineered features
df = add_engineered_features(df)

print("Feature engineering completed!")
print("Updated dataset shape:", df.shape)

# Define candidate features available for early-stage prediction
EARLY_STAGE_FEATURES = [
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "Make",
    "AccidentArea",
    "MonthClaimed",
    "DayOfWeekClaimed",
    "WeekOfMonthClaimed",
    "Sex",
    "MaritalStatus",
    "Age",
    "PolicyType",
    "VehicleCategory",
    "VehiclePrice",
    "Deductible",
    "DriverRating",
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AgeOfVehicle",
    "AgeOfPolicyHolder",
    "AddressChange_Claim",
    "NumberOfCars",
    "Year",
    "BasePolicy"
]

# Add the engineered feature
EARLY_STAGE_FEATURES.append("Policy_Vehicle_Combination")

# Verify that all requested features exist
missing_features = [
    feature for feature in EARLY_STAGE_FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing expected features: {missing_features}"
    )

# Separate features and target
X = df[EARLY_STAGE_FEATURES].copy()
y = df["FraudFound_P"]

print("\nEarly-stage feature selection completed!")
print("Number of candidate features:", X.shape[1])
print("Selected features:", X.columns.tolist())



# Split data into training, validation and testing sets

# First: Separate 20% for final testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE, # Keep the existing 20% test split
    random_state=RANDOM_STATE,
    stratify=y
)

# Second: Separate 25% of the remaining data for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=VALIDATION_SIZE, # 25% of the remaining data = 20% overall
    random_state=RANDOM_STATE,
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
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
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
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

# Configure stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nThree models configured successfully!")
print(f"Cross-validation: {CV_FOLDS} folds")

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
        scoring=SCORING_METRIC,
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

    with mlflow.start_run(run_name=f"{model_name}_CV"):
        mlflow.log_param("model", model_name)
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_metric("mean_cv_pr_auc", mean_pr_auc)
        mlflow.log_metric("std_cv_pr_auc", std_pr_auc)

# Display comparison
results_df = pd.DataFrame(cv_results)
results_df.to_csv(
    REPORT_DIR / "early_stage_model_comparison.csv",
    index=False
)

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
        random_state=RANDOM_STATE,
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
    scoring=SCORING_METRIC,
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=2,
    refit=True,
    error_score="raise"
)

print("\nStarting XGBoost hyperparameter tuning...")

random_search.fit(X_train, y_train)

print("\nBest XGBoost PR-AUC:", random_search.best_score_)
print("\nBest hyperparameters:")
print(random_search.best_params_)


# Validation-based threshold optimization

# Relative business cost assumptions
# These are scenario weights, NOT actual INR costs.
FN_COST = FALSE_NEGATIVE_COST
FP_COST = FALSE_POSITIVE_COST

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

# Start MLflow run for tuned XGBoost
mlflow.start_run(run_name="XGBoost_Tuned_Early_Stage")

mlflow.log_params(random_search.best_params_)
mlflow.log_param("model", "XGBoost")
mlflow.log_param("cv_folds", CV_FOLDS)
mlflow.log_param("random_state", RANDOM_STATE)
mlflow.log_param("false_negative_cost", FN_COST)
mlflow.log_param("false_positive_cost", FP_COST)
mlflow.log_param("training_records", len(X_train))
mlflow.log_param("validation_records", len(X_val))
mlflow.log_param("testing_records", len(X_test))
mlflow.log_param("feature_count", X_train.shape[1])
mlflow.log_param("dataset", "Fraud Oracle")
mlflow.log_param("dataset_period", "1994-1996")

# Predict fraud probabilities on unseen test data
y_test_prob = best_model.predict_proba(X_test)[:, 1]

# Initial decision threshold
THRESHOLD = BEST_THRESHOLD

# Convert probabilities into class predictions
y_test_pred = (y_test_prob >= THRESHOLD).astype(int)

# Evaluate model performance
print("\n========== FINAL TEST EVALUATION ==========")

pr_auc = average_precision_score(y_test, y_test_prob)
roc_auc = roc_auc_score(y_test, y_test_prob)

print("\nPR-AUC:", pr_auc)
print("ROC-AUC:", roc_auc)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Genuine", "Fraudulent"],
    zero_division=0
))

tn, fp, fn, tp = confusion_matrix(
    y_test, y_test_pred, labels=[0, 1]
).ravel()

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

# Log test metrics to MLflow
mlflow.log_metrics({
    "test_pr_auc": pr_auc,
    "test_roc_auc": roc_auc,
    "test_precision": precision_score(y_test, y_test_pred, zero_division=0),
    "test_recall": recall_score(y_test, y_test_pred, zero_division=0),
    "test_f1": f1_score(y_test, y_test_pred, zero_division=0)
})

mlflow.log_metrics({
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
})

# Save the tuned model
model_path = MODEL_DIR / "fraud_detection_model_early_stage.pkl"
joblib.dump(best_model, model_path)
print("\nTuned model saved successfully!")

# Save the selected threshold
threshold_path = MODEL_DIR / "fraud_detection_threshold_early_stage.json"

with open(threshold_path, "w") as file:
    json.dump({"threshold": BEST_THRESHOLD}, file)

print("Best threshold saved successfully!")

# Log additional MLflow information
mlflow.log_param("decision_threshold", BEST_THRESHOLD)
mlflow.log_metric("best_cv_pr_auc", random_search.best_score_)

# Log saved files as MLflow artifacts
mlflow.log_artifact(
    str(model_path),
    artifact_path="early_stage_model_artifact"
)

mlflow.log_artifact(str(threshold_path))

mlflow.log_artifact(str(REPORT_DIR / "early_stage_model_comparison.csv"))

# Close MLflow run
mlflow.end_run()

print("MLflow tracking completed successfully!")