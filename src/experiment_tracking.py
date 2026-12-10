
import json
import joblib
import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from feature_engineering import add_engineered_features


# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Insurance Claim Fraud Detection")


# Load dataset and reproduce the original test split
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25,
    random_state=42, stratify=y_temp
)


# Load existing trained model and threshold
model = joblib.load("models/fraud_detection_model_v2.pkl")

with open("models/fraud_detection_threshold.json") as file:
    threshold = json.load(file)["threshold"]


# Evaluate existing model
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

metrics = {
    "test_pr_auc": average_precision_score(y_test, probabilities),
    "test_roc_auc": roc_auc_score(y_test, probabilities),
    "test_precision": precision_score(y_test, predictions, zero_division=0),
    "test_recall": recall_score(y_test, predictions, zero_division=0),
    "test_f1": f1_score(y_test, predictions, zero_division=0)
}

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()


# Log experiment
with mlflow.start_run(run_name="XGBoost_V2_Existing_Model"):

    mlflow.log_param("model", "XGBoost")
    mlflow.log_param("decision_threshold", threshold)
    mlflow.log_param("test_size", 0.20)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("features", X.shape[1])

    mlflow.log_metrics(metrics)

    mlflow.log_metrics({
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    })

    mlflow.log_artifact(
        "models/fraud_detection_model_v2.pkl",
        artifact_path="model_artifact"
    )

    mlflow.log_artifact("models/fraud_detection_threshold.json")

    print("MLflow run logged successfully!")
    print("Metrics:", metrics)
