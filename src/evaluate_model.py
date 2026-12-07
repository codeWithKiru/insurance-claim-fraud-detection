
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Load data
df = pd.read_csv("data/processed/fraud_cleaned.csv")

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)

# Identify feature types
numerical = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical = X.select_dtypes(
    include=["str", "object"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Recreate the original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train using all training data
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training final Random Forest...")
model.fit(X_train, y_train)

# Get fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
threshold = 0.10
predictions = (probabilities >= threshold).astype(int)

print("\nFINAL TEST RESULTS")
print("Threshold:", threshold)

print("\nPR-AUC:",
      round(average_precision_score(y_test, probabilities), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, probabilities), 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save trained pipeline
joblib.dump(model, "models/fraud_detection_model.pkl")

print("\nModel saved successfully!")
