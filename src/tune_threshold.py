
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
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

# Separate test data first
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create training and validation sets
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Train Random Forest
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest...")
model.fit(X_fit, y_fit)

# Get validation probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("\nVALIDATION PR-AUC:",
      round(average_precision_score(y_val, probabilities), 4))

# Compare different thresholds
thresholds = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]

print("\nTHRESHOLD COMPARISON")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", round(
        precision_score(y_val, predictions, zero_division=0), 3
    ))
    print("Recall:", round(
        recall_score(y_val, predictions, zero_division=0), 3
    ))
    print("F1-score:", round(
        f1_score(y_val, predictions, zero_division=0), 3
    ))
