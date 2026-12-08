
import json
import pandas as pd

df = pd.read_csv("data/processed/fraud_cleaned.csv")

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
X["RepNumber"] = X["RepNumber"].astype(str)

schema = {}

for column in X.columns:
    if pd.api.types.is_numeric_dtype(X[column]):
        schema[column] = {
            "type": "numeric",
            "min": float(X[column].min()),
            "max": float(X[column].max()),
            "default": float(X[column].median())
        }
    else:
        schema[column] = {
            "type": "categorical",
            "options": sorted(X[column].dropna().astype(str).unique().tolist())
        }

with open("data/processed/app_schema.json", "w") as file:
    json.dump(schema, file, indent=4)

print("App schema created successfully!")
