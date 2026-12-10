
import json
import joblib
import numpy as np
import pandas as pd

from feature_engineering import add_engineered_features


# Load early-stage artifacts
model = joblib.load(
    "models/fraud_detection_model_early_stage.pkl"
)

with open(
    "data/processed/early_stage_app_schema.json", "r"
) as file:
    schema = json.load(file)

with open(
    "models/fraud_detection_threshold_early_stage.json", "r"
) as file:
    threshold = json.load(file)["threshold"]


def predict_batch(df):

    required_columns = list(schema.keys())

    # Validate columns
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Ignore columns that are not used by the early-stage model
    df = df[required_columns].copy()

    # Validate input values
    for col, details in schema.items():

        if details["type"] == "numeric":

            original_missing = df[col].isna()
            converted = pd.to_numeric(df[col], errors="coerce")

            invalid = converted.isna() & ~original_missing

            if invalid.any():
                raise ValueError(
                    f"Invalid numeric values in {col}"
                )

            # Age missing values are handled by the model pipeline
            if col != "Age" and converted.isna().any():
                raise ValueError(
                    f"Missing values found in {col}"
                )

            valid_values = converted.dropna()

            if not valid_values.between(
                details["min"], details["max"]
            ).all():
                raise ValueError(
                    f"Values in {col} are outside the allowed range"
                )

            df[col] = converted

        else:
            df[col] = df[col].astype(str)

            invalid = ~df[col].isin(details["options"])

            if invalid.any():
                raise ValueError(
                    f"Invalid values in {col}: "
                    f"{df.loc[invalid, col].unique().tolist()}"
                )

    # Apply the same feature engineering used during training
    processed_df = add_engineered_features(df)

    # Generate early-stage fraud probabilities
    probabilities = model.predict_proba(
        processed_df
    )[:, 1]

    # Classify using the early-stage threshold
    predictions = np.where(
        probabilities >= threshold,
        "Fraudulent",
        "Genuine"
    )

    # Prepare results
    results = df.copy()

    results["Fraud_Probability"] = probabilities
    results["Fraud_Probability_Percent"] = probabilities * 100
    results["Prediction"] = predictions
    results["Human_Review"] = np.where(
        probabilities >= threshold,
        "Required",
        "Not flagged"
    )

    return results
