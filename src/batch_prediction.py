
import json
import joblib
import numpy as np
import pandas as pd

from feature_engineering import add_engineered_features


# Load saved artifacts
model = joblib.load("models/fraud_detection_model_v2.pkl")
calibrator = joblib.load("models/fraud_probability_calibrator.pkl")

with open("data/processed/app_schema.json", "r") as file:
    schema = json.load(file)

with open("models/fraud_detection_threshold.json", "r") as file:
    threshold = json.load(file)["threshold"]

# Convert threshold to calibrated probability scale
threshold_logit = np.log(
    np.clip(threshold, 1e-6, 1 - 1e-6) /
    (1 - np.clip(threshold, 1e-6, 1 - 1e-6))
)

calibrated_threshold = calibrator.predict_proba(
    [[threshold_logit]]
)[0][1]

with open("models/risk_boundaries.json", "r") as file:
    boundaries = json.load(file)


def predict_batch(df):

    required_columns = list(schema.keys())

    # Validate columns
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    extra_columns = [
        col for col in df.columns if col not in required_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if extra_columns:
        raise ValueError(
            f"Unexpected columns: {extra_columns}"
        )

    # Keep columns in training order
    df = df[required_columns].copy()

    df["RepNumber"] = df["RepNumber"].astype(str)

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

            # Age can contain missing values because
            # the training pipeline uses median imputation.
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
            invalid = ~df[col].isin(details["options"])

            if invalid.any():
                raise ValueError(
                    f"Invalid values in {col}: "
                    f"{df.loc[invalid, col].unique().tolist()}"
                )

    # Apply feature engineering
    processed_df = add_engineered_features(df)

    # Generate raw probabilities
    raw_probabilities = model.predict_proba(
        processed_df
    )[:, 1]

    # Calibrate probabilities
    clipped = np.clip(raw_probabilities, 1e-6, 1 - 1e-6)

    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)

    probabilities = calibrator.predict_proba(logits)[:, 1]

    # Generate classifications
    predictions = np.where(
        probabilities >= calibrated_threshold,
        "Fraudulent",
        "Genuine"
    )

    # Generate risk categories
    risk_categories = []

    for probability in probabilities:

        if probability < boundaries["low_boundary"]:
            risk_categories.append("Low")

        elif probability < boundaries["medium_boundary"]:
            risk_categories.append("Medium")

        elif probability < boundaries["high_boundary"]:
            risk_categories.append("High")

        else:
            risk_categories.append("Very High")

    # Create results
    results = df.copy()

    results["Fraud_Probability"] = probabilities
    results["Fraud_Probability_Percent"] = probabilities * 100
    results["Prediction"] = predictions
    results["Risk_Category"] = risk_categories

    return results
