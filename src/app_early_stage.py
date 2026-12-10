
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import json
import xgboost as xgb

import shap
import matplotlib.pyplot as plt

from feature_engineering import add_engineered_features
from batch_prediction_early_stage import predict_batch


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Insurance Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# Feature Label Helpers
# --------------------------------------------------

FEATURE_LABELS = {
    "AgeOfVehicle": "Age of Vehicle",
    "AgeOfPolicyHolder": "Age of Policyholder",
    "MonthClaimed": "Claim Month",
    "DayOfWeekClaimed": "Claim Day",
    "AddressChange_Claim": "Address Change Before Claim",
    "PastNumberOfClaims": "Previous Claims",
    "VehicleCategory": "Vehicle Category",
    "VehiclePrice": "Vehicle Price",
    "DriverRating": "Driver Rating",
    "BasePolicy": "Base Policy",
    "PolicyType": "Policy Type",
    "AccidentArea": "Accident Area",
    "NumberOfCars": "Number of Cars",
    "Days_Policy_Accident": "Days Between Policy and Accident",
    "Days_Policy_Claim": "Days Between Policy and Claim",
    "Policy_Vehicle_Combination": "Policy and Vehicle Combination",
}


def get_readable_feature_info(feature_name, feature_value):
    """
    Convert transformed feature names into readable labels.

    For categorical one-hot features:
        cat__Make_Accura -> Make: Accura
        1 -> Present
        0 -> Absent

    For numerical features:
        num__Age -> Age
    """

    clean_name = (
        feature_name
        .replace("cat__", "")
        .replace("num__", "")
    )

    # Identify categorical one-hot encoded features
    if feature_name.startswith("cat__"):

        # Match the longest original feature name first
        for original in sorted(
            FEATURE_LABELS.keys(),
            key=len,
            reverse=True
        ):

            if clean_name.startswith(original + "_"):

                category = clean_name[len(original) + 1:]

                readable_name = (
                    f"{FEATURE_LABELS[original]}: "
                    f"{category.replace('_', ' ')}"
                )

                category_status = (
                    "Present"
                    if feature_value >= 0.5
                    else "Absent"
                )

                return readable_name, category_status

    # Identify numerical features
    if feature_name.startswith("num__"):

        readable_name = FEATURE_LABELS.get(
            clean_name,
            clean_name.replace("_", " ")
        )

        # Numerical values are scaled by the trained preprocessor
        display_value = f"{feature_value:.2f} (standardized)"

        return readable_name, display_value

    # Fallback for unexpected feature names
    return clean_name.replace("_", " "), str(feature_value)


# --------------------------------------------------
# Load Early-Stage Model and Configuration
# --------------------------------------------------

model = joblib.load(
    "models/fraud_detection_model_early_stage.pkl"
)

with open(
    "data/processed/early_stage_app_schema.json",
    "r"
) as file:
    schema = json.load(file)

with open(
    "models/fraud_detection_threshold_early_stage.json",
    "r"
) as file:
    THRESHOLD = json.load(file)["threshold"]


# --------------------------------------------------
# Application Introduction
# --------------------------------------------------

st.title("🛡️ Insurance Claim Fraud Detection")

st.write(
    "Enter the insurance claim details to estimate "
    "its fraud probability."
)

st.info(
    "This is a machine-learning risk estimate, "
    "not a final determination that a claim is fraudulent."
)


# --------------------------------------------------
# Claim Input Form
# --------------------------------------------------

input_data = {}

with st.form("claim_form"):

    st.subheader("Enter Claim Details")

    col1, col2 = st.columns(2)

    for index, feature in enumerate(schema.keys()):

        container = col1 if index % 2 == 0 else col2

        with container:

            details = schema[feature]

            if details["type"] == "numeric":

                input_data[feature] = st.number_input(
                    feature,
                    min_value=float(details["min"]),
                    max_value=float(details["max"]),
                    value=float(details["default"]),
                    step=1.0
                )

            else:

                input_data[feature] = st.selectbox(
                    feature,
                    details["options"]
                )

    submitted = st.form_submit_button(
        "Predict Fraud Risk",
        type="primary"
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if submitted:

    input_df = pd.DataFrame([input_data])

    # Generate the engineered feature used during training
    input_df = add_engineered_features(input_df)

    # Get raw early-stage model probability
    probability = model.predict_proba(input_df)[0][1]

    probability_percent = probability * 100

    # Classify using the early-stage threshold
    prediction = (
        "Fraudulent"
        if probability >= THRESHOLD
        else "Genuine"
    )


    # --------------------------------------------------
    # Display Prediction Results
    # --------------------------------------------------

    st.divider()

    st.subheader("Prediction Results")

    st.metric(
        "Model Fraud Score (Uncalibrated)",
        f"{probability_percent:.2f}%"
    )

    st.progress(float(probability))

    if probability >= THRESHOLD:

        st.warning(
            "⚠️ This claim meets the model's threshold "
            "for human review."
        )

    else:

        st.success(
            "This claim is below the model's threshold "
            "for human review."
        )

    st.write("**Model Classification:**", prediction)

    st.caption(
        f"Early-stage decision threshold: {THRESHOLD:.2%}"
    )

    st.info(
        "This is an experimental machine-learning estimate. "
        "It does not prove fraud or justify automatic claim rejection. "
        "A qualified human investigator must review flagged claims."
    )


    
# --------------------------------------------------
# SHAP Explanation
# --------------------------------------------------

st.divider()
st.subheader("🔍 Why did the model make this prediction?")

try:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform the input using the trained preprocessor
    transformed_input = preprocessor.transform(input_df)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Generate exact XGBoost SHAP contributions
    booster = classifier.get_booster()
    dmat = xgb.DMatrix(transformed_input)

    contributions = booster.predict(
        dmat,
        pred_contribs=True
    )

    shap_contributions = contributions[0, :-1]
    base_value = float(contributions[0, -1])

    # Convert transformed input to dense format
    if hasattr(transformed_input, "toarray"):
        display_input = transformed_input.toarray()[0]
    else:
        display_input = np.asarray(transformed_input)[0]

    # Confirm SHAP contributions match the model's raw margin
    raw_margin = float(
        booster.predict(
            dmat,
            output_margin=True
        )[0]
    )

    shap_total = float(
        base_value + np.sum(shap_contributions)
    )

    st.caption(
        f"SHAP consistency check: "
        f"{abs(raw_margin - shap_total):.8f}"
    )

    # Readable feature labels
    feature_labels = {
        "AgeOfVehicle": "Age of Vehicle",
        "AgeOfPolicyHolder": "Age of Policyholder",
        "MonthClaimed": "Claim Month",
        "DayOfWeekClaimed": "Claim Day",
        "AddressChange_Claim": "Address Change Before Claim",
        "PastNumberOfClaims": "Previous Claims",
        "VehicleCategory": "Vehicle Category",
        "VehiclePrice": "Vehicle Price",
        "DriverRating": "Driver Rating",
        "BasePolicy": "Base Policy",
        "PolicyType": "Policy Type",
        "AccidentArea": "Accident Area",
        "NumberOfCars": "Number of Cars",
        "Days_Policy_Accident": "Days Between Policy and Accident",
        "Days_Policy_Claim": "Days Between Policy and Claim",
        "Year": "Claim Year",
        "Make": "Vehicle Make",
        "Sex": "Sex",
        "MaritalStatus": "Marital Status",
        "Age": "Age",
    }

    def get_original_feature_details(feature_name):

        feature_name = str(feature_name)

        # Remove preprocessing prefixes
        if feature_name.startswith("num__"):
            original_name = feature_name.replace("num__", "", 1)

            if original_name in input_df.columns:
                label = feature_labels.get(
                    original_name,
                    original_name.replace("_", " ")
                )

                original_value = input_df.iloc[0][original_name]

                return (
                    f"{label}: {original_value}"
                    f" (original value)"
                )

        elif feature_name.startswith("cat__"):

            encoded_name = feature_name.replace("cat__", "", 1)

            # Identify the original categorical column
            matching_columns = [
                column for column in input_df.columns
                if encoded_name.startswith(column + "_")
            ]

            if matching_columns:

                original_column = max(
                    matching_columns,
                    key=len
                )

                category = encoded_name[
                    len(original_column) + 1:
                ]

                actual_value = str(
                    input_df.iloc[0][original_column]
                )

                label = feature_labels.get(
                    original_column,
                    original_column.replace("_", " ")
                )

                status = (
                    "active"
                    if actual_value == category
                    else "inactive"
                )

                return (
                    f"{label}: {actual_value} "
                    f"(indicator for {category}: {status})"
                )

        return feature_name.replace("_", " ")

    # Select five strongest SHAP contributions
    top_indices = np.argsort(
        np.abs(shap_contributions)
    )[::-1][:5]

    st.markdown(
        "### Top 5 factors influencing the model's prediction"
    )

    for index in top_indices:

        feature_name = feature_names[index]

        readable_name = get_original_feature_details(
            feature_name
        )

        contribution = float(shap_contributions[index])

        direction = (
            "Pushed toward fraud"
            if contribution > 0
            else "Pushed away from fraud"
        )

        st.write(
            f"- **{readable_name}**: {direction} "
            f"(SHAP: {contribution:+.3f})"
        )

    st.caption(
        "SHAP values explain XGBoost's raw output (log-odds), "
        "not the displayed uncalibrated fraud score. "
        "Positive contributions push the raw output toward fraud; "
        "negative contributions push it away. "
        "These associations do not establish causation."
    )

    # Create waterfall explanation
    explanation = shap.Explanation(
        values=shap_contributions,
        base_values=base_value,
        data=display_input,
        feature_names=[
            get_original_feature_details(name)
            for name in feature_names
        ]
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    shap.plots.waterfall(
        explanation,
        max_display=10,
        show=False
    )

    st.pyplot(fig)
    plt.close(fig)

except Exception as e:

    st.warning(
        f"SHAP explanation could not be generated: {e}"
    )



# --------------------------------------------------
# Batch Prediction
# --------------------------------------------------

st.divider()

st.subheader("📂 Batch Claim Prediction")

st.write(
    "Upload a CSV file containing multiple insurance claims "
    "to generate early-stage fraud predictions."
)

uploaded_file = st.file_uploader(
    "Upload claims CSV",
    type=["csv"],
    key="early_stage_batch_upload"
)

if uploaded_file is not None:

    try:

        batch_df = pd.read_csv(uploaded_file)

        st.write("Uploaded dataset preview:")
        st.dataframe(batch_df.head())

        if st.button("Predict Batch Fraud Risk"):

            results = predict_batch(batch_df)

            st.success("Batch predictions completed!")

            st.dataframe(results)

            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv_data,
                file_name="early_stage_fraud_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Batch prediction failed: {e}"
        )
