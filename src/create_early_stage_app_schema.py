
import json
import pandas as pd

from src.config import DATA_PATH, PROJECT_ROOT


# Features selected for the early-stage model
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


def create_early_stage_schema():

    print("Loading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    # Check that all selected features exist
    missing_features = [
        feature for feature in EARLY_STAGE_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features in dataset: {missing_features}"
        )

    X = df[EARLY_STAGE_FEATURES].copy()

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
                "options": sorted(
                    X[column].dropna().astype(str).unique().tolist()
                )
            }

    output_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "early_stage_app_schema.json"
    )

    with open(output_path, "w") as file:
        json.dump(schema, file, indent=4)

    print("Early-stage schema created successfully!")
    print("Number of input features:", len(schema))
    print("Output:", output_path)


if __name__ == "__main__":
    create_early_stage_schema()
