import pandas as pd

df = pd.read_csv("data/processed/fraud_cleaned.csv")

features = [
    "Age",
    "Deductible",
    "DriverRating",
    "Year"
]

for feature in features:
    print(f"\nFRAUD RATE BY {feature.upper()}:")

    fraud_rate = (
        df.groupby(feature)["FraudFound_P"]
        .agg(["count", "mean"])
    )

    fraud_rate["mean"] = (fraud_rate["mean"] * 100).round(2)

    print(fraud_rate)


# Advanced EDA: Fraud rate across feature combinations

combinations = [
    ["Fault", "AccidentArea"],
    ["PolicyType", "VehicleCategory"],
    ["PastNumberOfClaims", "AgeOfVehicle"],
    ["AgentType", "BasePolicy"]
]

for features in combinations:
    print(f"\nFRAUD RATE BY {features}:")

    result = (
        df.groupby(features, observed=True)["FraudFound_P"]
        .agg(["count", "mean"])
        .reset_index()
    )

    result["fraud_rate_%"] = (result["mean"] * 100).round(2)
    result = result.drop(columns="mean")

    print(result.sort_values("count", ascending=False).head(20))
