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