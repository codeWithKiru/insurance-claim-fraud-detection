
import pandas as pd

from src.feature_engineering_experimental import normalize_manufacturer


# Load original cleaned dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")

# Apply experimental normalization
df_normalized = normalize_manufacturer(df)


print("\n========== BEFORE NORMALIZATION ==========")
print(df["Make"].value_counts().sort_index())


print("\n========== AFTER NORMALIZATION ==========")
print(df_normalized["Make"].value_counts().sort_index())


# Compare fraud rates for affected manufacturers
print("\n========== NORMALIZED MANUFACTURER FRAUD RATES ==========")

affected = ["Acura", "Mercedes", "Nissan", "Porsche"]

summary = (
    df_normalized[df_normalized["Make"].isin(affected)]
    .groupby("Make")["FraudFound_P"]
    .agg(
        Record_Count="count",
        Fraud_Count="sum",
        Fraud_Rate="mean"
    )
)

summary["Fraud_Rate"] = (summary["Fraud_Rate"] * 100).round(2)

print(summary)


print("\nManufacturer normalization verification completed!")
