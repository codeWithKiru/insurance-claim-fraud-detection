
import pandas as pd


# 1. Load cleaned dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")

TARGET = "FraudFound_P"

# Features identified in SHAP analysis
features_to_check = [
    "AddressChange_Claim",
    "NumberOfCars",
    "Make"
]

print("\n========== RARE CATEGORY INVESTIGATION ==========")

print(f"\nTotal records: {len(df)}")
print(f"Overall fraud rate: {df[TARGET].mean() * 100:.2f}%")


# 2. Analyse each feature
for feature in features_to_check:

    print(f"\n\n========== {feature} ==========")

    summary = (
        df.groupby(feature, dropna=False)
        .agg(
            Record_Count=(TARGET, "count"),
            Fraud_Count=(TARGET, "sum"),
            Fraud_Rate=(TARGET, "mean")
        )
        .reset_index()
    )

    summary["Fraud_Rate"] = (
        summary["Fraud_Rate"] * 100
    ).round(2)

    summary["Record_Percentage"] = (
        summary["Record_Count"] / len(df) * 100
    ).round(2)

    # Flag categories with fewer than 30 records
    summary["Sample_Status"] = summary[
        "Record_Count"
    ].apply(
        lambda count: "SMALL SAMPLE" if count < 30 else "OK"
    )

    # Display rarest categories first
    summary = summary.sort_values(
        by="Record_Count",
        ascending=True
    )

    print(summary.to_string(index=False))


print("\n\nRare-category investigation completed!")
