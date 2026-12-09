
import pandas as pd
import matplotlib.pyplot as plt

# Load individual claim-level risk segmentation results
df = pd.read_csv("reports/risk_segmentation_test.csv")

# Maintain the correct risk-category order
risk_order = [
    "Low Risk",
    "Medium Risk",
    "High Risk",
    "Very High Risk"
]

# Aggregate individual claims into risk categories
df["Risk_Category"] = pd.Categorical(
    df["Risk_Category"],
    categories=risk_order,
    ordered=True
)

df = (
    df.groupby("Risk_Category", observed=False)
    .agg(
        Claim_Count=("Actual_Fraud", "count"),
        Fraud_Count=("Actual_Fraud", "sum"),
        Average_Fraud_Probability=("Fraud_Probability", "mean"),
        Actual_Fraud_Rate=("Actual_Fraud", "mean")
    )
    .reset_index()
)

df["Claim_Percentage"] = (
    df["Claim_Count"] / df["Claim_Count"].sum() * 100
)

df["Actual_Fraud_Rate"] *= 100

# Sort risk categories
df = df.sort_values("Risk_Category")

# Chart 1: Number of claims in each risk category
plt.figure(figsize=(9, 5))

bars = plt.bar(
    df["Risk_Category"].astype(str),
    df["Claim_Count"]
)

plt.title("Insurance Claims by Risk Category")
plt.xlabel("Risk Category")
plt.ylabel("Number of Claims")
plt.xticks(rotation=15)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height())}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("reports/risk_category_distribution.png", dpi=300)
plt.close()

# Chart 2: Actual fraud rate in each risk category
plt.figure(figsize=(9, 5))

bars = plt.bar(
    df["Risk_Category"].astype(str),
    df["Actual_Fraud_Rate"]
)

plt.title("Actual Fraud Rate by Risk Category")
plt.xlabel("Risk Category")
plt.ylabel("Actual Fraud Rate (%)")
plt.xticks(rotation=15)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("reports/fraud_rate_by_risk_category.png", dpi=300)
plt.close()

print("Risk segmentation visualizations completed!")
print("Saved both charts in the reports folder.")
