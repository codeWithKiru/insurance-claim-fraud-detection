
import pandas as pd
from pathlib import Path

from src.config import PROJECT_ROOT, DATA_PATH


RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fraud_oracle.csv"


def clean_dataset():
    print("Loading raw dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    print("Original dataset:", df.shape)

    # Treat age zero as unknown
    df["Age"] = df["Age"].replace(0, pd.NA)

    # Remove records with invalid claim date values
    df_clean = df[
        (df["MonthClaimed"].astype(str) != "0") &
        (df["DayOfWeekClaimed"].astype(str) != "0")
    ].copy()

    print("Cleaned dataset:", df_clean.shape)
    print("Missing Age values:", df_clean["Age"].isna().sum())

    # Save cleaned dataset
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(DATA_PATH, index=False)

    print("Cleaned dataset saved successfully!")


if __name__ == "__main__":
    clean_dataset()
