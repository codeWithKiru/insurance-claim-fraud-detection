import sys
from pathlib import Path

import pandas as pd
import pytest

# Add src folder to Python path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from batch_prediction import predict_batch


@pytest.fixture
def sample_data():
    df = pd.read_csv("data/processed/fraud_cleaned.csv")

    return df.drop(
        columns=["FraudFound_P", "PolicyNumber"]
    ).head(5)


def test_batch_prediction_output(sample_data):
    results = predict_batch(sample_data)

    assert len(results) == 5
    assert "Fraud_Probability" in results.columns
    assert "Prediction" in results.columns
    assert "Risk_Category" in results.columns


def test_missing_column(sample_data):
    sample_data = sample_data.drop(columns=["Age"])

    with pytest.raises(ValueError):
        predict_batch(sample_data)


def test_extra_column(sample_data):
    sample_data["UnexpectedColumn"] = 10

    with pytest.raises(ValueError):
        predict_batch(sample_data)