
import numpy as np
import pandas as pd


def calculate_psi(expected, actual, bins=10):
    """Calculate Population Stability Index."""

    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()

    if expected.empty or actual.empty:
        return np.nan

    if pd.api.types.is_numeric_dtype(expected):

        edges = np.unique(
            np.quantile(expected, np.linspace(0, 1, bins + 1))
        )

        if len(edges) < 2:
            return 0.0

        edges[0] = -np.inf
        edges[-1] = np.inf

        expected_counts = pd.cut(
            expected, bins=edges
        ).value_counts(sort=False).values

        actual_counts = pd.cut(
            actual, bins=edges
        ).value_counts(sort=False).values

    else:
        categories = set(expected.unique()) | set(actual.unique())

        expected_counts = expected.value_counts().reindex(
            categories, fill_value=0
        ).values

        actual_counts = actual.value_counts().reindex(
            categories, fill_value=0
        ).values

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, 0.0001, None)
    actual_pct = np.clip(actual_pct, 0.0001, None)

    return np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

def detect_data_drift(reference_df, current_df):

    ignored_columns = ["FraudFound_P", "PolicyNumber"]

    reference_df = reference_df.drop(
        columns=ignored_columns, errors="ignore"
    )

    current_df = current_df.drop(
        columns=ignored_columns, errors="ignore"
    )

    missing = set(reference_df.columns) - set(current_df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    results = []

    for column in reference_df.columns:

        reference = reference_df[column]
        current = current_df[column]

        if pd.api.types.is_numeric_dtype(reference):
            current = pd.to_numeric(current, errors="coerce")

        psi = calculate_psi(reference, current)

        if pd.isna(psi):
            status = "Unable to assess"
        elif psi < 0.10:
            status = "No significant drift"
        elif psi < 0.20:
            status = "Moderate drift"
        else:
            status = "Significant drift"

        results.append({
            "Feature": column,
            "PSI": round(psi, 4) if pd.notna(psi) else None,
            "Drift_Status": status
        })

    return (
        pd.DataFrame(results)
        .sort_values("PSI", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
