import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from drift_monitoring import calculate_psi, detect_data_drift


def test_identical_data_has_zero_psi():
    data = pd.Series([10, 20, 30, 40, 50])

    assert calculate_psi(data, data) == pytest.approx(0.0)


def test_drift_detection_output():
    reference = pd.DataFrame({"Age": [20, 30, 40, 50]})
    current = pd.DataFrame({"Age": [20, 30, 40, 50]})

    results = detect_data_drift(reference, current)

    assert "PSI" in results.columns
    assert "Drift_Status" in results.columns
    assert len(results) == 1


def test_missing_column_raises_error():
    reference = pd.DataFrame({"Age": [20, 30, 40]})
    current = pd.DataFrame({"Make": ["Honda", "Toyota", "Ford"]})

    with pytest.raises(ValueError):
        detect_data_drift(reference, current)