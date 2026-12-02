import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_processing import build_driver_level_dataset


def test_aggregation_creates_one_row_per_driver_and_target():
    sample = pd.DataFrame({
        "MMM-YY": pd.to_datetime(["2019-01-01", "2019-02-01", "2019-01-01"]),
        "Driver_ID": [10, 10, 20],
        "Age": [30.0, 31.0, None],
        "Gender": [0.0, 0.0, 1.0],
        "City": ["C1", "C1", "C2"],
        "Education_Level": [1, 1, 2],
        "Income": [100, 120, 90],
        "Dateofjoining": pd.to_datetime(["2018-12-01", "2018-12-01", "2018-12-15"]),
        "LastWorkingDate": pd.to_datetime([None, "2019-02-10", None]),
        "Joining Designation": [1, 1, 2],
        "Grade": [1, 2, 2],
        "Total Business Value": [1000, 1500, 500],
        "Quarterly Rating": [1, 2, 3],
    })

    result = build_driver_level_dataset(sample)

    assert len(result) == 2
    assert result["Driver_ID"].nunique() == 2
    assert result.set_index("Driver_ID").loc[10, "Target"] == 1
    assert result.set_index("Driver_ID").loc[20, "Target"] == 0
    assert result.set_index("Driver_ID").loc[10, "Income_Increased"] == 1
    assert result.set_index("Driver_ID").loc[10, "Quarterly_Rating_Increased"] == 1
    assert "LastWorkingDate" not in result.columns


def test_target_is_binary():
    sample = pd.DataFrame({
        "MMM-YY": pd.to_datetime(["2019-01-01", "2019-01-01"]),
        "Driver_ID": [1, 2],
        "Age": [20.0, 30.0],
        "Gender": [0.0, 1.0],
        "City": ["C1", "C2"],
        "Education_Level": [1, 2],
        "Income": [100, 200],
        "Dateofjoining": pd.to_datetime(["2018-01-01", "2018-02-01"]),
        "LastWorkingDate": pd.to_datetime([None, "2019-01-15"]),
        "Joining Designation": [1, 2],
        "Grade": [1, 2],
        "Total Business Value": [1000, 2000],
        "Quarterly Rating": [1, 4],
    })
    result = build_driver_level_dataset(sample)
    assert set(result["Target"].unique()).issubset({0, 1})
