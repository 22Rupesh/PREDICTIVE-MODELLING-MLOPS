"""Unit tests for the deterministic data transformations in the ML pipeline."""

import numpy as np
import pandas as pd

from src.feature_engineering import (
    impute_median,
    remove_outliers_iqr,
    standard_scale,
)
from src.ingestion import basic_cleaning

CLINICAL_ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


def sample_frame():
    return pd.DataFrame(
        {
            "Pregnancies": [1, 2, 3, 4],
            "Glucose": [120, 0, 150, 130],
            "BloodPressure": [70, 68, 0, 72],
            "SkinThickness": [20, 0, 25, 22],
            "Insulin": [30, 0, 0, 40],
            "BMI": [25.0, 0.0, 30.0, 28.0],
            "DiabetesPedigreeFunction": [0.5, 0.6, 0.4, 0.5],
            "Age": [25, 30, 35, 40],
            "Outcome": [0, 1, 0, 1],
        }
    )


def test_basic_cleaning_marks_only_clinical_zeros_as_missing():
    frame = sample_frame()

    cleaned = basic_cleaning(frame)

    assert pd.isna(cleaned.loc[1, "Glucose"])
    assert pd.isna(cleaned.loc[2, "BloodPressure"])
    assert cleaned.loc[0, "Glucose"] == 120
    assert frame.loc[1, "Glucose"] == 0, "input frame must not be mutated"
    assert frame.loc[0, "Pregnancies"] == 1
    assert cleaned["Outcome"].tolist() == [0, 1, 0, 1]
    assert set(CLINICAL_ZERO_COLUMNS).issubset(cleaned.columns)


def test_remove_outliers_iqr_flags_extreme_values_without_mutating_input():
    frame = pd.DataFrame({"Insulin": [10, 11, 12, 13, 1000]})

    cleaned = remove_outliers_iqr(frame, features=["Insulin"])

    assert pd.isna(cleaned.loc[4, "Insulin"])
    assert cleaned.loc[0, "Insulin"] == 10
    assert frame.loc[4, "Insulin"] == 1000, "input frame must not be mutated"


def test_impute_median_fills_missing_values_with_column_median():
    frame = pd.DataFrame({"Glucose": [100.0, np.nan, 120.0], "Outcome": [0, 1, 0]})

    filled = impute_median(frame)

    assert filled.loc[1, "Glucose"] == 110.0
    assert filled["Glucose"].notna().all()
    assert pd.isna(frame.loc[1, "Glucose"]), "input frame must not be mutated"


def test_standard_scale_standardizes_features_but_keeps_target():
    frame = pd.DataFrame({"Glucose": [100.0, 110.0, 120.0], "Outcome": [0, 1, 0]})

    scaled = standard_scale(frame)

    assert np.isclose(scaled["Glucose"].mean(), 0.0)
    assert np.isclose(scaled["Glucose"].std(ddof=1), 1.0)
    assert scaled["Outcome"].tolist() == [0, 1, 0]


def test_standard_scale_keeps_constant_features_finite():
    frame = pd.DataFrame({"Glucose": [100.0, 100.0, 100.0], "Outcome": [0, 1, 0]})

    scaled = standard_scale(frame)

    assert np.isfinite(scaled["Glucose"]).all()
    assert (scaled["Glucose"] == 0.0).all()


def test_standard_scale_handles_all_missing_feature():
    frame = pd.DataFrame({"Glucose": [np.nan, np.nan], "Outcome": [0, 1]})

    scaled = standard_scale(frame)

    assert np.isfinite(scaled["Glucose"]).all()
