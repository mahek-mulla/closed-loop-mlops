"""Unit tests for the time-based split: fast, no files, no MLflow."""

import pandas as pd
import pytest

from split_data import split_by_time, validate_split


def make_df() -> pd.DataFrame:
    """Four tiny rows: two in 2011, two in 2012."""
    return pd.DataFrame({
        "dteday": pd.to_datetime(["2011-12-30", "2011-12-31", "2012-01-01", "2012-01-02"]),
        "hr": [0, 0, 0, 0],
        "cnt": [10, 20, 30, 40],
    })


def test_split_puts_rows_on_the_right_side_of_the_cutoff():
    reference, current = split_by_time(make_df(), "2012-01-01")
    assert len(reference) == 2 and len(current) == 2
    assert reference["dteday"].max() < pd.Timestamp("2012-01-01")
    assert current["dteday"].min() >= pd.Timestamp("2012-01-01")


def test_validate_accepts_a_correct_split():
    df = make_df()
    reference, current = split_by_time(df, "2012-01-01")
    validate_split(df, reference, current)          # must not raise


def test_validate_rejects_an_empty_split():
    df = make_df()
    reference, current = split_by_time(df, "2030-01-01")   # everything ends up in reference
    with pytest.raises(ValueError, match="empty"):
        validate_split(df, reference, current)


def test_validate_rejects_lost_rows():
    df = make_df()
    reference, current = split_by_time(df, "2012-01-01")
    with pytest.raises(ValueError, match="lost or duplicated"):
        validate_split(df, reference, current.iloc[:1])     # drop a row on purpose


def test_validate_rejects_overlap_in_time():
    df = make_df()
    reference = df.iloc[:3]          # contains 2012-01-01 ...
    current = df.iloc[2:]            # ... and so does this: future data leaks into training
    with pytest.raises(ValueError):
        validate_split(df.iloc[[0, 1, 2, 2, 3]], reference, current)
