from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moderation.io import read_moodle_csv, write_moderated_csv

FIXTURES = Path(__file__).parent / "fixtures"


class TestRead:
    def test_autodetects_course_total_column(self):
        df, col = read_moodle_csv(FIXTURES / "moodle_sample.csv")
        assert col == "Course total (Real)"
        assert len(df) == 10

    def test_missing_marks_become_nan(self):
        df, col = read_moodle_csv(FIXTURES / "moodle_sample.csv")
        assert df[col].isna().sum() == 1  # Frank's "-"
        # Numeric dtype
        assert pd.api.types.is_float_dtype(df[col])

    def test_explicit_column_overrides_autodetect(self):
        df, col = read_moodle_csv(FIXTURES / "prior_cohort.csv", column="Grade")
        assert col == "Grade"
        assert len(df) == 25

    def test_no_match_raises(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("Name,Score\nAlice,50\n")
        with pytest.raises(ValueError, match="Course total"):
            read_moodle_csv(bad)

    def test_explicit_column_that_does_not_exist_raises(self):
        with pytest.raises(ValueError, match="Nope"):
            read_moodle_csv(FIXTURES / "moodle_sample.csv", column="Nope")


class TestWrite:
    def test_appends_moderated_column_preserving_order(self, tmp_path):
        df, col = read_moodle_csv(FIXTURES / "moodle_sample.csv")
        moderated = df[col].to_numpy() * 1.1  # dummy transform
        out = tmp_path / "out.csv"
        write_moderated_csv(df, col, moderated, out)

        round_trip = pd.read_csv(out)
        assert "Moderated" in round_trip.columns
        # Other columns preserved in order
        original_cols = list(df.columns)
        assert list(round_trip.columns) == original_cols + ["Moderated"]
        # Row order preserved
        assert round_trip["ID number"].tolist() == df["ID number"].tolist()
        # Values: NaN in raw -> NaN in moderated (NaN*1.1 == NaN)
        assert np.isnan(round_trip["Moderated"].iloc[5])
